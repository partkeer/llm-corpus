# FlashAttention

## In one sentence

FlashAttention computes exactly the same attention result as the textbook method, but in small tiles that fit in the GPU's fast on-chip memory, so the huge table of attention scores never has to be written to slow main memory.

## Why it matters

- Attention builds a table with one entry per pair of tokens. At 8,000 tokens that is 64 million entries per head.
- The arithmetic was never the bottleneck. Moving that table in and out of main GPU memory was.
- It is exact, so nothing is traded away for the speed.

## The problem

Textbook attention for $N$ tokens (see [Self-attention](../../theory/02-architecture/self-attention.md)):

1. Compute scores $S = QK^\top$, an $N \times N$ table. Write it to main memory (HBM).
2. Read it back, apply softmax to get $P$, another $N \times N$ table. Write that out.
3. Read it back, compute the output $O = PV$.

[Dao et al. (2022)](https://arxiv.org/pdf/2205.14135) point out two costs:

- Memory use grows with $N^2$.
- Each step reads and writes $N^2$ numbers through HBM, which is far slower than on-chip memory. Their Figure 1 lists A100 on-chip SRAM at 19 TB/s against HBM at 1.5 TB/s.

In [roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md) terms, standard attention is memory-bound.

## The obstacle: softmax needs the whole row

The obvious fix is to process the table in small tiles. But softmax divides each score by the sum over its entire row:

$$P_{ij} = \frac{e^{S_{ij}}}{\sum_k e^{S_{ik}}}$$

The sum is not known until every tile in the row has been seen.

## The trick: online softmax

Keep running totals and correct them as each tile arrives. For each row, track:

- $m$: the largest score seen so far (used to keep the exponentials from overflowing),
- $\ell$: the running sum of exponentials, measured relative to $m$,
- a running, not-yet-normalised output.

When a new tile arrives:

1. Compute its scores and find the new maximum $m_{\text{new}}$.
2. Rescale the old running sum and output by $e^{m - m_{\text{new}}}$, so everything is relative to the new maximum.
3. Add the new tile's contributions.
4. After the last tile, divide the output by $\ell$.

The final answer is identical to ordinary softmax attention.

## A runnable check

One query row, keys and values processed two at a time:

```python
import numpy as np

def attention_row_in_blocks(q, K, V, block=2):
    m, l, acc = -np.inf, 0.0, np.zeros(V.shape[1])   # running max, running sum, running output
    for s in range(0, len(K), block):
        scores = K[s:s+block] @ q                     # scores for this block only
        m_new = max(m, scores.max())
        scale = np.exp(m - m_new)                     # rescale what we have so far to the new max
        w = np.exp(scores - m_new)                    # unnormalised weights for this block
        l = l * scale + w.sum()
        acc = acc * scale + w @ V[s:s+block]
        m = m_new
    return acc / l                                    # normalise once, at the end

rng = np.random.default_rng(0)
K, V, q = rng.normal(size=(8, 4)), rng.normal(size=(8, 4)), rng.normal(size=4)
w = np.exp(K @ q - (K @ q).max()); full = (w / w.sum()) @ V   # ordinary softmax attention
print(np.allclose(attention_row_in_blocks(q, K, V), full))    # True
```

The full row of scores is never held at once. Only one block's worth exists at any time.

## The full algorithm

1. Split $Q$ into row blocks and $K$, $V$ into column blocks, sized so one of each fits in on-chip memory.
2. For each block of $Q$, loop over the blocks of $K$ and $V$:
   - load them from HBM into on-chip memory,
   - compute the scores, update $m$, $\ell$ and the running output, all on-chip.
3. Write only the final output block back to HBM.

What reaches HBM: the inputs once, the output once. The $N \times N$ tables never leave the chip.

**Training.** The backward pass normally needs the stored $N \times N$ tables. FlashAttention stores only the output and the softmax statistics, and recomputes the tables tile by tile. That is more arithmetic but much less memory traffic, and it is still faster overall.

![Animation: standard attention writing the whole score table to main memory, against FlashAttention computing it one tile at a time](../../visuals/gifs/hardware-engineering/02-inference-optimisation/flash-attention-tiles.gif)

Animation: standard attention sends the whole score table through main memory three times. FlashAttention computes it one tile at a time in on-chip memory, carrying a running maximum $m$ and running sum $\ell$ for each row, so the table is never stored. The table is drawn 6 by 6 with 2 by 2 tiles to keep it readable. The traffic figures, 40.3 GB against 4.4 GB, are the paper's measurements from the results table below. Source: [flash_attention.py](../../visuals/src/hardware-engineering/02-inference-optimisation/flash_attention.py).

## Results (version 1)

From the [paper](https://arxiv.org/pdf/2205.14135), for GPT-2 medium attention at 1,024 tokens on an A100:

| | Standard | FlashAttention |
|---|---|---|
| HBM read/write | 40.3 GB | 4.4 GB |
| Runtime | 41.7 ms | 7.3 ms |

- Extra memory grows linearly with sequence length instead of quadratically.
- The total arithmetic is not reduced. It is slightly higher. The gain is entirely from moving fewer bytes.

## Later versions

| Version | Main ideas | Reported gain |
|---|---|---|
| [FlashAttention-2](https://arxiv.org/pdf/2307.08691) (2023) | Fewer operations that are not matrix multiplications, since those run on the slow path (312 against 19.5 TFLOPs/s on an A100). Parallelise over sequence length. Better division of work between warps. | 1.7 to 3.0× over v1. Up to 230 TFLOPs/s, 73% of the A100's theoretical maximum. |
| [FlashAttention-3](https://arxiv.org/pdf/2407.08608) (2024) | Uses H100-specific hardware: asynchronous memory copies (TMA) and tensor core instructions (WGMMA). Some warps only load data while others only compute. Matrix multiplications and softmax overlap in time. Optional 8-bit floating point. | 1.5 to 2.0× over v2 in the forward pass. Up to 740 TFLOPs/s at 16-bit (75% of maximum), close to 1.2 PFLOPs/s at 8-bit. |

![Diagram: two timelines, each with one lane for the tensor cores and one for the ordinary units. In turn: the tensor cores multiply a tile while the ordinary units are idle, and then the reverse, for four tiles. Overlapped: two groups of warps alternate, so that the softmax of one tile runs while the next tile is multiplied, and the same four tiles finish sooner](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/overlapped-softmax.svg)

Diagram: the overlap in version 3. The softmax (yellow) takes as long as before, but it now runs while the tensor cores multiply the next tile for another group of warps. All steps are drawn equally long, so a real kernel gains less than the picture suggests. [Attention kernels in practice](../03-gpu-kernels/attention-kernels-in-practice.md) explains the method and gives a measured gain. Source: [attention_kernels_in_practice_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/attention_kernels_in_practice_diagrams.py).

The FlashAttention-3 8-bit path uses two tricks to limit rounding error: a separate scale per block, and multiplying $Q$ and $K$ by the same random orthogonal matrix first, which leaves $QK^\top$ unchanged but spreads out large values. Together these cut numerical error by 2.6×.

The asynchronous copies in version 3 are where [shared-memory swizzling](../03-gpu-kernels/swizzling.md) comes in.

## Where it does and does not help

| Situation | Benefit |
|---|---|
| Training | Large: many tokens attend to many tokens |
| Prefill (processing the prompt) | Large, for the same reason |
| Decode with a [KV cache](kv-caching.md) | Small, by the reasoning above: there is only one query row per step, so no $N \times N$ table exists to avoid |

## Common confusions

- **It is not an approximation.** Sparse and low-rank attention methods change the result. FlashAttention does not.
- **It does not reduce the amount of arithmetic.** Attention still costs $O(N^2)$ operations. Only memory use and memory traffic improve.
- **It is not a change to the model.** No retraining is needed. It is a different way of running the same maths.

## Related concepts

- [Self-attention](../../theory/02-architecture/self-attention.md)
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [Swizzling](../03-gpu-kernels/swizzling.md)
- [Tensor core instructions](../03-gpu-kernels/tensor-core-instructions.md): the matrix instructions the kernels are built on.
- [Asynchronous data movement](../03-gpu-kernels/asynchronous-data-movement.md): the pipelining behind versions 2 and 3.
- [Kernel languages](../03-gpu-kernels/kernel-languages.md): CUTLASS and Triton, which the implementations use.
- [KV caching](kv-caching.md)
- [Graph compilation and operator fusion](graph-compilation-and-operator-fusion.md): the general technique of which FlashAttention is a hand-written case.
- [Attention kernels in practice](../03-gpu-kernels/attention-kernels-in-practice.md): how versions 2 to 4 and serving kernels are built.

## Sources

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/pdf/2205.14135) (Dao et al., 2022)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/pdf/2307.08691) (Dao, 2023)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/pdf/2407.08608) (Shah et al., 2024)
