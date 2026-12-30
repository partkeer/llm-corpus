# Attention kernels in practice

## In one sentence

Real systems do not run one attention kernel but a family of them, each built for a different shape of problem: square and compute-heavy for training and prefill, where FlashAttention-style kernels chase the tensor cores' peak speed, and thin, ragged and memory-heavy for decode, where kernels such as FlashInfer's read a paged KV cache for many requests of different lengths at once.

## Why it matters

- Attention is the one part of a transformer that standard matrix libraries do not cover well. It needs its own kernels.
- The right design depends on the phase. A kernel tuned for training can be the wrong choice for serving.
- Each new GPU generation has moved the bottleneck, and each FlashAttention version is a response to that move.
- Serving features that look like scheduling choices, such as paged caches, shared prefixes and continuous batching, only work if the attention kernel supports them.

The [FlashAttention](../02-inference-optimisation/flash-attention.md) note explains the core algorithm: tiles plus an online softmax. This note is about what sits around that idea in real kernels.

## Three shapes of the same operation

Attention is always "queries against keys and values". What changes is how many of each.

| Phase | Queries per sequence | Keys per sequence | Shape | Limited by |
|---|---|---|---|---|
| Training | $N$ | $N$ | Square, same length across the batch | Arithmetic (tensor cores) |
| Prefill | $N$ new tokens | $N$, plus any cached prefix | Square or wide, lengths differ per request | Arithmetic |
| Decode | 1 | The whole cache | One row, lengths differ per request | Memory traffic |

Why this matters for the kernel:

- **Square shapes** do about $4N^2d$ operations on about $3Nd$ numbers per head (my arithmetic: two products each costing $2N^2d$ operations, with $Q$, $K$ and $V$ as inputs). The ratio of work to data grows with $N$. The job is to keep the tensor cores busy.
- **Decode** does a few operations per number read. With one query, each key and each value is used once. The job is to read the cache as fast as memory allows.
- **Batches in serving are ragged.** One request has 200 tokens of context, its neighbour has 50,000. A kernel that pads everything to the longest wastes most of its time.

See [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md) for why prefill is compute-bound and decode is memory-bound.

## Inside a square kernel

### The loop

All FlashAttention versions since the second share one loop structure. For one thread block:

1. Load one tile of queries, $Q_i$, and keep it.
2. For each tile of keys and values, $K_j$ and $V_j$:
   - Multiply: $S = Q_i K_j^\top$. This is the first matrix product.
   - Softmax pieces: find the row maximum, exponentiate, update the running sums.
   - Multiply: add $P V_j$ to the running output. This is the second matrix product.
3. Divide by the final sum and write the output tile once.

The [ICLR 2026 blog post on FlashAttention's evolution](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/) explains why the query tile is the outer loop:

- Version 1 looped over keys on the outside. Partial outputs had to be written to global memory and read back.
- From version 2, with the query tile fixed, its output tile stays in registers for the whole inner loop and is written exactly once.
- Different thread blocks own different query tiles, so they never write to the same place and need no coordination.
- Work is split over the sequence, not only over heads. The post's example: at 8,192 tokens and 128-row tiles, one head gives 64 thread blocks, enough to fill the chip even at batch size 1.

### The real obstacle: everything that is not a matrix product

A tensor core does matrix products and nothing else. The softmax needs maxima, exponentials, sums and divisions, which run on ordinary units.

The gap in speed between the two is very large. The same blog post gives these figures for an H100:

| Unit | Throughput |
|---|---|
| Tensor cores, 16-bit matrix products | 989 TFLOPs/s |
| Special functions such as the exponential | 3.9 TFLOPs/s |

- That is a gap of about 250 times (my arithmetic).
- So the softmax can take roughly half of the time while being a small share of the operations.
- A kernel that ran the three steps strictly one after another would leave the tensor cores idle during every softmax.

Every version after the first is largely about this problem.

### What each version did about it

| Version | Chip it targets | Key moves | Reported result |
|---|---|---|---|
| [FlashAttention-2](https://arxiv.org/pdf/2307.08691) (2023) | A100 | Fewer non-matrix operations; query-outer loop; parallel over sequence length | Up to 230 TFLOPs/s, 73% of the chip's maximum |
| [FlashAttention-3](https://arxiv.org/pdf/2407.08608) (2024) | H100 | Some warps only load data, others only compute; softmax of one tile overlaps the matrix products of the next; optional 8-bit | Up to 740 TFLOPs/s at 16-bit, about 75% of maximum |
| [FlashAttention-4](https://arxiv.org/html/2603.05451v1) (2026) | B200 | Exponential computed in software on multiply-add units; rescaling skipped when not needed; results kept in tensor memory | Up to 1,613 TFLOPs/s, 71% of maximum |

Three ideas from this table deserve a closer look.

**Specialised warps (version 3).**

- A thread block's warps are divided into producers and consumers.
- Producers only issue asynchronous copies from global memory into a ring of tiles in shared memory. See [Asynchronous data movement](../03-gpu-kernels/asynchronous-data-movement.md).
- Consumers only compute. They never wait for a load.
- Producers need few registers and consumers need many, so registers are reassigned from one group to the other.

**Overlapping the softmax (version 3).**

- Two groups of consumer warps take turns. While one group runs matrix products for the next tiles, the other runs the softmax of the previous tile.
- The tensor cores and the ordinary units are then both busy most of the time.

![Diagram: two timelines, each with one lane for the tensor cores and one for the ordinary units. In turn: the tensor cores multiply a tile while the ordinary units are idle, and then the reverse, for four tiles. Overlapped: two groups of warps alternate, so that the softmax of one tile runs while the next tile is multiplied, and the same four tiles finish sooner](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/overlapped-softmax.svg)

Diagram: the softmax (yellow) takes as long in both timelines. Overlapping hides it behind the next tile's matrix products, which belong to the other group. All steps are drawn equally long, and "multiply" stands for both products of the loop. A real kernel gains less: for one setting, the [FlashAttention-3 paper](https://arxiv.org/pdf/2407.08608) reports a rise from 570 to between 620 and 640 TFLOPs/s. Source: [attention_kernels_in_practice_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/attention_kernels_in_practice_diagrams.py).

**Software exponentials (version 4).**

- From H100 to B200, tensor-core speed for 16-bit products rose from about 1 to 2.25 PFLOPs/s. The paper states that shared-memory bandwidth, the exponential units and ordinary arithmetic units grew more slowly or not at all.
- The paper's own analysis found that, on Blackwell, shared-memory traffic and exponentials take 25 to 60% more time than the matrix products.
- On a B200 the dedicated exponential unit does 16 operations per clock tick per SM, the same as on Hopper, against 8,192 for matrix products. That is a gap of 512 times (my arithmetic).
- So version 4 also computes exponentials in software: a polynomial approximation evaluated on the general multiply-add units, which run in parallel with the dedicated unit.
- It skips the rescaling step of the online softmax unless the running maximum has grown by more than a threshold. A record of the scaling done so far keeps the final answer exact.
- In the backward pass used for training, it keeps more intermediate results in Blackwell's **tensor memory**, 256 KB per SM where tensor cores write their results directly, to take traffic off shared memory. See [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md).

The version 4 results are reported by its authors: up to 1.3 times faster than NVIDIA's cuDNN 9.13 and 2.7 times faster than a Triton implementation, on B200 at 16-bit.

### Two further developments

- **Kernels written in Python.** FlashAttention-4 is written entirely in CuTe DSL, NVIDIA's Python-embedded kernel language. The authors report compile times 20 to 30 times shorter than the C++ template approach. See [Kernel languages](kernel-languages.md).
- **Lower precision.** A [PyTorch blog post from Meta engineers](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) (September 2026) extends version 4 to 8-bit values with a shared scale per block. They report 2.85 PFLOPs/s for the forward pass on LLM-shaped inputs, against 2.00 at 16-bit: 1.43 times faster. This is a developer-reported result on their own workloads. See [Number formats](../01-compute-fundamentals/number-formats.md).

## Inside a decode kernel

Decode changes almost every assumption above.

| | Square kernel | Decode kernel |
|---|---|---|
| Queries | A tile of many rows (128 in the example above) | One row per sequence (per head) |
| Work per key read | High | Low |
| Limited by | Tensor cores | Reading the cache from global memory |
| Batch | Equal lengths | A different length per request |
| Where keys live | One contiguous tensor | Pages scattered through a pool |
| Called | Once per layer per training step | Once per layer per token, thousands of times per second |

### Reading a paged cache

A serving engine stores each sequence's keys and values in fixed-size pages, not in one long array. See [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md). The kernel therefore needs a map.

[FlashInfer's documentation](https://docs.flashinfer.ai/tutorials/kv_layout.html) (read December 2026) describes the form used in practice. For a batch of requests:

| Array | Holds | Example for 3 requests with 3, 1 and 4 pages |
|---|---|---|
| `kv_page_indices` | Every request's page numbers, joined end to end | `[5, 2, 9, 0, 7, 3, 12, 1]` |
| `kv_indptr` | Where each request's list starts and ends | `[0, 3, 4, 8]` |
| `kv_last_page_len` | How many tokens are used in each request's last page | `[3, 2, 4]` |

- The length of request $i$ is the page size times one less than its page count, plus its last-page length.
- Queries and outputs are packed the same way, end to end with no padding. FlashInfer calls this a ragged tensor.
- The kernel follows the page list, reads each page (contiguous inside), and carries the running softmax across pages.

![Diagram: the start marks 0, 3, 4 and 8 point at the cuts in the page list 5, 2, 9, 0, 7, 3, 12, 1, which split it into three requests. Arrows lead from the entries 5, 2 and 9 of request 0 to those pages in a pool of 16. An arrow from the first last-page length, 3, leads to page 9, where three of the four slots are in use](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/paged-cache-arrays.svg)

Diagram: follow request 0 (yellow). The marks 0 and 3 cut out its part of the list, which names pages 5, 2 and 9 in reading order. The last-page length says that only 3 slots of page 9 are in use, so the request has 4 + 4 + 3 = 11 tokens. The other requests are drawn without arrows. The pool is the one in the code below. Source: [attention_kernels_in_practice_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/attention_kernels_in_practice_diagrams.py).

The cost of the indirection is real but modest. The [vLLM paper](https://arxiv.org/pdf/2309.06180) (Kwon et al., 2023) measured its original paged kernel at 20 to 26% slower than a contiguous one, from the table lookups, extra branches and variable lengths. The authors judged this acceptable because it affects only attention and buys much better memory use.

### A page table is a sparse matrix

The [FlashInfer paper](https://arxiv.org/html/2501.01005) (Ye et al., 2025) makes an observation that unifies several cache designs.

- Draw a grid with one row per query and one column per cache slot.
- Mark the slots each query attends to.
- A paged cache gives a matrix made of dense blocks with empty space between them. This is a standard format, the **block-sparse matrix**.

The same picture covers:

- Paged caches (blocks are pages).
- Prefix trees, where several requests share the same early pages. See [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md).
- Tree-shaped attention in [speculative decoding](../02-inference-optimisation/speculative-decoding.md).
- Masks that drop unimportant tokens from the cache. See [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md).

![Diagram: four grids with one row per query and one column per cache slot. A paged cache fills scattered blocks. A shared prefix fills the same two blocks in every row. A draft tree fills the prompt in every row and then one branch per row. Dropped tokens leave gaps inside the blocks of the first grid](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/page-table-as-matrix.svg)

Diagram: the four cases on the same grid, with the slots each query reads in blue. The first is the page table from the previous section: request 0 reads pages 5, 2 and 9, and uses 3 slots of the last one. The other three are examples made up for this picture. Source: [attention_kernels_in_practice_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/attention_kernels_in_practice_diagrams.py).

One kernel template that understands block-sparse input then serves all of them. Its inner step is: gather the needed rows from scattered global memory into a contiguous tile in shared memory, then run ordinary dense tensor-core arithmetic on the tile.

### Shared prefixes

When many requests share a long prefix, such as a system prompt, a naive kernel reads the prefix once per request.

- FlashInfer splits the problem in two: attention of all the requests over the shared prefix, and attention of each request over its own suffix.
- The shared part is a dense block with many query rows, so the prefix is loaded into shared memory once and reused by all of them.
- No data is moved in the cache. Only the index arrays differ.
- The two partial results are then combined exactly, using the rule in the next section.

### Combining partial results

A kernel often computes attention over part of the keys and must combine it with another part later. This is exact, not approximate.

For any set of keys $I$, keep two things ([FlashInfer documentation](https://docs.flashinfer.ai/tutorials/recursive_attention.html)):

- The output over that set alone, $\mathbf{v}(I)$.
- The log of the summed exponentials of the scores, $s(I) = \log \sum_{i \in I} \exp(s_i)$.

Two disjoint sets then merge as:

$$s(I \cup J) = \log\left(e^{s(I)} + e^{s(J)}\right), \qquad \mathbf{v}(I \cup J) = \frac{e^{s(I)}\,\mathbf{v}(I) + e^{s(J)}\,\mathbf{v}(J)}{e^{s(I)} + e^{s(J)}}$$

- This is the online softmax from FlashAttention, stated as a rule for combining any two pieces.
- It is what allows a long cache to be split between thread blocks, a prefix to be computed once, or a cache to be spread over several devices.

### Balancing uneven work

If each request gets one thread block, the block holding the 50,000-token request finishes long after the rest. Most of the chip sits idle.

FlashInfer's scheduler evens this out:

1. Add up the total key length to be processed.
2. Divide by the number of thread blocks to get a target chunk size.
3. Cut long caches into chunks of at most that size.
4. Hand chunks to blocks, longest first, always to the least-loaded block.
5. Merge the chunks' partial outputs with the rule above.

Two constraints shape the design, both from the paper:

- **Determinism.** The merge order is fixed for given lengths, with no atomic additions, so the same input gives the same output.
- **CUDA graphs.** Serving engines replay a recorded sequence of kernel launches to avoid launch overhead, which requires launch settings to be constant. See [Graph compilation and operator fusion](../02-inference-optimisation/graph-compilation-and-operator-fusion.md). The scheduler keeps the launch settings fixed and puts the changing plan in arrays the kernel reads.

### Grouped-query attention

Modern models let several query heads share one key and value head. See [Self-attention](../../theory/02-architecture/self-attention.md).

- Giving each query head its own thread block would load the same keys several times.
- FlashInfer instead treats the query heads of a group as extra query rows. One load of the shared keys serves the whole group.
- This matters most in decode, where there is otherwise one query row.

### Reported results

The FlashInfer paper reports, for its own benchmarks:

| Setting | Result |
|---|---|
| Serving, against compiler-generated kernels | 29 to 69% lower time between tokens |
| Long-context inference | 28 to 30% lower latency |
| Parallel generation from a shared prefix | 13 to 17% faster |

FlashInfer was integrated into vLLM, SGLang and MLC-Engine according to the paper. See [Serving engines compared](../05-serving-systems/serving-engines-compared.md).

## Paged decode attention in code

A toy version in NumPy: three requests share a pool of pages, and the same answer is computed three ways. It demonstrates the bookkeeping and the merge rule, not speed.

```python
# Toy decode attention over a paged KV cache, in three ways that must agree.
# The last two columns say whether each way matches the reference to 12 decimal places.
import numpy as np
rng = np.random.default_rng(0)
PAGE, D = 4, 8                                    # tokens per page, head dimension

# A shared pool of pages, as in a paged KV cache. Rows are (page, slot, dim).
pool_k = rng.standard_normal((16, PAGE, D))
pool_v = rng.standard_normal((16, PAGE, D))

# Page table for 3 requests, in the flattened form FlashInfer's API uses.
page_lists = [[5, 2, 9], [0], [7, 3, 12, 1]]      # which pool pages each request owns
last_len = [3, 2, 4]                              # tokens used in each request's last page
kv_indptr = np.cumsum([0] + [len(p) for p in page_lists])
kv_page_indices = np.concatenate(page_lists)
q = rng.standard_normal((3, D))                   # one query row per request (decode)

def gather(i):
    """Collect request i's keys and values from scattered pages."""
    pages = kv_page_indices[kv_indptr[i]:kv_indptr[i + 1]]
    n = PAGE * (len(pages) - 1) + last_len[i]
    return pool_k[pages].reshape(-1, D)[:n], pool_v[pages].reshape(-1, D)[:n]

def reference(qi, K, V):
    s = K @ qi / np.sqrt(D)
    w = np.exp(s - s.max())
    return (w / w.sum()) @ V

def state(qi, K, V):
    """Attention state of one chunk: (output of the chunk alone, log-sum-exp of scores)."""
    s = K @ qi / np.sqrt(D)
    lse = s.max() + np.log(np.exp(s - s.max()).sum())
    return np.exp(s - lse) @ V, lse

def merge(a, b):
    (va, sa), (vb, sb) = a, b
    s = np.logaddexp(sa, sb)
    return np.exp(sa - s) * va + np.exp(sb - s) * vb, s

print(f"{'request':>7} {'pages':>14} {'tokens':>6} {'page by page':>13} {'two halves':>11}")
for i in range(3):
    K, V = gather(i)
    ref = reference(q[i], K, V)
    # (a) one page at a time, merging states: what a kernel loop over pages does
    pages = kv_page_indices[kv_indptr[i]:kv_indptr[i + 1]]
    st = None
    for j, p in enumerate(pages):
        n = last_len[i] if j == len(pages) - 1 else PAGE
        cur = state(q[i], pool_k[p, :n], pool_v[p, :n])
        st = cur if st is None else merge(st, cur)
    # (b) split a long cache in two, as if two thread blocks shared the work
    h = len(K) // 2
    two = state(q[i], K, V) if h == 0 else merge(state(q[i], K[:h], V[:h]), state(q[i], K[h:], V[h:]))
    print(f"{i:>7} {str([int(p) for p in pages]):>14} {len(K):>6} "
          f"{str(np.abs(st[0] - ref).max() < 1e-12):>13} {str(np.abs(two[0] - ref).max() < 1e-12):>11}")

# Work per thread block if each request gets one block, against splitting evenly.
lens = [len(gather(i)[0]) for i in range(3)]
print("\ntokens per request:", lens, "-> longest block does", f"{max(lens) / sum(lens):.0%}", "of the work")
```

Output:

```text
request          pages tokens  page by page  two halves
      0      [5, 2, 9]     11          True        True
      1            [0]      2          True        True
      2  [7, 3, 12, 1]     16          True        True

tokens per request: [11, 2, 16] -> longest block does 55% of the work
```

Walking through it:

1. **The pool.** `pool_k` and `pool_v` hold 16 pages of 4 tokens each. No request owns a contiguous region.
2. **The page table.** `page_lists` says which pages each request owns. `kv_indptr` and `kv_page_indices` are the flattened form shown earlier.
3. **`gather`** follows the table to collect one request's keys and values, trimming the unused part of the last page.
4. **`reference`** is plain attention on the gathered keys: the answer to match.
5. **`state` and `merge`** implement the rule above. `state` returns a chunk's own output and the log-sum of its scores. `merge` combines two states.
6. **Page by page.** The loop visits one page at a time and merges as it goes, never building the contiguous copy. The result matches the reference.
7. **Two halves.** Splitting a cache in two and merging also matches. This is what the load-balancing scheduler relies on.
8. **The last line** shows the imbalance. With one thread block per request, the longest request does 55% of the work.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| A kernel per chip generation | Close to peak speed on that chip | Rewritten for each generation; older kernels may not run at all on new instructions |
| Paged cache | Little wasted memory, easy sharing | Indirection in the kernel |
| Larger pages | More contiguous reads | More memory wasted in part-filled pages |
| Block-sparse template | One kernel covers many cache layouts | More complex than a dense kernel |
| Splitting long caches across blocks | Even load | A merge step and a workspace for partial outputs |
| 8-bit attention | Higher tensor-core throughput, smaller cache | Rounding error that must be managed |
| Hand-written kernel | Best speed | Scarce expertise; a compiler-generated kernel is easier to change |

## Common confusions

- **"FlashAttention makes decode fast."** Its main gain is for square shapes. Decode with a cache has one query row and is limited by memory traffic.
- **"Attention kernels are just two matrix multiplications."** The softmax between them is the hard part, because it runs on much slower units.
- **"Newer FlashAttention versions are new algorithms."** The mathematics is unchanged since version 1. The versions differ in how the work is scheduled on a particular chip.
- **"A paged cache must be copied into one array before attention."** The kernel reads pages in place and merges exactly.
- **"Splitting attention across chunks is an approximation."** With the log-sum carried along, the merge is exact up to rounding.
- **"FlashInfer replaces FlashAttention."** It uses the FlashAttention algorithms inside templates built for serving's ragged, paged inputs.
- **"Peak tensor-core speed is what matters for serving."** In decode the tensor cores are mostly waiting for memory.

## Related concepts

- [FlashAttention](../02-inference-optimisation/flash-attention.md): the tiling and online softmax these kernels share.
- [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md): the paged cache the decode kernel reads.
- [KV caching](../02-inference-optimisation/kv-caching.md): what is in the cache.
- [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md): the memory rules these kernels obey.
- [Asynchronous data movement](asynchronous-data-movement.md) and [Tensor core instructions](tensor-core-instructions.md): the hardware features versions 3 and 4 use.
- [Kernel languages](kernel-languages.md): CUDA, Triton and CuTe DSL.
- [Profiling and utilisation](profiling-and-utilisation.md): how the percentages of peak are measured.
- [Self-attention](../../theory/02-architecture/self-attention.md): the operation itself.

## Sources

- Dao (2023), [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/pdf/2307.08691)
- Shah et al. (2024), [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/pdf/2407.08608)
- Zadouri et al. (2026), [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/html/2603.05451v1)
- ICLR Blogposts (2026), [The Evolution of FlashAttention](https://iclr-blogposts.github.io/2026/blog/2026/the-evolution-of-flashattention/)
- Shankar et al. (2026), [Low Precision Flash Attention 4: End-to-End Block-Scaled Attention for Blackwell](https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/) (PyTorch blog)
- Ye et al. (2025), [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/html/2501.01005)
- FlashInfer, [KV-Cache Layout in FlashInfer](https://docs.flashinfer.ai/tutorials/kv_layout.html) and [Attention States and Recursive Attention](https://docs.flashinfer.ai/tutorials/recursive_attention.html) (read December 2026)
- Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180)
