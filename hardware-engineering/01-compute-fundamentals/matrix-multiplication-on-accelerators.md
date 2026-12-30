# Matrix multiplication on accelerators

## In one sentence

Almost all the arithmetic in a language model is matrix multiplication, so accelerators, libraries and number formats are all designed around doing that one operation as fast as possible.

## Why it matters

- Over 99% of the arithmetic in a transformer layer is matrix multiplication. Speed it up and the model speeds up.
- It explains hardware design. Tensor cores, wide vector instructions and whole chips exist to multiply matrices.
- The **shape** of the multiplication decides whether the limit is arithmetic speed or memory speed. This is why reading a prompt and generating a reply behave so differently.
- Nobody writes this code from scratch. A small set of libraries does it, and knowing what they do explains many performance surprises.

## The operation

Multiplying an $M \times K$ matrix $A$ by a $K \times N$ matrix $B$ gives an $M \times N$ matrix $C$. Each entry of $C$ is a dot product of a row of $A$ with a column of $B$.

The cost is about $2MNK$ arithmetic operations: $MNK$ multiplications and as many additions.

Libraries call the general form **GEMM**, for general matrix multiply. It computes

$$C \leftarrow \alpha AB + \beta C$$

where $\alpha$ and $\beta$ are plain numbers and $C$ is overwritten with the result ([NVIDIA guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)).

## Where matrix multiplication appears in an LLM

Every linear layer is one. If $T$ tokens are being processed, each with a vector of size $d$, the activations form a $T \times d$ matrix. Applying a weight matrix of size $d \times d_{out}$ is a GEMM.

| Part of the model | Multiplication |
|---|---|
| Attention projections | Activations times $W_Q$, $W_K$, $W_V$, $W_O$ |
| Attention scores | Queries times keys, $QK^\top$ |
| Attention mixing | Attention weights times values |
| Feed-forward block | Activations times two or three large weight matrices |
| Unembedding | Final activations times the vocabulary matrix |

Everything else, normalisation, activation functions, softmax and position rotations, touches each number a handful of times. It is real work but small by comparison.

See [self-attention](../../theory/02-architecture/self-attention.md) and [feed-forward networks and activations](../../theory/02-architecture/feed-forward-and-activations.md) for what each multiplication is for.

## Counting it

```python
# Two questions about a transformer layer:
#   1. What share of its arithmetic is matrix multiplication?
#   2. Is each multiplication limited by arithmetic speed or by memory speed?
d, d_ff, heads, kv_heads, head_dim = 4096, 14336, 32, 8, 128      # a Llama-3-8B-sized layer

def layer_flops(T):
    """Floating-point operations for one layer on T tokens (prompt of length T)."""
    kv = kv_heads * head_dim
    matmul = {
        "attention projections": 2 * T * d * (d + kv + kv + d),   # W_Q, W_K, W_V, W_O
        "attention scores and mixing": 2 * 2 * heads * T * T * head_dim,
        "feed-forward": 2 * T * d * d_ff * 3,                     # gate, up, down
    }
    other = T * (2 * 8 * d + 6 * d_ff + heads * 5 * T)            # norms, activation, softmax
    return matmul, other

for T in [1, 4096]:
    matmul, other = layer_flops(T)
    total = sum(matmul.values()) + other
    print(f"T = {T}: {total:.2e} operations per layer")
    for name, f in matmul.items():
        print(f"   {name:<28} {f / total:6.1%}")
    print(f"   {'everything else':<28} {other / total:6.2%}")

def intensity(M, N, K, bytes_per_number=2):
    """Operations per byte moved for C[MxN] = A[MxK] @ B[KxN]."""
    return 2 * M * N * K / (bytes_per_number * (M * K + K * N + M * N))

RIDGE = 990e12 / 3.35e12                  # H100: peak tensor-core operations / memory bytes per second
print(f"\nH100 ridge point: {RIDGE:.0f} operations per byte\n")
print(f"{'case':<34} {'M x K x N':<20} {'ops per byte':>12}  limit")
for case, M in [("decode, 1 sequence", 1), ("decode, batch of 64", 64),
                ("decode, batch of 512", 512), ("prefill, 4,096 tokens", 4096)]:
    i = intensity(M, d_ff, d)             # the feed-forward up-projection: tokens x d times d x d_ff
    print(f"{case:<34} {f'{M} x {d} x {d_ff}':<20} {i:>12.1f}  {'arithmetic' if i > RIDGE else 'memory'}")
```

Output:

```text
T = 1: 4.36e+08 operations per layer
   attention projections         19.2%
   attention scores and mixing    0.0%
   feed-forward                  80.7%
   everything else               0.03%
T = 4096: 2.06e+12 operations per layer
   attention projections         16.6%
   attention scores and mixing   13.3%
   feed-forward                  69.9%
   everything else               0.16%

H100 ridge point: 296 operations per byte

case                               M x K x N            ops per byte  limit
decode, 1 sequence                 1 x 4096 x 14336              1.0  memory
decode, batch of 64                64 x 4096 x 14336            62.7  memory
decode, batch of 512               512 x 4096 x 14336          441.1  arithmetic
prefill, 4,096 tokens              4096 x 4096 x 14336        1792.0  arithmetic
```

Walking through it:

1. The sizes are those of one layer of an 8-billion-parameter model: width 4,096, feed-forward width 14,336.
2. `layer_flops` counts operations for $T$ tokens. The matrix multiplications are counted exactly as $2MNK$. "Everything else" is a generous estimate of a few operations per number.
3. For one token, matrix multiplication is 99.97% of the arithmetic. The feed-forward block alone is about 81%.
4. For a 4,096-token prompt, it is still 99.84%. The attention score and mixing steps now matter, at 13%, because they grow with the square of the length.
5. The $T = 1$ case ignores attention over earlier cached tokens, which adds a little during generation.
6. `intensity` computes operations per byte moved for one multiplication, counting the two inputs and the output at 2 bytes per number.
7. `RIDGE` is the hardware's own ratio: peak operations per second divided by memory bytes per second. For an H100 it is about 296 (my arithmetic, from the figures in [GPU architecture and the roofline model](gpu-architecture-and-roofline.md)).
8. Below the ridge, memory is the limit. Above it, arithmetic is. One sequence gives 1.0 operations per byte, nearly three hundred times below the ridge. A 4,096-token prompt gives 1,792, well above it.
9. In this simplified count, the crossover is at a batch of a few hundred sequences.

The count is a model, not a measurement. Real kernels have overheads, and the KV cache adds memory traffic during generation.

![Diagram: two full-width bars showing how one layer's arithmetic is divided. For one token, attention projections take 19.2% and the feed-forward block 80.7%. For a prompt of 4,096 tokens, projections take 16.6%, attention scores and mixing 13.3% and the feed-forward block 69.9%. Everything else is a sliver at the right-hand end, 0.03% and 0.16%](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/where-the-arithmetic-goes.svg)

Diagram: the output above, drawn to scale. The feed-forward block (yellow) does most of the work in both cases. Attention scores and mixing are too small to show for one token. The mark at the right-hand end points to everything else, which is about one pixel wide even in the second bar. The bars show shares, not totals: the prompt needs about 4,700 times as many operations (my arithmetic). Source: [matrix_multiplication_on_accelerators_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/matrix_multiplication_on_accelerators_diagrams.py).

## Shape decides the bottleneck

The NVIDIA guide gives the rule. For $A$ of size $M \times K$ and $B$ of size $K \times N$, the operations per byte simplify to

$$\frac{MNK}{MK + NK + MN}$$

Its two examples, for the older V100 GPU whose own ratio is 138.9:

| Shape | Operations per byte | Verdict |
|---|---|---|
| $8192 \times 8192 \times 8192$ | 2,730 | Limited by arithmetic |
| $8192 \times 128 \times 8192$ | 124.1 | Limited by memory |

For an LLM this maps directly onto the two phases of inference:

| Phase | Shape | Name | Limit |
|---|---|---|---|
| Prefill | Many tokens times a weight matrix | Matrix times matrix | Arithmetic |
| Decode, one sequence | One token times a weight matrix | Matrix times vector | Memory |
| Decode, large batch | Many sequences' tokens times a weight matrix | Matrix times matrix | Moves towards arithmetic |

When one side of the multiplication is a single row, every weight is loaded from memory and used exactly once. The arithmetic units mostly wait. This is the same conclusion as the [roofline model](gpu-architecture-and-roofline.md), reached from the shape of the matrices.

It is also why [batching](../02-inference-optimisation/batching-and-paged-attention.md) is so effective: each weight loaded is reused for every sequence in the batch.

![Animation: the same weight matrix multiplied by one token and by eight tokens](../../visuals/gifs/hardware-engineering/01-compute-fundamentals/matmul-shape-decides.gif)

Animation: the same 6 by 6 weight matrix used two ways. With one token (decode), each weight is read from memory, used in one multiplication and dropped: 36 weights read, 36 multiplications. With eight tokens (prefill), each weight read is used eight times: the same 36 weights read, 288 multiplications. The memory traffic for the weights is the same, so the work done per byte moved is eight times higher, which is what moves an operation from the memory limit towards the arithmetic limit. Source: [matrix_multiplication_on_accelerators.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/matrix_multiplication_on_accelerators.py).

## BLAS: the standard interface

**BLAS** (Basic Linear Algebra Subprograms) is the long-standing interface for these routines. It has three levels ([netlib](https://www.netlib.org/blas/)):

| Level | Operations | Example in an LLM |
|---|---|---|
| 1 | Vector with vector | A dot product |
| 2 | Matrix with vector | One token through a linear layer |
| 3 | Matrix with matrix | A prompt or a batch through a linear layer |

The reference implementation is deliberately simple and not optimised. Real speed comes from implementations tuned to each machine, supplied by hardware vendors or built by projects that tune automatically.

On NVIDIA GPUs the implementation is **cuBLAS** ([documentation](https://docs.nvidia.com/cuda/cublas/), read December 2026).

- It follows the BLAS convention inherited from Fortran: matrices are stored column by column.
- A companion library, **cuBLASLt**, is a lightweight interface dedicated to GEMM, with flexible data layouts, mixed input and compute types, and a choice of algorithm.

Deep learning frameworks call these libraries, or their own kernels built the same way, whenever you write `A @ B`.

## How a fast multiplication is built

The naive method is three nested loops. It is slow because it ignores how memory works: it keeps fetching numbers from distant memory, uses each once and discards it.

Fast implementations reorganise the same arithmetic so that data is loaded once and reused many times while it sits in fast memory.

### On a CPU

The classic design is by [Goto and van de Geijn](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf). Its layers:

1. **Block.** Cut the matrices into pieces sized to fit the processor's caches. The paper's guidance is that a packed block of $A$ should fill a large part of the level-2 cache.
2. **Pack.** Copy each block into a contiguous buffer. A sub-block of a large matrix is scattered in memory. Packing makes it compact, which reduces the number of memory pages the processor must track. The paper shows that the page-lookup table (the TLB) can be a tighter limit than the cache itself.
3. **Micro-kernel.** A small hand-tuned loop that multiplies tiny pieces while keeping the partial results in registers, the fastest storage there is. It uses vector instructions to do several operations per instruction.

See [CPU inference](cpu-inference.md) for the vector instructions.

### On a GPU

The same idea applies with different levels of memory:

| CPU | GPU |
|---|---|
| Blocks sized for the level-2 cache | Tiles sized for an SM's shared memory |
| Packing into contiguous buffers | Loading tiles into shared memory, arranged to avoid conflicts |
| Micro-kernel in vector registers | Tensor-core instructions on register fragments |

![Diagram: two columns, a CPU and a GPU, with the same three steps. One piece of a matrix in main memory is copied to a small memory near the arithmetic: the level-2 cache or an SM's shared memory. Parts of the copy then go to registers and on to a vector instruction or a tensor core](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/cpu-and-gpu-levels.svg)

Diagram: follow one piece of the matrix (yellow) downwards. On both machines it is copied to a smaller, faster memory, and small parts of the copy feed the arithmetic. Only the names differ. The drawing is not to scale. It shows one of the two matrices, and leaves out the results, which travel back up the same way. Source: [matrix_multiplication_on_accelerators_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/matrix_multiplication_on_accelerators_diagrams.py).

Each step has its own note: [tiling for matrix multiplication](../03-gpu-kernels/tiling-for-matrix-multiplication.md), [swizzling](../03-gpu-kernels/swizzling.md) and [tensor core instructions](../03-gpu-kernels/tensor-core-instructions.md).

### Practical consequences of how tensor cores work

The NVIDIA guide notes two effects worth knowing:

- **Sizes that are multiples of 8 run best.** Tensor cores can be used at any size with current libraries, but for 16-bit numbers the guide recommends dimensions in multiples of 8 for full efficiency, and 64 on some later GPUs.
- **Performance moves in steps.** Work is cut into fixed-size tiles and spread over the GPU's processing units. A slightly larger matrix can need one more round of tiles. The guide shows a case where growing one dimension from 1,536 to 1,544 roughly halves the measured throughput.

Model widths are usually round multiples of 64 or more, which fits this guidance.

## Precision changes the speed

A multiplication on smaller numbers is faster for two reasons: less data to move, and more arithmetic units fit in the same silicon.

Chip makers therefore quote peak speed per format. Google's eighth-generation TPUs are quoted at 12.6 and 10.1 quadrillion operations per second for 4-bit floating point ([Google, 2026](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)), and other vendors do the same for 8-bit and 4-bit formats. A headline figure only means something alongside its format.

See [number formats](number-formats.md) and [quantisation](../02-inference-optimisation/quantisation.md).

## It is the kernel, not the algorithm

There are algorithms that use fewer multiplications than the schoolbook method. Strassen's is the classic. In 2022, [AlphaTensor](https://www.nature.com/articles/s41586-022-05172-4) used reinforcement learning to find new ones, including a way to multiply $4 \times 4$ matrices in 47 multiplications in a restricted arithmetic, against 49 for Strassen applied twice.

These have had little effect on LLM practice so far. The engineering in this note is about doing the schoolbook algorithm with the least wasted memory traffic, and that is where the large factors are.

A CPU example makes the point. In 2024 a contributor rewrote the matrix kernels in the `llamafile` project, mainly by unrolling loops so that each loaded vector is reused several times. Her profile showed matrix multiplication taking 95% of run time, and she reported prompt processing 30% to 500% faster on some weight formats ([Tunney, 2024](https://justine.lol/matmul/)). Same algorithm, same hardware, better use of registers.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Vendor library (cuBLAS and similar) | Tuned for the hardware; no effort | A black box; fixed set of shapes and formats |
| Hand-written kernel | Can fuse steps and fit unusual layouts | Hard to write; tied to one architecture |
| Larger batch | More reuse per weight loaded | Higher latency per request; more memory |
| Lower precision | More operations per second; less data | Accuracy risk |
| Dimensions as round multiples | Full tensor-core efficiency | Slightly constrains model design |

## Common confusions

- **"GPUs are fast because they have many cores."** For LLMs they are fast because they have units built for matrix multiplication and the memory bandwidth to feed them.
- **"Matrix multiplication is always limited by arithmetic."** Only when both matrices are large. One token times a weight matrix is limited by memory.
- **"A chip's quoted operations per second tells you its token speed."** For generation at small batch, memory bandwidth sets the speed.
- **"Faster algorithms like Strassen are what make libraries fast."** Libraries get their speed from blocking, packing and tuned kernels for the standard algorithm.
- **"Framework code does the multiplication."** The framework hands it to a library or compiled kernel.
- **"Any matrix size is equally efficient."** Sizes that fit the hardware's tile and vector widths run measurably better.

## Related concepts

- [GPU architecture and the roofline model](gpu-architecture-and-roofline.md): arithmetic limit against memory limit.
- [Number formats](number-formats.md): what the numbers being multiplied look like.
- [CPU inference](cpu-inference.md): the same operation with vector instructions.
- [Memory technology](memory-technology.md): where the bytes come from.
- [Tiling for matrix multiplication](../03-gpu-kernels/tiling-for-matrix-multiplication.md): the GPU blocking scheme in detail.
- [Tensor core instructions](../03-gpu-kernels/tensor-core-instructions.md): the GPU micro-kernel.
- [Swizzling](../03-gpu-kernels/swizzling.md): arranging tiles in shared memory.
- [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md): changing the shape to raise reuse.
- [Feed-forward networks and activations](../../theory/02-architecture/feed-forward-and-activations.md): the largest multiplications in the model.

## Sources

- NVIDIA, [Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- NVIDIA, [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/) (read December 2026)
- netlib, [BLAS (Basic Linear Algebra Subprograms)](https://www.netlib.org/blas/)
- Goto and van de Geijn (2008), [Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf)
- Fawzi et al. (2022), [Discovering faster matrix multiplication algorithms with reinforcement learning](https://www.nature.com/articles/s41586-022-05172-4)
- Tunney (2024), [LLaMA Now Goes Faster on CPUs](https://justine.lol/matmul/)
- Gupta and Mugazambi, Google (2026), [Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)
