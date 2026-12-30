# Tiling for matrix multiplication

## In one sentence

Tiling cuts a large matrix multiplication into nested rectangular pieces, one size for each level of the GPU, so that every value fetched from slow memory is reused many times from fast memory before it is thrown away.

## Why it matters

- Matrix multiplication is where almost all LLM compute goes: every linear layer, and both products inside attention.
- Written the obvious way, it is limited by memory traffic, and the arithmetic units sit mostly idle.
- Tiling is the main reason a tuned kernel can be tens of times faster than a naive one on the same GPU.
- The same idea, applied to attention instead of a plain product, is [FlashAttention](../02-inference-optimisation/flash-attention.md).

Background needed: threads, warps and blocks from [CUDA execution model](cuda-execution-model.md), and the memory levels and roofline from [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md).

Terms:

- **GEMM** means general matrix multiply, $C = \alpha AB + \beta C$. Kernel code and documentation use it as the name for matrix multiplication.
- $A$ is $M \times K$, $B$ is $K \times N$ and $C$ is $M \times N$. So $K$ is the dimension that is summed over.
- A **multiply-add** is one step $c \mathrel{+}= a \times b$.

## The problem

The obvious kernel gives each thread one element of $C$.

- That thread reads a row of $A$ and a column of $B$, $K$ values each, from global memory.
- It does $K$ multiply-adds.
- So it does 1 multiply-add for every 2 values loaded, however large the matrices are.

That ratio is the kernel's arithmetic intensity, and here it is very low. Global memory is the slowest level of the GPU, so the kernel is firmly on the memory-limited side of the roofline. In Simon Boehm's worklog, this version reaches 309 GFLOP/s on an A6000, 1.3% of what NVIDIA's cuBLAS library achieves on the same card.

The waste is easy to see. Element $A_{ik}$ is needed for every output in row $i$, which is $N$ different threads. Each of them fetches it from global memory separately.

## Key observation

Take a small piece of $A$ with $b_M$ rows and $b_K$ columns, and a small piece of $B$ with $b_K$ rows and $b_N$ columns. Their product is a $b_M \times b_N$ contribution to $C$.

- Values loaded: $b_K (b_M + b_N)$.
- Multiply-adds done: $b_M \, b_N \, b_K$.
- Multiply-adds per value loaded: $\dfrac{b_M b_N}{b_M + b_N}$, which is $b/2$ for square tiles of side $b$.

So the reuse grows with the tile size. A $64 \times 64$ tile does 32 multiply-adds per value loaded, against 0.5 for the naive kernel.

The catch: the two pieces must sit somewhere fast while they are being reused. Fast memory is small. So the tile size at each level is set by how much that level of memory can hold.

## Three levels of tile

The GPU has three levels of memory, and a fast kernel tiles once for each.

| Tile | Owned by | Data moves from | To | Size limited by |
|---|---|---|---|---|
| Block tile | One thread block | Global memory | Shared memory | Shared memory per block |
| Warp tile | One warp | Shared memory | Registers | Registers; the block tile it must divide |
| Thread tile, or instruction tile | One thread (CUDA cores), or one tensor core instruction | Registers | The arithmetic units | Registers per thread; fixed instruction shapes |

Working down:

1. **Block tile.** The grid is laid over $C$. Each block owns one $b_M \times b_N$ patch of $C$. It walks along $K$ in steps of $b_K$. At each step it copies a $b_M \times b_K$ piece of $A$ and a $b_K \times b_N$ piece of $B$ into shared memory.
2. **Warp tile.** The block's patch is divided among its warps. Each warp reads what it needs from shared memory into registers.
3. **Thread tile.** On CUDA cores, each thread owns a small $t_M \times t_N$ patch. For each position along $K$ it reads $t_M$ values of $A$ and $t_N$ values of $B$ into registers and forms all $t_M t_N$ products. That is an outer product, and every register value is reused several times.

With tensor cores the lowest level changes. The warp tile is covered by fixed-size [tensor core instructions](tensor-core-instructions.md) instead of per-thread outer products. The upper two levels stay the same.

Each thread keeps its part of the running total in registers, as **accumulators**, for the whole walk along $K$. They are written out only at the end.

CUTLASS states the whole structure as one loop nest (shortened from its [Efficient GEMM](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) page):

```cpp
for (cta_n = 0; cta_n < GemmN; cta_n += CtaTileN)             // each thread block
 for (cta_m = 0; cta_m < GemmM; cta_m += CtaTileM)            //   (run in parallel)
  for (cta_k = 0; cta_k < GemmK; cta_k += CtaTileK)           // the main loop: one stage per step
   for (warp_n = 0; warp_n < CtaTileN; warp_n += WarpTileN)   // each warp
    for (warp_m = 0; warp_m < CtaTileM; warp_m += WarpTileM)  //   (run in parallel)
     for (warp_k = 0; warp_k < CtaTileK; warp_k += WarpTileK)
      for (mma_k = 0; mma_k < WarpTileK; mma_k += MmaK)       // each tensor core instruction
       for (mma_n = 0; mma_n < WarpTileN; mma_n += MmaN)
        for (mma_m = 0; mma_m < WarpTileM; mma_m += MmaM)
          mma_instruction(d, a, b, c);
```

Reading it:

1. The two outer loops are not real loops. Each iteration is a different thread block, and they run in parallel across the SMs.
2. The `cta_k` loop is a real loop inside each block. It is called the **main loop**, and each step loads one new pair of tiles.
3. The two warp loops are again parallelism, across the warps of the block.
4. The innermost loops are a short, fixed sequence of instructions inside each warp.

![Animation: one block tile of C stepping along K, with counters for values loaded and multiply-adds, then the three nested tile sizes](../../visuals/gifs/hardware-engineering/03-gpu-kernels/matmul-tiling-levels.gif)

Animation: the sizes used in the simulation below. One thread block owns a $64 \times 64$ tile of $C$ and walks along $K$ in 8 steps. Each step loads 1,024 values from main memory and does 32,768 multiply-adds, so the block does 32 multiply-adds per value loaded, against 0.5 for the naive kernel. The second half shows the three nested tiles from the table above. The $64 \times 64$ block tile is the one from the simulation. The $32 \times 32$ warp tile is chosen for illustration, and $16 \times 8$ is the output shape of the `m16n8k16` [tensor core instruction](tensor-core-instructions.md). Source: [tiling_for_matrix_multiplication.py](../../visuals/src/hardware-engineering/03-gpu-kernels/tiling_for_matrix_multiplication.py).

## A runnable simulation

NumPy only, no GPU. It carries out a block-tiled and thread-tiled multiplication, checks the answer, and counts loads from each level of memory.

```python
import numpy as np

rng = np.random.default_rng(0)
M, N, K = 128, 128, 64                 # C (M x N) = A (M x K) @ B (K x N)
A = rng.standard_normal((M, K))
B = rng.standard_normal((K, N))

# 1. Tile sizes: one block owns a BM x BN patch of C and walks along K in steps of BK;
#    one thread owns a TM x TN patch inside the block's patch
BM, BN, BK = 64, 64, 8
TM, TN = 8, 8
threads_per_block = (BM // TM) * (BN // TN)

C = np.zeros((M, N))
global_loads = shared_loads = multiply_adds = 0

for bm in range(0, M, BM):                             # each (bm, bn) pair is one thread block
    for bn in range(0, N, BN):
        acc = np.zeros((BM, BN))                       # accumulators, held in the threads' registers
        for bk in range(0, K, BK):                     # the main loop
            # 2. The block copies one tile of A and one tile of B from global to shared memory
            As = A[bm:bm + BM, bk:bk + BK].copy()
            Bs = B[bk:bk + BK, bn:bn + BN].copy()
            global_loads += As.size + Bs.size

            # 3. Each thread reads a few values into registers and reuses every one of them
            for tm in range(0, BM, TM):
                for tn in range(0, BN, TN):            # each (tm, tn) pair is one thread
                    for dot in range(BK):
                        reg_m = As[tm:tm + TM, dot]    # TM values from shared memory
                        reg_n = Bs[dot, tn:tn + TN]    # TN values from shared memory
                        shared_loads += TM + TN
                        acc[tm:tm + TM, tn:tn + TN] += np.outer(reg_m, reg_n)
                        multiply_adds += TM * TN
        C[bm:bm + BM, bn:bn + BN] = acc                # 4. write the finished patch back

print("matches A @ B:", np.allclose(C, A @ B))
print("threads per block:", threads_per_block)

# 5. Compare with the naive kernel: one thread per output, everything read from global memory
outputs = M * N
print(f"multiply-adds per output: {multiply_adds / outputs:.0f} (K = {K})")
print(f"naive: global loads per output = {2 * K}")
print(f"tiled: global loads per output = {global_loads / outputs:.0f}"
      f"  (formula K(BM+BN)/(BM*BN) = {K * (BM + BN) / (BM * BN):.0f})")
print(f"tiled: shared loads per output = {shared_loads / outputs:.0f}"
      f"  (formula K(TM+TN)/(TM*TN) = {K * (TM + TN) / (TM * TN):.0f})")
print(f"global memory traffic cut by {2 * K * outputs / global_loads:.0f}x")

# 6. How the tile sizes set the reuse
for t in (1, 2, 4, 8):
    print(f"thread tile {t}x{t}: {t * t} multiply-adds for {2 * t} shared loads -> {t / 2:.1f} per load")
```

Output:

```text
matches A @ B: True
threads per block: 64
multiply-adds per output: 64 (K = 64)
naive: global loads per output = 128
tiled: global loads per output = 2  (formula K(BM+BN)/(BM*BN) = 2)
tiled: shared loads per output = 16  (formula K(TM+TN)/(TM*TN) = 16)
global memory traffic cut by 64x
thread tile 1x1: 1 multiply-adds for 2 shared loads -> 0.5 per load
thread tile 2x2: 4 multiply-adds for 4 shared loads -> 1.0 per load
thread tile 4x4: 16 multiply-adds for 8 shared loads -> 2.0 per load
thread tile 8x8: 64 multiply-adds for 16 shared loads -> 4.0 per load
```

Walking through it:

1. **Block 1.** Sizes. Each block owns a $64 \times 64$ patch of $C$ and steps along $K$ eight columns at a time. Each thread owns an $8 \times 8$ patch, so a block has 64 threads.
2. **Block 2.** One step of the main loop. Two tiles are copied from global to shared memory: 512 values of $A$ and 512 of $B$. The counter adds 1,024 global loads for the whole block.
3. **Block 3.** The thread level. For each of the 8 positions along $K$ in the tile, a thread reads 8 values of $A$ and 8 of $B$ into registers, then adds their outer product, 64 multiply-adds, to its accumulators.
4. **Block 4.** After the main loop the block writes its finished patch. The result equals `A @ B`.
5. **Block 5.** The counts. Every output still needs $K = 64$ multiply-adds; tiling does not change the arithmetic. Global loads per output fall from 128 to 2. Shared-memory loads per output are 16. Both match the formulas $K(b_M + b_N)/(b_M b_N)$ and $K(t_M + t_N)/(t_M t_N)$.
6. **Block 6.** Reuse at the thread level. A $1 \times 1$ thread tile does half a multiply-add per shared-memory load. An $8 \times 8$ tile does 4.

The same formulas reproduce the counts in Boehm's worklog: $K/32$ global loads per output for $64 \times 64$ block tiles, and $9K/8$ shared-memory loads per output for an $8 \times 1$ thread tile.

## What each step buys in practice

Boehm's measurements, 32-bit floats on an A6000, CUDA cores only (no tensor cores):

| Kernel | GFLOP/s | Relative to cuBLAS |
|---|---|---|
| Naive | 309 | 1.3% |
| Coalesced global-memory access | 1,987 | 8.5% |
| Block tiles cached in shared memory | 2,980 | 12.8% |
| Thread tiles in one dimension | 8,475 | 36.5% |
| Thread tiles in two dimensions | 15,972 | 68.7% |
| Vectorised memory access | 18,237 | 78.4% |
| Tile sizes chosen by search | 19,721 | 84.8% |
| Warp tiles | 21,779 | 93.7% |
| cuBLAS | 23,250 | 100% |

![Diagram: nine horizontal bars of measured speed, from 309 GFLOP/s for the naive kernel to 21,779 with warp tiles and 23,250 for cuBLAS. The two longest steps are thread tiles in one dimension, which add 5,495, and thread tiles in two dimensions, which add 7,497.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/what-tiling-buys.svg)

Diagram: the table drawn to scale. The two steps in which threads start to reuse their registers (yellow) add more speed than any others (my subtraction). In proportion, the first step is the larger one: coalesced reads are 6.4 times as fast as the naive kernel. That gain looks small here only because it starts from so little. Source: [tiling_for_matrix_multiplication_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/tiling_for_matrix_multiplication_diagrams.py).

Points to notice:

- Shared memory alone gives little. The large jumps come when each thread starts reusing register values.
- From the naive kernel to the warp-tiled one is a factor of about 70 (my arithmetic), with no change to the mathematics.
- Alex Armbruster's tensor-core version of the same exercise has the same shape: hierarchical tiling first, then memory-movement refinements, reaching about 96% of cuBLAS on a T4.

## Choosing tile sizes

| Choice | Gain | Cost |
|---|---|---|
| Larger block tile | Fewer fetches from global memory per output | More shared memory per block; fewer blocks, so small problems may not fill every SM; more waste where tiles overhang the matrix edge |
| Larger warp or thread tile | More reuse of each register value | More registers for accumulators, so fewer threads fit on an SM |
| Longer step along $K$ | Fewer main-loop iterations and synchronisations | More shared memory; does not change loads per output |

Details behind the table:

- CUTLASS notes that the accumulators typically take at least half of a thread's register budget. This is why matrix kernels run at low [occupancy](cuda-execution-model.md), and why they need another way to hide memory latency: see [Asynchronous data movement](asynchronous-data-movement.md).
- The best sizes depend on the GPU and on the matrix shape. Boehm found his by benchmarking every sensible combination. Triton has an `autotune` decorator for the same purpose.
- When $M$ and $N$ are small and $K$ is large, there are too few block tiles to occupy the GPU. CUTLASS then splits the $K$ dimension across extra blocks and adds the partial results afterwards ("split-K").
- Which block computes which tile, and in what order, also matters for the L2 cache. That is the threadblock swizzle in [Swizzling](swizzling.md).

## The epilogue

At the end of the main loop, the results are in registers, laid out in whatever way suited the arithmetic. That layout is usually wrong for writing to global memory efficiently.

- A separate final phase, the **epilogue**, passes the results through shared memory and writes them out in a coalesced pattern.
- It is also the natural place for cheap elementwise extras: scaling, adding a bias, an activation function.

CUTLASS kernels are described as prologue, main loop and epilogue for this reason.

## Common confusions

- **Tile versus block.** A tile is a rectangle of data. A thread block is a group of threads. One block usually owns one tile of $C$, so the two words are often used loosely for each other.
- **Tiling does not reduce the arithmetic.** The number of multiply-adds is unchanged. Only the number of slow memory fetches falls.
- **Bigger is not always better.** Tiles are bounded by shared memory and registers, and oversized tiles leave SMs idle on small problems.
- **The block-level "loops" are parallel.** In the CUTLASS loop nest, only the loop along $K$ and the instruction loops are sequential.
- **CPU cache blocking is the same idea.** The difference on a GPU is that the fast memory (shared memory and registers) is managed explicitly by the programmer, not automatically by a cache.

## Related concepts

- [CUDA execution model](cuda-execution-model.md): the thread hierarchy the tiles map onto.
- [Tensor core instructions](tensor-core-instructions.md): what replaces the thread tile on modern kernels.
- [Swizzling](swizzling.md): keeping warp-tile reads from shared memory conflict-free, and ordering block tiles for the L2 cache.
- [Asynchronous data movement](asynchronous-data-movement.md): loading the next block tile while the current one is being multiplied.
- [Kernel languages](kernel-languages.md): Triton and CuTe express tiles directly.
- [FlashAttention](../02-inference-optimisation/flash-attention.md): tiling applied to attention.
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): why loads per operation decide speed.
- [Matrix multiplication on accelerators](../01-compute-fundamentals/matrix-multiplication-on-accelerators.md): the same blocking idea across CPUs and GPUs.

## Sources

- [Efficient GEMM in CUDA, CUTLASS documentation](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) (NVIDIA): the hierarchical loop nest, epilogue, split-K
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM) (Simon Boehm, 2022): step-by-step kernels and measurements
- [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) (Alex Armbruster, 2024)
- [CUTLASS Tutorial: Fast Matrix-Multiplication with WGMMA on NVIDIA Hopper GPUs](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) (Colfax Research): prologue, main loop and epilogue
- [Matrix Multiplication tutorial, Triton documentation](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html): block tiles and autotuning
