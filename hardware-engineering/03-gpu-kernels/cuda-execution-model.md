# CUDA execution model

## In one sentence

A GPU program runs one small function, called a kernel, as a very large number of threads at once, and those threads are grouped into warps, blocks and a grid, each of which maps onto a specific piece of hardware.

## Why it matters

- Every fast LLM kernel (matrix multiplication, attention, normalisation) is written against this model.
- The groupings decide what can share memory, what runs in lock step, and what can be scheduled independently.
- Most kernel performance problems are a mismatch between these groupings and the hardware: idle lanes, scattered memory reads, or too few warps to keep the hardware busy.
- The other notes in this folder ([tiling](tiling-for-matrix-multiplication.md), [tensor core instructions](tensor-core-instructions.md), [swizzling](swizzling.md), [asynchronous data movement](asynchronous-data-movement.md)) all assume it.

Background needed: the hardware units and memory levels in [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md).

## The hierarchy at a glance

| Level | What it is | Hardware it maps to | What its members share |
|---|---|---|---|
| Thread | One running copy of the kernel | A slice of an SM's registers | Nothing; registers are private |
| Warp | 32 consecutive threads of a block | One slot of a warp scheduler | The instruction being executed |
| Thread block | Up to 1,024 threads | Exactly one streaming multiprocessor (SM) | Shared memory, and the ability to synchronise |
| Cluster (optional) | A few adjacent blocks | SMs in one graphics processing cluster | Each other's shared memory |
| Grid | All the blocks of one launch | The whole GPU | Global memory only |

Names to know:

- A **kernel** here is a GPU function, not an operating-system kernel.
- A thread block is also called a **cooperative thread array (CTA)**. That is the name used in NVIDIA's assembly-level documentation, and it is why CUTLASS variables are called `cta_m` or `CtaTileM`.
- **Global memory** is the GPU's main memory (HBM). **Shared memory** is the small, fast scratch space inside each SM.
- Clusters exist only on Hopper (compute capability 9.0) and later.

![Animation: four panels showing a grid of thread blocks, one block made of warps, one warp of 32 threads, and one thread](../../visuals/gifs/hardware-engineering/03-gpu-kernels/cuda-hierarchy-zoom.gif)

Animation: the table read from the bottom row up, leaving out the optional cluster level. Each panel is an enlargement of the highlighted piece of the panel to its left. The example launch has 36 blocks of 256 threads, so each block holds 8 warps, and the launch has $36 \times 8 \times 32 = 9{,}216$ threads. The blue line under each name is the hardware that level maps to. Source: [cuda_execution_model.py](../../visuals/src/hardware-engineering/03-gpu-kernels/cuda_execution_model.py).

## Step 1: a kernel and its launch

A kernel is written from the point of view of a single thread. This is the standard first example, adding two vectors (not compiled here):

```cpp
__global__ void add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // which element is mine?
    if (i < n) out[i] = x[i] + y[i];                 // the last block may have spare threads
}

// On the CPU: choose the grid and block sizes, then launch
int block_dim = 256;
int grid_dim  = (n + block_dim - 1) / block_dim;     // round up
add<<<grid_dim, block_dim>>>(x, y, out, n);
```

Reading it:

1. `__global__` marks the function as a kernel.
2. `threadIdx` is the thread's position inside its block. `blockIdx` is the block's position inside the grid. `blockDim` is the block size.
3. Every thread runs the same code. The only thing that differs between threads is these built-in indices, so the first line of nearly every kernel turns them into "which piece of data is mine".
4. The `<<<grid, block>>>` part of the launch is the **execution configuration**: how many blocks, and how many threads in each.

Blocks and grids can be one, two or three dimensional, which is a convenience for matrices and volumes.

The rules that come with the hierarchy (from the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)):

- All threads of a block run on the same SM.
- Blocks may run in any order, in parallel or one after another.
- So a thread must not depend on the result of a thread in a different block of the same grid.

That last rule is what lets the same kernel run on a GPU with ten SMs or two hundred. The grid can have millions of blocks. The GPU works through them as SMs become free.

## Step 2: warps and SIMT

Inside a block, threads are cut into groups of 32 called **warps**. Threads 0 to 31 form the first warp, 32 to 63 the second, and so on. A thread's position inside its warp is its **lane**, numbered 0 to 31.

A warp is the real unit of execution:

- The hardware issues one instruction to a whole warp at a time.
- All 32 threads execute that instruction together, each on its own data.
- This is called **SIMT**: single instruction, multiple threads.

Two consequences follow.

**Block sizes should be multiples of 32.** A block of 100 threads still needs 4 warps, and the last warp carries 28 lanes that never do anything.

**Branches can waste lanes.** If an `if` is true for some threads of a warp and false for others, the warp cannot do both at once.

- The threads that do not take the branch are masked off while the others run it.
- Then the roles swap for the `else` part.
- This is **warp divergence**. Each instruction in the divergent region is paid for by the whole warp but used by only some lanes.

![Diagram: a grid with the 32 lanes of a warp across and ten instructions down. All lanes work before and after a branch. On the three instructions of the if side 16 lanes work and 16 are masked off, and on the three of the else side the two groups swap.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/warp-divergence.svg)

Diagram: one warp going through an `if` and its `else`. Every row is an instruction issued to all 32 lanes, but inside the branch only half of them have work to do (yellow). Both sides take their full time, one after the other. The split and the three instructions per side match the simulation below. Which lanes go which way is made up. Source: [cuda_execution_model_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/cuda_execution_model_diagrams.py).

The `if (i < n)` in the kernel above is harmless: it is false only for a few spare threads at the very end, and those then have nothing else to do.

SIMT differs from the SIMD vector instructions on CPUs in one respect. SIMD code follows a single path of control. SIMT lets each thread take its own path, and the hardware handles the masking. The programmer writes ordinary scalar code.

Warps do not appear anywhere in the kernel source. They are still the unit that matters for memory access patterns, for [bank conflicts](swizzling.md), and for [tensor core instructions](tensor-core-instructions.md), which are executed by a whole warp jointly.

## Step 3: hiding latency by switching warps

An SM holds many warps at once and has **warp schedulers** that pick which warp gets the next instruction.

- Each warp's state (program counter, registers) stays on the chip for the warp's whole life.
- So switching from one warp to another costs nothing. A CPU thread switch, by contrast, has to save and restore state.
- When a warp is waiting, typically for data from global memory, the scheduler issues instructions from another warp that is ready.

This is **latency hiding**: the wait still happens, but the hardware is doing useful work for someone else in the meantime.

A worked example from the [Modal GPU Glossary](https://modal.com/gpu-glossary/perf/latency-hiding):

- A short instruction sequence contains one memory load of 400 cycles and 16 cycles of arithmetic: 416 cycles from start to finish.
- To complete one such sequence per cycle on average, 416 threads must be in flight at once.
- That is 416 / 32 = 13 warps.

![Diagram: two timelines of 416 cycles. With one warp, the SM is busy for the first 16 cycles and then has nothing to do. With thirteen warps, each works for 16 cycles in turn while the others wait, so the SM is busy for 208 cycles and idle for the other 208.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/latency-hiding.svg)

Diagram: each warp computes for 16 cycles (blue) and waits for 400 (grey), and the pattern repeats. With thirteen warps the SM has work (yellow) for 208 of the 416 cycles instead of 16 (my arithmetic). So "one sequence per cycle" does not mean fully busy: it counts finished threads, 13 × 32 every 416 cycles. The picture assumes that the SM serves one warp at a time and that the arithmetic comes first. Source: [cuda_execution_model_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/cuda_execution_model_diagrams.py).

So a kernel whose warps spend most of their time waiting on memory needs many warps resident on each SM. How many can be resident is the subject of step 5.

## Step 4: coalesced memory access

When the 32 threads of a warp each read from global memory, the hardware does not make 32 separate trips. It combines, or **coalesces**, the requests into as few fixed-size transactions as it can. The CUDA guide describes these as 32-byte transactions.

| Access pattern, 4-byte values | Transactions | Bytes moved | Bytes used |
|---|---|---|---|
| Consecutive threads read consecutive values | 4 | 128 | 128 (100%) |
| Consecutive threads read values 32 bytes or more apart | 32 | 1,024 | 128 (12.5%) |

The rule of thumb: thread $i$ and thread $i+1$ of a warp should touch neighbouring addresses.

- For a matrix stored row by row, the thread index should run along a row, not down a column.
- In Simon Boehm's matrix-multiplication worklog, changing only which thread handles which element, so that reads coalesce, raised throughput from 309 to 1,987 GFLOP/s on an A6000. That is about 6.4 times (my arithmetic).

Coalescing concerns global memory. The matching concern for shared memory is the bank conflict, covered in [Swizzling](swizzling.md).

## Step 5: occupancy

An SM has fixed resources, and every resident block takes a share. The limits for an H100 (compute capability 9.0), from the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html):

| Per-SM limit | H100 value |
|---|---|
| Resident blocks | 32 |
| Resident warps | 64 |
| Resident threads | 2,048 |
| 32-bit registers | 65,536 (at most 255 per thread) |
| Shared memory | 228 KB (227 KB for any one block) |

A register is 4 bytes, so 65,536 registers is the "256 kB of registers per SM" quoted in the GPU architecture note. That note also quotes 256 kB of shared memory. The CUDA guide is more precise: 256 KB is the size of the combined L1 cache and shared-memory pool, of which at most 228 KB can be configured as shared memory.

**Occupancy** is the number of warps resident on an SM divided by the maximum, 64 here. Whichever resource runs out first sets it.

- A kernel using many registers per thread fits fewer threads.
- A kernel using a lot of shared memory per block fits fewer blocks.

![Diagram: three groups of bars, one per kernel, showing how full the shared memory, registers and warp slots of an SM are. With 19 blocks the shared memory is full and occupancy is 30%. With 4 blocks the registers are full and occupancy is 50%. With 16 blocks the registers and warp slots are both full and occupancy is 100%.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/occupancy-limits.svg)

Diagram: the three kernels from the simulation at the end of this note, on one H100 SM. Each segment is one resident block, except where 19 of them would be too thin to draw. Blocks are added until something is full (yellow). In the third kernel, registers and warp slots run out together. Occupancy is the length of the warp-slot bar. The shares are my arithmetic, and the limit of 32 blocks, never reached here, is left out. Source: [cuda_execution_model_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/cuda_execution_model_diagrams.py).

High occupancy is not a goal in itself.

- It helps when warps spend their time waiting, because the scheduler has more warps to switch to (step 3).
- It hurts when it is bought by starving each thread of registers or each block of shared memory.
- Fast matrix-multiplication kernels deliberately use big tiles, many registers and a lot of shared memory. The Modal glossary notes that such kernels on Hopper and Blackwell often run at single-digit occupancy percentages, because a few warps are enough to keep the tensor cores saturated.
- Those kernels hide memory latency a different way, described in [Asynchronous data movement](asynchronous-data-movement.md).

## A runnable simulation

Plain Python, no GPU. It reproduces the index arithmetic, the warp split, the cost of divergence, the coalescing table and an occupancy calculation.

```python
import math
import numpy as np

# 1. Launch configuration: enough blocks of 256 threads to cover 10,000 elements
n, block_dim = 10_000, 256
grid_dim = math.ceil(n / block_dim)
print(f"blocks: {grid_dim}, threads launched: {grid_dim * block_dim}, elements: {n}")

# 2. Every thread works out which element is its own
hits = np.zeros(n, dtype=int)
for block_idx in range(grid_dim):                # on a GPU these all run in parallel
    for thread_idx in range(block_dim):
        idx = block_idx * block_dim + thread_idx
        if idx < n:                              # the last block has spare threads
            hits[idx] += 1
print("every element handled exactly once:", bool((hits == 1).all()))

# 3. A block is cut into warps of 32 consecutive threads
for threads in (256, 100):
    warps = math.ceil(threads / 32)
    print(f"{threads} threads -> {warps} warps, {warps * 32 - threads} idle lanes")
print("thread 70 is in warp", 70 // 32, "lane", 70 % 32)

# 4. Divergence: lanes that take the other branch sit idle while this branch runs
lanes_then, len_then, len_else = 16, 3, 3        # half the warp takes each branch, 3 instructions each
issued = (len_then + len_else) * 32              # the warp steps through both branches
useful = lanes_then * len_then + (32 - lanes_then) * len_else
print(f"divergent branch: {useful} of {issued} lane-slots do work ({useful / issued:.0%})")

# 5. Coalescing: how many 32-byte transactions does one warp need for 32 four-byte reads?
def transactions(stride_words):
    addresses = np.arange(32) * stride_words * 4          # byte address read by each lane
    return len(np.unique(addresses // 32))

for stride in (1, 8):
    t = transactions(stride)
    print(f"stride {stride}: {t} transactions, {32 * 4} of {t * 32} bytes used ({32 * 4 / (t * 32):.1%})")

# 6. Occupancy on an H100: which resource runs out first?
def occupancy(threads, regs_per_thread, smem_kb, max_warps=64, max_blocks=32, regs=65_536, smem=228):
    warps_per_block = math.ceil(threads / 32)
    limits = {
        "warp limit": max_warps // warps_per_block,
        "block limit": max_blocks,
        "registers": regs // (warps_per_block * 32 * regs_per_thread),
        "shared memory": smem // smem_kb if smem_kb else max_blocks,
    }
    name = min(limits, key=limits.get)
    blocks = limits[name]
    return blocks, blocks * warps_per_block / max_warps, name

for cfg in ((32, 8, 12), (256, 64, 0), (128, 32, 0)):
    blocks, occ, name = occupancy(*cfg)
    print(f"threads {cfg[0]:>3}, registers {cfg[1]:>2}, shared {cfg[2]:>2} KB -> "
          f"{blocks:>2} blocks per SM, occupancy {occ:.0%}, limited by {name}")
```

Output:

```text
blocks: 40, threads launched: 10240, elements: 10000
every element handled exactly once: True
256 threads -> 8 warps, 0 idle lanes
100 threads -> 4 warps, 28 idle lanes
thread 70 is in warp 2 lane 6
divergent branch: 96 of 192 lane-slots do work (50%)
stride 1: 4 transactions, 128 of 128 bytes used (100.0%)
stride 8: 32 transactions, 128 of 1024 bytes used (12.5%)
threads  32, registers  8, shared 12 KB -> 19 blocks per SM, occupancy 30%, limited by shared memory
threads 256, registers 64, shared  0 KB ->  4 blocks per SM, occupancy 50%, limited by registers
threads 128, registers 32, shared  0 KB -> 16 blocks per SM, occupancy 100%, limited by warp limit
```

Walking through it:

1. **Block 1.** 10,000 elements with 256 threads per block need 40 blocks. That launches 10,240 threads, 240 more than there are elements.
2. **Block 2.** The two loops stand in for what the GPU does in parallel. Each thread computes `block_idx * block_dim + thread_idx`, and the `if` discards the 240 spare threads. Every element is handled exactly once.
3. **Block 3.** 256 threads make 8 full warps. 100 threads make 4 warps with 28 idle lanes. Thread 70 sits in warp 2, lane 6.
4. **Block 4.** A warp where half the lanes take each side of a branch, three instructions per side. The warp steps through six instructions, but each lane does useful work on only three of them, so half the lane-slots are wasted. This is a simple model. The Modal glossary shows compilers often avoid a true branch for cases this small, and newer GPUs do not always pay the full cost.
5. **Block 5.** Counts the distinct 32-byte transactions touched by one warp. A stride of one value gives 4 transactions and full use. A stride of eight values (32 bytes) gives 32 transactions and 12.5% use. These match the CUDA guide's two examples.
6. **Block 6.** Three kernels on an H100. The first is the Modal glossary's example: tiny blocks with 12 KB of shared memory each, so only 19 fit (228 / 12) and occupancy is 30% (19 of 64 warps). The second uses 64 registers per thread: 256 threads need 16,384 registers, so 4 blocks fit, which is 32 warps, 50%. The third fits 16 blocks of 4 warps and reaches the warp limit, 100%.

## A second model: tile programming

Recent CUDA versions add a second way to write kernels.

- In the model above, the programmer writes per-thread code and decides which thread touches which data.
- In **tile programming** the programmer writes code for a whole block, as operations on small arrays called tiles. The compiler decides how the block's threads carry them out.
- The grid of blocks is still there. Warps, lanes and divergence disappear from view.

This is the same idea as Triton, and it is covered in [Kernel languages](kernel-languages.md).

## Common confusions

- **Thread versus CUDA core.** A thread is a software thing: one running copy of the kernel. A CUDA core is a hardware arithmetic unit. Far more threads can be resident on an SM (2,048) than it has cores, because most threads are waiting at any moment.
- **Thread block versus tile.** A block is a group of threads. A tile is a rectangular piece of data. Kernels usually give each block one tile of the output, which is why the words get mixed up.
- **"Shared" memory is shared only within a block.** Two blocks cannot see each other's shared memory, even on the same SM. Clusters are the exception.
- **Block order is not defined.** Block 0 does not necessarily run first, and nothing may rely on it.
- **Warps are not optional.** The source code never mentions them, but the hardware always executes in warps of 32.
- **Grid dimensions are not data dimensions.** A 2-D grid is only a naming convenience for blocks. The kernel decides what each block index means.
- **Occupancy versus utilisation.** Occupancy counts resident warps. It says nothing about whether the arithmetic units or the memory system are busy, which is what actually determines speed.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): the hardware this model maps onto.
- [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md): giving each block, warp and thread its own piece of the problem.
- [Tensor core instructions](tensor-core-instructions.md): instructions executed by a whole warp jointly.
- [Swizzling](swizzling.md): bank conflicts, the shared-memory counterpart of coalescing.
- [Asynchronous data movement](asynchronous-data-movement.md): hiding memory latency without high occupancy.
- [Kernel languages](kernel-languages.md): Triton, CuTe and other ways of not writing all this by hand.
- [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md): what one warp's memory request costs.
- [Profiling and utilisation](profiling-and-utilisation.md): measuring occupancy and stalls.

## Sources

- [CUDA Programming Guide: Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) (NVIDIA): blocks, grids, clusters, warps, SIMT, tile programming
- [CUDA Programming Guide: Writing CUDA SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) (NVIDIA): coalesced access, shared memory, synchronisation
- [CUDA Programming Guide: Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) (NVIDIA): how blocks are split into warps and scheduled
- [CUDA Programming Guide: Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (NVIDIA): per-SM limits
- [GPU Glossary: Occupancy](https://modal.com/gpu-glossary/perf/occupancy), [Latency hiding](https://modal.com/gpu-glossary/perf/latency-hiding), [Warp divergence](https://modal.com/gpu-glossary/perf/warp-divergence), [Memory coalescing](https://modal.com/gpu-glossary/perf/memory-coalescing), [Warp scheduler](https://modal.com/gpu-glossary/device-hardware/warp-scheduler), [Cooperative thread array](https://modal.com/gpu-glossary/device-software/cooperative-thread-array) (Modal)
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM) (Simon Boehm, 2022)
