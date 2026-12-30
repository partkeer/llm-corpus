# Asynchronous data movement

## In one sentence

A fast kernel starts copying the next tile of data into shared memory while the tensor cores are still multiplying the current one, using copy instructions that do not block the thread, spare buffers to copy into, and barriers that say when a buffer is ready.

## Why it matters

- Tensor cores consume data far faster than memory can deliver it. Colfax Research calls the resulting design problem "feeding the beast".
- A kernel that loads, then multiplies, then loads again leaves the tensor cores idle during every load.
- The usual GPU remedy, switching to another warp, is weak here, because matrix kernels run at low [occupancy](cuda-execution-model.md).
- The techniques in this note are what distinguish kernels of the last three GPU generations, and they are the core of FlashAttention-2 and FlashAttention-3.

Background needed: [CUDA execution model](cuda-execution-model.md), [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md) and [Tensor core instructions](tensor-core-instructions.md).

## The problem

The main loop of a tiled kernel has two actions per step:

1. **Load.** Copy a tile of each input from global memory to shared memory.
2. **Multiply.** Run tensor core instructions on what is now in shared memory.

Written plainly, they alternate. The load is slow, because global memory has high latency. During it, nothing else in the block can make progress, since the multiply needs the data being loaded.

Recall why switching warps does not rescue this (from the tiling note): accumulators fill the registers, tiles fill shared memory, so only a few warps fit on each SM. There is nobody else to switch to.

## Key observation

The load for step $i+1$ does not depend on the multiply for step $i$. They can overlap in time. Three things are needed:

| Need | Mechanism |
|---|---|
| Somewhere to put tile $i+1$ while tile $i$ is still in use | Extra shared-memory buffers, called **stages** |
| A copy that does not hold up the thread that starts it | **Asynchronous copy** instructions: `cp.async`, then TMA |
| A way to know when a buffer has been filled, or emptied | **Asynchronous barriers**, packaged as a **pipeline** |

Arranging a loop this way by hand is called **software pipelining**. With two buffers it is **double buffering**.

## Step 1: more than one buffer

With one buffer, the next load cannot start until the current multiply has finished reading it.

With two buffers, used alternately:

- While the multiply reads buffer 0, the next tile is loaded into buffer 1.
- Then they swap.

More buffers allow more loads to be in flight at once. Each one costs shared memory, which is the same resource that limits the tile size.

The CUDA guide describes the general structure as a queue with four operations:

| Operation | Who | Meaning |
|---|---|---|
| `producer_acquire` | Loader | Get a free stage; wait if none is free |
| `producer_commit` | Loader | The copies into this stage have been issued |
| `consumer_wait` | Multiplier | Wait until the oldest stage has finished filling |
| `consumer_release` | Multiplier | Finished with the oldest stage; it may be reused |

CUTLASS has an equivalent `Pipeline` class.

## Step 2: copies that do not block

| Generation | How a tile gets from global to shared memory | Who is tied up |
|---|---|---|
| Before Ampere | Ordinary load into a register, then a store to shared memory | The thread, until the data arrives |
| Ampere (compute capability 8.0) | `cp.async`: one instruction copies 4, 8 or 16 bytes straight to shared memory | Nobody. Every thread still issues its own copies |
| Hopper (9.0) and later | **TMA**, the Tensor Memory Accelerator: one instruction copies a whole multi-dimensional tile | Nobody. A single thread issues the copy for the whole block |

About `cp.async`:

- It is a non-blocking instruction. The thread starts the copy and carries on.
- It only goes from global to shared memory.
- The CUDA guide calls the mechanism LDGSTS (load global, store shared) and exposes it as `cuda::memcpy_async`.
- Completion is signalled through a barrier or a pipeline. By default each thread waits only for its own copies.

About TMA:

- It is a hardware unit. The kernel hands it a description of the copy, and the unit does the address arithmetic and the transfer.
- The description is a **tensor map**: the shape and layout of the array in global memory and of the tile wanted. It is built on the CPU and passed to the kernel.
- Arrays of up to five dimensions are supported.
- It works in both directions: global to shared for loading, shared to global for writing results.
- It can write the tile into shared memory already [swizzled](swizzling.md), so the tensor cores can read it without bank conflicts.
- When the copy completes, the hardware itself signals a barrier.

The CUDA guide adds a caution: whether a given copy really proceeds in the background is up to the hardware. The instructions permit overlap; they do not promise it.

![Animation: two timelines for three tiles, with one shared-memory buffer and with two](../../visuals/gifs/hardware-engineering/03-gpu-kernels/async-load-pipeline.gif)

Animation: the toy model from later in this note, for three tiles that each take one unit of time to load and one to multiply. With one buffer the kernel alternates, the tensor cores sit idle during every load, and the work ends at time 6. With two buffers the next tile loads while the current one is multiplied, so the multiplies run back to back and the work ends at time 4. Pale blue marks a tile waiting in its buffer. Source: [asynchronous_data_movement.py](../../visuals/src/hardware-engineering/03-gpu-kernels/asynchronous_data_movement.py).

## Step 3: barriers that separate "arrive" from "wait"

The classic barrier, `__syncthreads()`, does two things at once: a thread announces it has reached the barrier and then stops until every other thread of the block has too.

An **asynchronous barrier** splits these.

- **Arrive**: announce that a piece of work is done. The announcer carries on immediately.
- **Wait**: block until the expected number of arrivals has been reached.

Details:

- The barrier is a small object in shared memory, visible to every thread of the block. PTX calls it an `mbarrier`.
- It is set up with an expected arrival count. When the count is reached, it flips to its next phase and is ready for reuse.
- An asynchronous copy can be told to arrive on a barrier when it finishes. With TMA the barrier is given the number of bytes to expect.

So "wait for buffer 1 to be full" becomes "wait on buffer 1's barrier", and the copy itself does the arriving. No thread has to sit watching the copy.

A pipeline is built from these: each stage has a "full" barrier and an "empty" barrier.

## Step 4: who loads and who multiplies

Two designs are in use.

**Multistage (Ampere style).** Every warp does both jobs.

- Each warp issues `cp.async` for a future stage, then multiplies the current stage.
- This is the design of the fastest Ampere matrix kernels and of FlashAttention-2.

**Warp specialisation (Hopper style).** The warps of a block are split into two roles.

- **Producer** warps only load. They wait for a stage to be empty, issue TMA copies into it, and move on.
- **Consumer** warps only multiply. They wait for a stage to be full, run `wgmma` on it, and mark it empty.
- The two sides communicate only through the barriers.

![Diagram: two timelines of the same four steps. In the multistage design, warp 0 and warp 1 both start the next load and then multiply the current tile, while the copy runs in the background. In the warp-specialised design, producer warps only start loads and consumer warps only multiply. An arrow marked buffer full leads from the copy of tile 1 to its multiply, and an arrow marked buffer empty leads from that multiply to load 3](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/loaders-and-multipliers.svg)

Diagram: both designs in the middle of a run with two buffers. Look at who starts the loads (yellow): in the first design every warp stops multiplying to do it, and in the second only the producers do. The two signals are drawn for tile 1 alone, but every tile sends them. The steps are equally long in both designs for easy comparison, so the picture says nothing about speed. Source: [asynchronous_data_movement_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/asynchronous_data_movement_diagrams.py).

Why specialisation suits Hopper, according to the Colfax tutorial:

1. TMA needs very few registers, and only one thread, to load a whole tile.
2. `wgmma` reads its operands from shared memory, so consumers do no loading of their own.
3. Hopper lets a kernel move its register allowance between warpgroups (`setmaxnreg`). Producers give up registers they do not need. Consumers get more for accumulators.

The idea is older than Hopper. Dedicated loader warps were proposed around 2011, and `cp.async` then made them unnecessary on Ampere. Hopper's features brought them back.

CUTLASS's Hopper kernels add further refinements, such as blocks that stay alive and process several tiles in turn, and two consumer warpgroups sharing one tile.

## A runnable timeline

Plain Python. A toy model: every load takes a fixed time however many are in flight, and one multiply runs at a time.

```python
# Toy timeline of a kernel main loop: fetch a tile into shared memory, then multiply it.

def run(tiles, load_time, compute_time, stages):
    load_done, compute_done = [], []
    for i in range(tiles):
        # 1. A load needs a free buffer: the one last used by tile i - stages
        buffer_free = compute_done[i - stages] if i >= stages else 0
        issued = max(buffer_free, load_done[i - 1] - load_time if i else 0)   # loads are issued in order
        load_done.append(issued + load_time)
        # 2. A multiply needs its data to have arrived and the previous multiply to be finished
        start = max(load_done[i], compute_done[i - 1] if i else 0)
        compute_done.append(start + compute_time)
    return compute_done[-1]

# 3. Three tiles, load and multiply both take one unit: one buffer against two
for stages in (1, 2):
    print(f"3 tiles, load 1, multiply 1, {stages} buffer(s): finished at t = {run(3, 1, 1, stages)}")

# 4. A slow load (4 units) against a fast multiply (1 unit), 64 tiles
tiles, load_time, compute_time = 64, 4, 1
serial = tiles * (load_time + compute_time)
print(f"\n64 tiles, load {load_time}, multiply {compute_time}")
for stages in (1, 2, 3, 4, 5, 6, 8):
    total = run(tiles, load_time, compute_time, stages)
    busy = tiles * compute_time / total
    print(f"  {stages} buffer(s): total {total:>3}, speed-up {serial / total:.2f}x, "
          f"multiplier busy {busy:.0%}, shared memory {stages}x")
```

Output:

```text
3 tiles, load 1, multiply 1, 1 buffer(s): finished at t = 6
3 tiles, load 1, multiply 1, 2 buffer(s): finished at t = 4

64 tiles, load 4, multiply 1
  1 buffer(s): total 320, speed-up 1.00x, multiplier busy 20%, shared memory 1x
  2 buffer(s): total 161, speed-up 1.99x, multiplier busy 40%, shared memory 2x
  3 buffer(s): total 110, speed-up 2.91x, multiplier busy 58%, shared memory 3x
  4 buffer(s): total  83, speed-up 3.86x, multiplier busy 77%, shared memory 4x
  5 buffer(s): total  68, speed-up 4.71x, multiplier busy 94%, shared memory 5x
  6 buffer(s): total  68, speed-up 4.71x, multiplier busy 94%, shared memory 6x
  8 buffer(s): total  68, speed-up 4.71x, multiplier busy 94%, shared memory 8x
```

Walking through it:

1. **Block 1.** A load into buffer `i % stages` cannot be issued until the multiply that last used that buffer has finished. That is the `producer_acquire` rule.
2. **Block 2.** A multiply cannot start until its tile has arrived and the previous multiply has finished. That is the `consumer_wait` rule.
3. **Block 3.** Three tiles, load and multiply each one unit. One buffer: 6 units, strictly alternating. Two buffers: 4 units, because two of the loads overlap with multiplies. This reproduces the Colfax illustration, which saves 2 units.
4. **Block 4.** Loads four times slower than multiplies. With one buffer the multiplier is busy 20% of the time. Each extra buffer lets one more load be in flight, and the speed-up grows almost in step. At five buffers the multiplier no longer waits, and further buffers buy nothing. In this model the useful number is one more than the ratio of load time to multiply time.

What the model leaves out: real loads share a fixed memory bandwidth, so they slow down when many are in flight. Once the kernel is limited by bandwidth and not by latency, more stages cannot help.

## What it achieves in practice

Colfax Research measured their own pipelined kernels for 16-bit matrix multiplication on an H100 (PCIe model, theoretical peak 750 TFLOP/s):

| Kernel | TFLOP/s | Share of peak |
|---|---|---|
| Multistage pipeline, 32-bit accumulation | 477 | About 64% (my arithmetic) |
| Warp-specialised pipeline, 32-bit accumulation | 485 | About 65% |
| Fastest CUTLASS 16-bit kernel they measured, for comparison | 630 | About 84% |

Points to notice:

- Pipelining alone reaches about two thirds of peak.
- In this test the two designs are close. Specialisation is a structure that enables further steps more than a speed-up in itself.
- Register allowance matters. With 32-bit accumulators and register reallocation switched off, their warp-specialised kernel ran out of registers, spilled to memory, and fell to about 21 TFLOP/s.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| More stages | More overlap of loading and multiplying | Shared memory, which competes with tile size |
| `cp.async` over plain copies | Threads keep working during loads | Every thread still computes addresses and issues copies |
| TMA over `cp.async` | One thread loads a whole tile; fewer registers and instructions; swizzle applied by hardware | Hopper or later; tensor maps to set up; fixed layouts |
| Warp specialisation | Simple, separate loops for loading and multiplying; registers go where they are needed | More barriers to manage; loader warps are threads that never multiply |

## Common confusions

- **This is not asynchronous kernel launching.** CUDA also lets the CPU launch kernels without waiting for them. That is a separate feature at a different level. This note is about overlap inside one running kernel.
- **"Pipeline" has other meanings.** It is unrelated to [pipeline parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md) across GPUs, and to the data pipeline that feeds training.
- **TMA is not a kind of memory.** It is a unit that moves data. The similarly named tensor memory on Blackwell is a storage area.
- **A stage is a buffer, not a step.** "Three-stage pipeline" means three shared-memory buffers in rotation.
- **`cp.async` does not make memory faster.** The copy takes as long as before. The gain is that the multiply for the previous tile happens during it.
- **Arrive is not wait.** With an asynchronous barrier, the thread or copy that arrives does not stop. Only a thread that explicitly waits does.

## Related concepts

- [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md): the main loop being pipelined.
- [Tensor core instructions](tensor-core-instructions.md): `wgmma` is the consumer side.
- [Swizzling](swizzling.md): the layouts TMA writes.
- [CUDA execution model](cuda-execution-model.md): occupancy and latency hiding, the mechanism this replaces.
- [FlashAttention](../02-inference-optimisation/flash-attention.md): version 2 is multistage, version 3 is warp-specialised.
- [Kernel languages](kernel-languages.md): CuTe and Triton hide most of this machinery.
- [Attention kernels in practice](attention-kernels-in-practice.md): the kernels that use these features.

## Sources

- [CUTLASS Tutorial: Efficient GEMM kernel designs with Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) (Colfax Research): pipelining, barriers, warp specialisation, measurements
- [Tutorial: Mastering the NVIDIA Tensor Memory Accelerator (TMA)](https://research.colfax-intl.com/tutorial-hopper-tma/) (Colfax Research)
- [CUDA Programming Guide: Asynchronous Data Copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) (NVIDIA): LDGSTS and TMA
- [CUDA Programming Guide: Pipelines](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/pipelines.html) and [Asynchronous Barriers](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-barriers.html) (NVIDIA)
- [CUDA Programming Guide: Advanced Kernel Programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) (NVIDIA): overview of the asynchronous features
- [Efficient GEMM in CUDA, CUTLASS documentation](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) (NVIDIA): pipelining and Hopper warp specialisation
- [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (NVIDIA): `cp.async`, `mbarrier`
- [Async Data Movement: TMA, Modern GPU Programming for MLSys](https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_tma/index.html)
- [FlashAttention-3](https://arxiv.org/pdf/2407.08608) (Shah et al., 2024) and [FlashAttention-2](https://arxiv.org/pdf/2307.08691) (Dao, 2023)
