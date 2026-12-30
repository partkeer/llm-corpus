# Tensor core instructions

## In one sentence

A tensor core instruction multiplies two small matrices and adds the result to a third in a single step, executed jointly by a whole warp (or four warps), with each thread holding only a fixed slice of each matrix in its registers.

## Why it matters

- Tensor cores provide nearly all of a modern GPU's arithmetic throughput. On an H100 the estimate is about 990 against 66 trillion operations per second for the ordinary CUDA cores (see [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)).
- They do exactly one thing: small matrix multiply-accumulate. Everything in an LLM that is to run fast must be arranged into that shape.
- The instructions are unusual. They are executed by a group of threads together, and they dictate where each matrix element must sit.
- That requirement is the origin of much of the complexity in kernel code: fragments, `ldmatrix`, shared-memory layouts and [swizzling](swizzling.md).

Background needed: warps and lanes from [CUDA execution model](cuda-execution-model.md), and the tile hierarchy from [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md).

## The operation

Every tensor core instruction computes

$$D = A \times B + C$$

- $A$ is $m \times k$, $B$ is $k \times n$, and $C$ and $D$ are $m \times n$.
- $C$ is the running total so far, the **accumulator**. Usually $D$ overwrites it.
- **MMA** stands for matrix multiply-accumulate.

The shapes are small and fixed. A kernel covers its [warp tile](tiling-for-matrix-multiplication.md) by issuing the instruction repeatedly.

These instructions belong to **PTX**, NVIDIA's assembly-level language for GPUs. CUDA C++ compiles to PTX. Tensor core instructions are reached by writing PTX directly inside C++, or through a library such as CUTLASS that does so.

## Three generations

| Instruction | First GPU generation | Executed by | Largest 16-bit shape ($m \times n \times k$) | Inputs read from | Waits for the result? |
|---|---|---|---|---|---|
| `mma.sync` | Volta (2017); current shapes from Ampere | One warp, 32 threads | $16 \times 8 \times 16$ | Registers | Yes |
| `wgmma.mma_async` | Hopper | One warpgroup, 128 threads | $64 \times 256 \times 16$ | Shared memory ($A$ may be in registers) | No |
| `tcgen05.mma` | Blackwell | One thread issues it | Set by a descriptor, not by the name | Shared memory or tensor memory | No |

![Diagram: three panels, one per generation. For mma.sync, the inputs A and B go from shared memory to registers and then to the tensor core, started by 32 threads. For wgmma they go straight from shared memory, started by 128 threads, and only the running total is in registers. For tcgen05 they also go straight from shared memory, one thread starts it, and the running total is in tensor memory.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/operand-paths.svg)

Diagram: the path of the inputs A and B (yellow) inside one SM. From Hopper on, they no longer need to pass through the registers. "Total" is the accumulator, C and D in the formula above. Each small square is a thread, and each row of them a warp. Only the usual path is drawn: A may also come from registers in `wgmma`, and from tensor memory in `tcgen05`. Source: [tensor_core_instructions_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/tensor_core_instructions_diagrams.py).

Notes:

- There is also an older, higher-level `wmma` interface with $16 \times 16 \times 16$ tiles, introduced with CUDA 9. Fast kernels use `mma.sync` directly.
- A **warpgroup** is four consecutive warps whose first warp has an index divisible by four.
- Blackwell adds a dedicated **tensor memory** inside each SM that holds the accumulator. This note covers the first two generations in detail.

## Reading an instruction name

```text
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32  d, a, b, c;
```

Piece by piece:

1. `mma`: matrix multiply-accumulate.
2. `sync`: each thread waits until all threads of the warp have reached this instruction.
3. `aligned`: all 32 threads of the warp must execute it together. Using it inside a branch that only some threads take is undefined behaviour.
4. `m16n8k16`: the shape. $A$ is $16 \times 16$, $B$ is $16 \times 8$, and $C$ and $D$ are $16 \times 8$.
5. `row.col`: $A$ is given row by row and $B$ column by column.
6. `f32.f16.f16.f32`: the types of $D$, $A$, $B$ and $C$. Here, 16-bit inputs with a 32-bit accumulator, the usual choice for LLM kernels. The accumulator is wider so that rounding errors do not build up over a long sum (see [Number formats](../01-compute-fundamentals/number-formats.md)).
7. `d, a, b, c`: lists of registers. Each thread passes its own registers.

![Diagram: the instruction name cut into seven boxes with a short label under each: multiply then add, threads meet first, whole warp, shape, A by row and B by column, types of D, A, B and C, and each thread's registers. Below, the shape is drawn as three grids: A is 16 by 16, B is 16 by 8, and C and D are 16 by 8.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/instruction-name.svg)

Diagram: the seven pieces of the list above, in the same order. The shape (yellow) gives only three numbers, and together they fix the size of all four matrices: A and B share k, and the result keeps m from A and n from B. Each square is one number. The product of A and B is added to C to give D, which is the same size. Source: [tensor_core_instructions_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/tensor_core_instructions_diagrams.py).

Work done: $16 \times 8 \times 16 = 2{,}048$ multiply-adds in one instruction, 64 per thread.

## Fragments: who holds what

A single thread cannot hold a whole matrix. The instruction therefore defines, for every thread of the warp, exactly which elements it must supply and which results it receives. A thread's share is called a **fragment**.

For `m16n8k16` with 16-bit inputs:

| Matrix | Elements | Per thread | Stored as |
|---|---|---|---|
| $A$ ($16 \times 16$) | 256 | 8 | Four 32-bit registers, two 16-bit values in each |
| $B$ ($16 \times 8$) | 128 | 4 | Two 32-bit registers |
| $C$, $D$ ($16 \times 8$, 32-bit) | 128 | 4 | Four 32-bit registers |

The PTX manual gives the rule as formulas. With `group = lane // 4` and `t = lane % 4`:

- **Accumulator element $i$** (0 to 3): row is `group` for $i < 2$ and `group + 8` otherwise; column is `2t + (i & 1)`.
- **$A$ element $i$** (0 to 7): the same pattern, repeated for columns 0 to 7 and then columns 8 to 15.
- **$B$ element $i$** (0 to 3): column is `group`; row is `2t + (i & 1)`, plus 8 for $i \geq 2$.

In words: a group of four neighbouring lanes covers one row of $C$ (and the row eight below it), two adjacent elements per lane.

The important consequence: a thread does not hold the inputs needed for its own outputs. Lane 5 receives 4 results that depend on 32 elements of $A$, and it supplies only 8 of them. The multiplication only makes sense for the warp as a whole. The tensor core reads all 32 threads' registers together.

![Animation: which elements of A, B and C each of the 32 threads of a warp holds for one tensor core instruction](../../visuals/gifs/hardware-engineering/03-gpu-kernels/tensor-core-fragments.gif)

Animation: one `mma.m16n8k16` instruction, with $A$ (16 by 16), $B$ (16 by 8) and $C$ (16 by 8) drawn as grids and the warp's 32 threads as a strip above them. Each thread in turn lights up the 8 values of $A$, 4 values of $B$ and 4 results of $C$ that it holds, following the formulas above. After all 32, every element is covered exactly once. Then thread 5 alone: its 4 results sit in rows 1 and 9 of $C$, which need all 32 values in rows 1 and 9 of $A$, and it holds only 8 of them. Source: [tensor_core_instructions.py](../../visuals/src/hardware-engineering/03-gpu-kernels/tensor_core_instructions.py).

## A runnable check

Plain NumPy, no GPU. It implements the layout formulas, checks that they cover each matrix exactly once, and simulates the instruction.

```python
import numpy as np

# 1. Fragment layouts for mma.m16n8k16 with 16-bit inputs (formulas from the PTX manual)
def a_position(lane, i):                       # A is 16 x 16, eight elements per thread
    group, t = lane >> 2, lane % 4
    row = group if (i < 2 or 4 <= i < 6) else group + 8
    col = t * 2 + (i & 1) + (0 if i < 4 else 8)
    return row, col

def b_position(lane, i):                       # B is 16 x 8, four elements per thread
    group, t = lane >> 2, lane % 4
    row = t * 2 + (i & 1) + (0 if i < 2 else 8)
    return row, group

def c_position(lane, i):                       # C and D are 16 x 8, four elements per thread
    group, t = lane >> 2, lane % 4
    row = group if i < 2 else group + 8
    return row, t * 2 + (i & 1)

# 2. Check that the 32 threads together hold every element exactly once
for name, shape, per_thread, position in (("A", (16, 16), 8, a_position),
                                          ("B", (16, 8), 4, b_position),
                                          ("C", (16, 8), 4, c_position)):
    count = np.zeros(shape, dtype=int)
    for lane in range(32):
        for i in range(per_thread):
            count[position(lane, i)] += 1
    print(f"{name}: {shape[0]}x{shape[1]} = {count.size} elements, "
          f"32 threads x {per_thread} = {32 * per_thread}, each held once: {bool((count == 1).all())}")

# 3. What one thread holds
lane = 5
print("lane 5 holds A elements:", [a_position(lane, i) for i in range(8)])
print("lane 5 holds B elements:", [b_position(lane, i) for i in range(4)])
print("lane 5 holds C elements:", [c_position(lane, i) for i in range(4)])

# 4. Simulate the instruction: scatter into fragments, multiply, gather the result
rng = np.random.default_rng(0)
A, B, C = rng.standard_normal((16, 16)), rng.standard_normal((16, 8)), rng.standard_normal((16, 8))
frag_a = [[A[a_position(l, i)] for i in range(8)] for l in range(32)]
frag_b = [[B[b_position(l, i)] for i in range(4)] for l in range(32)]
frag_c = [[C[c_position(l, i)] for i in range(4)] for l in range(32)]

A_seen, B_seen, C_seen = np.zeros((16, 16)), np.zeros((16, 8)), np.zeros((16, 8))
for l in range(32):                            # the tensor core sees all 32 fragments at once
    for i in range(8): A_seen[a_position(l, i)] = frag_a[l][i]
    for i in range(4): B_seen[b_position(l, i)] = frag_b[l][i]
    for i in range(4): C_seen[c_position(l, i)] = frag_c[l][i]
D = A_seen @ B_seen + C_seen
frag_d = [[D[c_position(l, i)] for i in range(4)] for l in range(32)]
print("D = A @ B + C recovered:", np.allclose(D, A @ B + C))

# 5. Could lane 5 have computed its own outputs from its own inputs?
needed = {(r, k) for (r, c) in [c_position(lane, i) for i in range(4)] for k in range(16)}
held = {a_position(lane, i) for i in range(8)}
print(f"lane 5 needs {len(needed)} A elements for its 4 outputs, holds {len(needed & held)} of them")

# 6. Work per instruction
for name, m, n, k, threads in (("mma m16n8k16", 16, 8, 16, 32), ("wgmma m64n256k16", 64, 256, 16, 128)):
    print(f"{name}: {m * n * k} multiply-adds, {m * n * k // threads} per thread")
```

Output:

```text
A: 16x16 = 256 elements, 32 threads x 8 = 256, each held once: True
B: 16x8 = 128 elements, 32 threads x 4 = 128, each held once: True
C: 16x8 = 128 elements, 32 threads x 4 = 128, each held once: True
lane 5 holds A elements: [(1, 2), (1, 3), (9, 2), (9, 3), (1, 10), (1, 11), (9, 10), (9, 11)]
lane 5 holds B elements: [(2, 1), (3, 1), (10, 1), (11, 1)]
lane 5 holds C elements: [(1, 2), (1, 3), (9, 2), (9, 3)]
D = A @ B + C recovered: True
lane 5 needs 32 A elements for its 4 outputs, holds 8 of them
mma m16n8k16: 2048 multiply-adds, 64 per thread
wgmma m64n256k16: 262144 multiply-adds, 2048 per thread
```

Walking through it:

1. **Block 1.** The three layout rules from the PTX manual, as functions from (lane, slot) to (row, column).
2. **Block 2.** Counts how often each element is held. Every element of $A$, $B$ and $C$ is held by exactly one thread, so the 32 fragments are a complete, non-overlapping split of each matrix.
3. **Block 3.** Lane 5 is thread 1 of group 1. It holds $A$ elements from rows 1 and 9, in columns 2, 3, 10 and 11; $B$ elements from column 1; and accumulator elements $(1,2)$, $(1,3)$, $(9,2)$, $(9,3)$.
4. **Block 4.** Scatters three random matrices into per-thread fragments, reassembles them as the tensor core would, multiplies, and hands each thread its slice of $D$. The result equals `A @ B + C`.
5. **Block 5.** Lane 5's four outputs need rows 1 and 9 of $A$ in full, 32 elements. It holds 8 of them.
6. **Block 6.** Multiply-adds per instruction: 2,048 for the warp-level shape, 262,144 for the largest warpgroup-level shape.

## Getting data into fragment order: `ldmatrix`

The fragment layout is fixed by the hardware. The data in shared memory is laid out as a plain tile. Something has to move each element to the right register of the right lane.

`ldmatrix` does this in one instruction.

- It loads one, two or four $8 \times 8$ matrices of 16-bit values from shared memory.
- Eight threads supply the address of one row each. The rows need not be next to each other in memory.
- Every thread receives one 32-bit register per matrix, holding two adjacent elements. A group of four consecutive threads together receives one whole row.
- An optional transpose is available, which suits $B$ because it is wanted column by column.
- Like `mma.sync`, it must be executed by the whole warp together.

Four $8 \times 8$ matrices make the $16 \times 16$ tile of $A$. So one `ldmatrix` fills every thread's $A$ fragment for one `m16n8k16` instruction.

The inner loop of an Ampere-style kernel is therefore: `ldmatrix` for $A$, `ldmatrix` for $B$, `mma.sync`, repeat.

`ldmatrix` is also where [bank conflicts](swizzling.md) arise. The 32 threads read a block of rows at once, and with a plain layout those rows land in the same shared-memory banks. The shared-memory swizzle exists to fix exactly this read pattern.

## The Hopper generation: `wgmma`

Hopper changed the instruction in four ways.

1. **Bigger.** It is executed by a warpgroup of 128 threads. For 16-bit inputs the shapes are $m = 64$, $k = 16$, and $n$ any multiple of 8 up to 256.
2. **Reads shared memory directly.** $B$ must be in shared memory. $A$ may be in shared memory or in registers. Only the accumulator is always in registers. So for the usual case there is no `ldmatrix` step and no input fragments.
3. **Descriptors.** An operand in shared memory is passed as a 64-bit **matrix descriptor**, a compact description of where the tile is and how it is laid out. The tile must use one of a few fixed layouts, with or without a swizzle.
4. **Asynchronous.** The instruction starts the multiplication and returns. The threads can go on to other work.

Because it is asynchronous, it comes with bookkeeping instructions:

| Step | PTX instruction | CuTe wrapper |
|---|---|---|
| Declare that the registers involved have been written | `wgmma.fence` | `warpgroup_arrive()` |
| Start one or more multiplications | `wgmma.mma_async` | `gemm(...)` |
| Bundle the outstanding multiplications into a group | `wgmma.commit_group` | `warpgroup_commit_batch()` |
| Wait until a group has finished before reading the results | `wgmma.wait_group` | `warpgroup_wait<N>()` |

Reading the accumulator before waiting is a bug that the compiler will not catch.

Why this matters for speed:

- The thread-level cost of moving inputs through registers disappears.
- A larger instruction does more arithmetic per instruction issued, so fewer warps are needed to keep the tensor cores busy.
- Asynchrony lets the same threads overlap multiplication with other work. This fits together with the data-loading side described in [Asynchronous data movement](asynchronous-data-movement.md).

FlashAttention-3's gains on H100 come from exploiting exactly these features: see [FlashAttention](../02-inference-optimisation/flash-attention.md).

## Supported number types

The instruction name carries the input type, and the list of types has grown over time, roughly in this order: 16-bit floats, 8-bit integers, bfloat16 and TF32, 8-bit floats, and most recently 6-bit and 4-bit floats with block scaling. The formats themselves are explained in [Number formats](../01-compute-fundamentals/number-formats.md). The CUDA guide's compute-capability table lists exactly which generation supports which.

The shape changes with the type. For 8-bit inputs $k$ doubles (for example `m16n8k32`), because twice as many values fit in the same registers.

## Common confusions

- **A tensor core is not a faster CUDA core.** It cannot add two numbers or compare them. It only performs matrix multiply-accumulate.
- **`m16n8k16` is three numbers, not one.** It reads as $m = 16$, $n = 8$, $k = 16$.
- **A fragment is not a tile.** A tile is a rectangle of a matrix. A fragment is one thread's scattered share of a tile, in the order the instruction demands.
- **One thread does not multiply a matrix.** Neither the inputs nor the outputs of a single thread are meaningful alone.
- **`sync` in `wgmma.mma_async.sync` does not mean it waits for the result.** It means the threads of the warpgroup issue the instruction together. The multiplication itself is asynchronous.
- **MMA versus FMA.** FMA (fused multiply-add) is the scalar instruction on CUDA cores, one multiply-add per thread. MMA is the matrix instruction on tensor cores.

## Related concepts

- [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md): the levels above the instruction.
- [Swizzling](swizzling.md): the shared-memory layouts that `ldmatrix` and `wgmma` read without bank conflicts.
- [Asynchronous data movement](asynchronous-data-movement.md): keeping shared memory filled for these instructions.
- [Kernel languages](kernel-languages.md): CuTe describes fragment layouts as data, so they need not be worked out by hand.
- [Number formats](../01-compute-fundamentals/number-formats.md): the input and accumulator types.
- [FlashAttention](../02-inference-optimisation/flash-attention.md): a kernel built on these instructions.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): what each generation's tensor cores can do.

## Sources

- [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (NVIDIA): `mma`, fragment layouts, `ldmatrix`, `wgmma`, `tcgen05`
- [CUTLASS Tutorial: Fast Matrix-Multiplication with WGMMA on NVIDIA Hopper GPUs](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/) (Colfax Research)
- [How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores](https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html) (Alex Armbruster, 2024): `ldmatrix` and `mma.sync` in a full kernel
- [GPU Glossary: Tensor core](https://modal.com/gpu-glossary/device-hardware/tensor-core), [Warpgroup](https://modal.com/gpu-glossary/device-software/warpgroup), [Tensor memory](https://modal.com/gpu-glossary/device-hardware/tensor-memory) (Modal)
- [Programming Tensor Cores in CUDA 9](https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/) (NVIDIA, 2017): the original `wmma` interface
- [CUDA Programming Guide: Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (NVIDIA): input types per generation
- [FlashAttention-3](https://arxiv.org/pdf/2407.08608) (Shah et al., 2024)
