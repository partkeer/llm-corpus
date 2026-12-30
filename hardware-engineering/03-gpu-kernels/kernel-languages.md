# Kernel languages

## In one sentence

Triton, CuTe and the other kernel languages let you write the fast-kernel recipe (tiles, tensor cores, pipelined loads) at a higher level than raw CUDA, and they differ mainly in how many of the decisions the compiler takes for you.

## Why it matters

- The previous four notes describe a lot of machinery: warps, tiles at three levels, fragment layouts, swizzled shared memory, barriers. Writing it all by hand in CUDA C++ is slow and easy to get wrong.
- Most new kernels in machine learning are therefore written in something else.
- PyTorch's compiler emits Triton. FlashAttention-3 is built from CUTLASS primitives, as are NVIDIA's own open-source matrix kernels.
- Knowing what each language decides for you tells you which one to reach for, and what you are giving up.

Background needed: [CUDA execution model](cuda-execution-model.md), [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md), [Tensor core instructions](tensor-core-instructions.md) and [Asynchronous data movement](asynchronous-data-movement.md).

## The spectrum

| Language | You write | The compiler or library decides | You still decide |
|---|---|---|---|
| CUDA C++ | What one thread does | Nothing structural | Everything: threads, shared memory, layouts, instructions |
| CuTe (inside CUTLASS), C++ | The same kernel, with layouts as objects | Index arithmetic for layouts; fragment and swizzle patterns come from tables | Tile sizes, warps, stages, which instructions to use |
| CuTe DSL, Python | The same ideas as CuTe, in Python | As CuTe | As CuTe |
| Triton, Python | What one block does, on small arrays | Thread mapping, shared memory, tensor core use, pipelining | The algorithm, block sizes, the grid |
| CUDA Tile, Python or C++ | What one block does, on tiles | Thread count and parallelism within the block | The algorithm and tile sizes |
| TVM | The computation, plus a separate schedule (or a search for one) | Code generation for many kinds of hardware | The schedule, or the search budget |

Reading down the table, effort falls and control falls with it.

![Diagram: a grid with five decisions as rows and six languages as columns. In CUDA C++, CuTe and CuTe DSL almost every cell says you, and the layouts of the two CuTe languages say shared. In Triton and CUDA Tile the compiler decides threads, shared memory, layouts and instructions, and you decide tile sizes. In TVM most cells say either](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/who-decides-what.svg)

Diagram: control does not fall evenly. Most of it changes hands in one step (yellow), where you stop describing a thread and start describing a block. "Shared" means that you choose the layout and the library works out the addresses. "Either" means that you write the decision into the schedule or let a search find it ([TVM paper](https://arxiv.org/pdf/1802.04799)). The storage of tiles in CUDA Tile comes from [NVIDIA's guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html). Source: [kernel_languages_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/kernel_languages_diagrams.py).

## Triton

Triton is a language and compiler from OpenAI, embedded in Python. The original paper is by Tillet, Kung and Cox (2019).

### The central idea

The Triton documentation puts the difference from CUDA in one line:

- CUDA: **scalar program, blocked threads**. You write code for one element. Threads are grouped into blocks.
- Triton: **blocked program, scalar threads**. You write code for one block of elements. How it is spread over threads is not your concern.

So a Triton kernel is written at the level of one thread block working on one tile. The variables are small arrays, called blocks, whose sizes are known at compile time.

### Vector addition

From the Triton tutorial. Not run here (it needs a GPU).

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
```

Walking through it:

1. **`@triton.jit`.** Marks the function as a kernel. It is compiled the first time it is launched.
2. **`pid`.** Which program instance this is. It plays the role of `blockIdx` in CUDA.
3. **`offsets`.** A block of 1,024 consecutive indices, the ones this instance is responsible for. There is no `threadIdx` anywhere.
4. **`mask`.** True where the index is inside the array. The last instance may hang over the end.
5. **`tl.load` and `tl.store`.** Read and write a whole block at once, skipping masked positions.
6. **`grid`.** How many instances to launch: the array length divided by the block size, rounded up.

Compare with the CUDA version in [CUDA execution model](cuda-execution-model.md): the bounds check has become a mask, and the per-thread index has disappeared.

### Matrix multiplication

The heart of the Triton tutorial kernel. Not run here.

```python
accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
    b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
    accumulator = tl.dot(a, b, accumulator)
    a_ptrs += BLOCK_SIZE_K * stride_ak
    b_ptrs += BLOCK_SIZE_K * stride_bk
c = accumulator.to(tl.float16)
tl.store(c_ptrs, c, mask=c_mask)
```

This is the loop nest from the tiling note, at the level of one thread block:

| Line | What it is in the earlier notes |
|---|---|
| `accumulator = tl.zeros(...)` | The accumulator tile held in registers |
| `for k in ...` | The main loop over the shared dimension |
| `tl.load(...)` | Global memory to shared memory, one tile of each input |
| `tl.dot(a, b, accumulator)` | Tensor core instructions on the tile |
| `accumulator.to(tl.float16)` and `tl.store` | The epilogue |

What is absent is the point:

- No shared-memory declarations, no swizzle, no fragment layouts.
- No `cp.async`, no barriers. Pipelining is requested with one number, `num_stages`.
- No warps. The number is another setting, `num_warps`.

Block sizes, `num_warps` and `num_stages` are usually left to `triton.autotune`, which times a list of configurations and keeps the fastest.

### What Triton does not do

OpenAI's comparison:

| | CUDA | Triton |
|---|---|---|
| Memory coalescing | Manual | Automatic |
| Shared memory management | Manual | Automatic |
| Scheduling within an SM | Manual | Automatic |
| Scheduling across SMs | Manual | Manual |

The last row means that the tiling of the problem, and the order in which tiles are visited, stay with you. The tutorial's grouped ordering for L2 cache reuse (the [other meaning of swizzling](swizzling.md)) is written out by hand.

### Where you meet it

- OpenAI reports a 16-bit matrix multiplication kernel matching cuBLAS in under 25 lines.
- `torch.compile` uses it. Its default backend, TorchInductor, generates Triton code for NVIDIA, AMD and Intel GPUs.

## CUTLASS and CuTe

**CUTLASS** is NVIDIA's open-source collection of building blocks for matrix multiplication kernels and related computations. It is a toolkit for constructing kernels, not a library of ready-made routines like cuBLAS.

**CuTe** is the layer inside it that describes how data and threads are arranged. Its two core objects:

- A **Layout** is a pair `Shape:Stride`. It is a function from a coordinate to an index.
- A **Tensor** is a Layout plus a pointer to memory.

### Why layouts are worth having

Every note in this folder has involved a mapping:

- Element $(m, n)$ of a tile lives at which address? (row-major, column-major, padded)
- Which lane of the warp holds which element of a fragment?
- Where does swizzling put this element in shared memory?

In raw CUDA each of these is index arithmetic scattered through the kernel. In CuTe each is one Layout object. Layouts can be nested, sliced and composed, and the algorithm is written once against logical coordinates.

### A runnable imitation

Plain Python. A small imitation of the Layout idea, not the library. The examples in blocks 1 to 3 are the ones in the CuTe documentation, and the outputs match.

```python
# A small imitation of CuTe's Layout: a shape and a stride that turn a coordinate into an index.

def flatten(t):
    return [x for item in t for x in flatten(item)] if isinstance(t, tuple) else [t]

def size(shape):
    n = 1
    for extent in flatten(shape):
        n *= extent
    return n

def unflatten(i, shape):
    """Turn one integer into a coordinate with the same nesting as shape (leftmost mode varies fastest)."""
    if not isinstance(shape, tuple):
        return i
    coord = []
    for sub in shape:
        coord.append(unflatten(i % size(sub), sub))
        i //= size(sub)
    return tuple(coord)

def inner(coord, stride):
    """Sum of coordinate times stride over all the leaves."""
    if isinstance(stride, tuple):
        return sum(inner(c, s) for c, s in zip(coord, stride))
    return coord * stride

class Layout:
    def __init__(self, shape, stride):
        self.shape, self.stride = shape, stride

    def __call__(self, *coord):
        coord = coord[0] if len(coord) == 1 else coord
        if isinstance(coord, int):                         # a single integer addresses the whole layout
            return inner(unflatten(coord, self.shape), self.stride)
        return sum(inner(unflatten(c, sh) if isinstance(c, int) else c, st)
                   for c, sh, st in zip(coord, self.shape, self.stride))

    def table(self):
        rows, cols = size(self.shape[0]), size(self.shape[1])
        return [[self(m, n) for n in range(cols)] for m in range(rows)]

# 1. Column-major and row-major are the same shape with different strides
col_major = Layout((2, 4), (1, 2))
row_major = Layout((2, 4), (4, 1))
print("column-major (2,4):(1,2)   ", col_major.table())
print("row-major    (2,4):(4,1)   ", row_major.table())

# 2. Strides need not be dense: this one skips indices 4 to 11
print("padded       (2,4):(12,1)  ", Layout((2, 4), (12, 1)).table())

# 3. A nested layout: the second mode is itself a 2 x 2 arrangement
nested = Layout((2, (2, 2)), (4, (2, 1)))
print("nested (2,(2,2)):(4,(2,1)) ", nested.table())
print("same layout, 1-D coordinate", [nested(i) for i in range(8)])

# 4. The algorithm does not change when the layout does
def row_sums(data, layout):
    rows, cols = size(layout.shape[0]), size(layout.shape[1])
    return [sum(data[layout(m, n)] for n in range(cols)) for m in range(rows)]

logical = [[1, 2, 3, 4], [5, 6, 7, 8]]
for name, layout in (("column-major", col_major), ("row-major", row_major), ("nested", nested)):
    memory = [0] * 8
    for m in range(2):
        for n in range(4):
            memory[layout(m, n)] = logical[m][n]
    print(f"{name:>12}: memory {memory} -> row sums {row_sums(memory, layout)}")

# 5. A layout can describe threads as well as data: which lane owns which accumulator element
#    of mma.m16n8k16? Shape (thread-in-group, group, value) -> element index (row + 16 * column)
owner = {}
frag_c = Layout(((4, 8), (2, 2)), ((32, 1), (16, 8)))
for lane in range(32):
    for i in range(4):
        index = frag_c(lane, i)
        owner[index] = (lane, i)
row, col = 9, 3
print("element (9,3) of C is held by lane, slot:", owner[row + 16 * col])
print("all 128 elements covered once:", sorted(owner) == list(range(128)))
```

Output:

```text
column-major (2,4):(1,2)    [[0, 2, 4, 6], [1, 3, 5, 7]]
row-major    (2,4):(4,1)    [[0, 1, 2, 3], [4, 5, 6, 7]]
padded       (2,4):(12,1)   [[0, 1, 2, 3], [12, 13, 14, 15]]
nested (2,(2,2)):(4,(2,1))  [[0, 2, 1, 3], [4, 6, 5, 7]]
same layout, 1-D coordinate [0, 4, 2, 6, 1, 5, 3, 7]
column-major: memory [1, 5, 2, 6, 3, 7, 4, 8] -> row sums [10, 26]
   row-major: memory [1, 2, 3, 4, 5, 6, 7, 8] -> row sums [10, 26]
      nested: memory [1, 3, 2, 4, 5, 7, 6, 8] -> row sums [10, 26]
element (9,3) of C is held by lane, slot: (5, 3)
all 128 elements covered once: True
```

![Diagram: a tile of two rows and four columns, with its elements lettered a to h, above four strips of 16 memory slots. Column-major stores a e b f c g d h. Row-major stores a to h in order. Padded stores a to d in slots 0 to 3 and e to h in slots 12 to 15. Nested stores a c b d e g f h. A sum under each strip gives the slot of element f: 3, 5, 13 and 6](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/one-tile-four-layouts.svg)

Diagram: the four layouts of blocks 1 to 3, with letters for the elements so that they are not confused with slot numbers. Follow f (yellow), at row 1, column 1. The sum under each strip multiplies its coordinate by the strides and gives its slot. In the nested layout, column 1 is first split into the pair (1, 0), so there are three terms. Source: [kernel_languages_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/kernel_languages_diagrams.py).

Walking through it:

1. **`unflatten` and `inner`.** A coordinate is combined with the strides by multiplying matching entries and adding. A single integer is first converted into a coordinate, with the leftmost dimension varying fastest.
2. **Block 1.** The same `(2,4)` shape with strides `(1,2)` is column-major and with `(4,1)` is row-major. The table shows the index for each $(m, n)$.
3. **Block 2.** Stride 12 between rows leaves a gap. Layouts need not be dense, which is how padding and sub-tiles are expressed.
4. **Block 3.** A shape can contain a shape. Here the four columns are themselves a 2 by 2 arrangement, visited in the order 0, 2, 1, 3.
5. **Block 4.** `row_sums` is written once. It gives 10 and 26 whatever the layout, although the three memory images differ. This is the separation CuTe is built on.
6. **Block 5.** The same object describes threads. This shape and stride are taken from the CUTLASS source for the accumulator of `mma.m16n8k16`: given a lane and a slot, it returns the matrix element. Element (9, 3) is held by lane 5, slot 3, which agrees with the formulas in [Tensor core instructions](tensor-core-instructions.md), and the 128 elements are each covered once.

### What a CuTe kernel looks like

Still CUDA C++, with the same explicit structure as a hand-written kernel. The difference is in the vocabulary:

| Raw CUDA | CuTe |
|---|---|
| Pointer arithmetic for each tile | Tensors sliced into tiles |
| Fragment index formulas | An **MMA atom** for the instruction, tiled over the warps (`TiledMMA`), with `make_fragment_A`, `make_fragment_B`, `make_fragment_C` |
| A hand-written copy loop | A **copy atom**, tiled the same way (`TiledCopy`) |
| Inline assembly for `mma` or `wgmma` | `cute::gemm` |
| Hand-managed barriers | CUTLASS `Pipeline` classes |

You still choose tile sizes, warps, stages and instructions. Nothing is hidden. That is why the fastest kernels are written this way, and also why they are long.

### CuTe DSL

The same model in Python, shipped as CUTLASS Python in CUTLASS 4.

- The concepts carry over: layouts, tensors, copy atoms, MMA atoms, tiled operations, pipelines.
- Kernels are Python functions marked `@cute.kernel`, launched from functions marked `@cute.jit`, and compiled when first called.
- The stated aims: configuration in Python in place of deeply nested C++ templates, faster iteration, and the same hardware primitives underneath.

## CUDA Tile

NVIDIA's own block-level model, described in the current CUDA guide.

- You write what one block does, on tiles. The compiler determines the number of threads and manages parallelism inside the block.
- Because a block follows a single path of control, warp divergence does not arise.
- It is offered as a simpler route to tensor cores and TMA.
- Available in Python as the `cuda.tile` package (`@ct.kernel`), and in C++ from CUDA Toolkit 13.3.

In spirit it is close to Triton: both move the unit of programming from the thread to the block.

## TVM

TVM (Chen et al., 2018) is a compiler for whole models, aimed at running them on many kinds of hardware.

- The computation and the **schedule** (how loops are split, reordered, tiled and parallelised) are written separately.
- Schedules can be searched automatically, guided by a learned cost model.
- The strength is portability: one description, many targets, including CPUs and custom accelerators.

The Triton authors' assessment is that scheduling-language systems such as Halide and TVM "remain less flexible and (for the same algorithm) markedly slower than the best handwritten compute kernels". That gap is the motivation they give for Triton. It is the Triton authors' claim, not an independent measurement.

## Trade-offs

| Language | Reach for it when | Cost |
|---|---|---|
| CUDA C++ | Learning how the hardware works; small or unusual kernels | Everything by hand |
| CuTe / CUTLASS | The last margin of speed matters, or you need the newest hardware features | Steep learning curve; C++ templates; a kernel per architecture |
| CuTe DSL | The same, with faster iteration in Python | Newer and still changing |
| Triton | A custom fused operation that should be fast without months of work | Less control over warps, registers and pipelines; speed depends on the compiler |
| CUDA Tile | Block-level code that stays inside NVIDIA's toolchain | New; NVIDIA only |
| TVM | Deploying a model to many kinds of hardware | Not usually the fastest on a given GPU |

One concrete data point for the top of the range: Colfax Research's own pipelined CuTe kernel reached about 65% of an H100's peak, and the fastest CUTLASS kernel they measured about 84% (see [Asynchronous data movement](asynchronous-data-movement.md)).

## Common confusions

- **Two things are called Triton.** The kernel language here, and NVIDIA's Triton Inference Server, which is a model-serving system. They are unrelated.
- **A Triton "block" is not a thread block.** It is a small array, the value a variable holds. A program instance is the nearer analogue of a thread block.
- **CUTLASS is not cuBLAS.** cuBLAS is a closed library you call. CUTLASS is open source code you build kernels from.
- **CuTe and CuTe DSL are different products.** The first is C++ templates, the second is Python.
- **CUDA Tile is not Triton.** Similar idea, different toolchain.
- **"Tile" has several owners.** In the tiling note it is a sub-matrix. In Triton's paper and in CUDA Tile it is the array type the language is built around. The meanings are close but not identical.
- **A higher-level language does not remove the need to understand the hardware.** Choosing block sizes, reading a profile, and knowing why a kernel is slow all rest on the earlier notes.

## Related concepts

- [CUDA execution model](cuda-execution-model.md): the baseline every language here compiles down to.
- [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md): the loop nest each language expresses.
- [Tensor core instructions](tensor-core-instructions.md): what `tl.dot` and `cute::gemm` become.
- [Asynchronous data movement](asynchronous-data-movement.md): what `num_stages` and the Pipeline classes manage.
- [Swizzling](swizzling.md): layouts that CuTe encodes and Triton chooses for you.
- [FlashAttention](../02-inference-optimisation/flash-attention.md): a kernel written with these tools.
- [Attention kernels in practice](attention-kernels-in-practice.md): what these languages are used to write.

## Sources

- [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) (Tillet, Kung and Cox, 2019)
- [Introducing Triton: Open-source GPU programming for neural networks](https://openai.com/index/triton/) (OpenAI, 2021): comparison table, cuBLAS claim
- [Triton documentation: Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html): blocked program, scalar threads
- [Triton tutorial: Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) and [Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html): the code quoted above
- [triton.Config](https://triton-lang.org/main/python-api/generated/triton.Config.html): `num_warps`, `num_stages`
- [torch.compiler](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler.html) (PyTorch documentation): TorchInductor and Triton
- [CUTLASS documentation](https://docs.nvidia.com/cutlass/latest/index.html) (NVIDIA)
- [CuTe Layouts](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/01_layout.html) (NVIDIA): the layout examples reproduced above
- [CUTLASS source: mma_traits_sm80.hpp](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm80.hpp) (NVIDIA): the fragment layout in block 5
- [CUTLASS Python overview](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) (NVIDIA): CuTe DSL
- [What is CuTe?](https://modal.com/gpu-glossary/host-software/cute), [What is CuTe DSL?](https://modal.com/gpu-glossary/host-software/cute-dsl) and [What is CUTLASS?](https://modal.com/gpu-glossary/host-software/cutlass) (Modal GPU Glossary)
- [CUDA Programming Guide: Writing Tile Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html) (NVIDIA)
- [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://arxiv.org/pdf/1802.04799) (Chen et al., 2018)
- [CUTLASS Tutorial: Efficient GEMM kernel designs with Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/) (Colfax Research): the measurements quoted
