# Swizzling

## In one sentence

"Swizzling" means rearranging where things sit, or the order in which they are handled, so that the hardware can reach them without getting in its own way; the word is used for three different tricks, all listed here.

## Why it matters

- Swizzling is one of the low-level details that separates a correct GPU matrix-multiplication kernel from a fast one.
- Matrix multiplication is where almost all LLM compute goes, so these details are inside every fast attention and feed-forward kernel.
- The word is confusing because it names three unrelated ideas. Knowing which one is meant removes most of the confusion.

## The three meanings at a glance

| Meaning | What is rearranged | Problem it avoids | Where it appears |
|---|---|---|---|
| 1. Shared-memory swizzle | The physical position of data inside a GPU's shared memory | Bank conflicts | CUTLASS/CuTe, TMA, FlashAttention-3 style kernels |
| 2. Threadblock swizzle | The order in which output tiles are computed | L2 cache misses | CUTLASS, Triton |
| 3. Pointer swizzling | References inside saved data, converted to memory addresses on load | Slow loading | Serialisation in general; avoided by modern model formats |

Meaning 1 is most likely the one meant when swizzling comes up alongside GPU kernels for LLMs.

Background needed: the GPU memory levels in [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md).

---

## Meaning 1: shared-memory swizzle

### Setting

A fast matrix-multiplication kernel works in stages:

1. Copy a tile of the input matrix from main GPU memory into **shared memory**, the small fast scratch area on each streaming multiprocessor.
2. Have the 32 threads of a warp read pieces of the tile from shared memory into registers.
3. Feed the registers to the tensor cores.

Step 2 is where the trouble starts.

### What a bank conflict is

Per the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html):

- Shared memory is divided into **32 banks**.
- Successive 4-byte words go to successive banks. Word 0 is in bank 0, word 1 in bank 1, ... word 32 is back in bank 0.
- Each bank can serve one word per clock cycle.
- If several threads in one request need different words from the **same bank**, that is a **bank conflict**. The request is split and served over several cycles.

An analogy: 32 checkout tills. If 32 shoppers each go to a different till, everyone is served at once. If 8 shoppers all queue at till 3, it takes 8 rounds.

### Why matrix kernels hit conflicts

- The copy into shared memory writes the tile **row by row**. Rows are contiguous, so each row is spread evenly across banks. No conflict.
- The tensor-core load instruction then reads **down columns**: the same position in several rows at once.
- If each row is a multiple of 128 bytes long (32 banks × 4 bytes), the same position in every row sits in the same bank.

So the write pattern and the read pattern want different layouts. The [TurboMind paper's appendix](https://arxiv.org/pdf/2508.15601) describes exactly this: horizontal `cp.async` writes, vertical `ldmatrix` reads. The CUDA guide's own example shows a column access producing an eight-way conflict.

### The fix: shift each row by a different amount, using XOR

Take a tile whose rows are 128 bytes. Cut each row into eight 16-byte **sectors**. Each sector covers 4 banks.

The rule, as given in [Modern GPU Programming for MLSys](https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_tma/index.html):

$$\text{physical sector} = \text{logical sector} \oplus \text{row}$$

where $\oplus$ is bitwise XOR.

Where logical sector 3 ends up, row by row:

| Row | 3 XOR row | Physical sector |
|---|---|---|
| 0 | 011 ⊕ 000 | 3 |
| 1 | 011 ⊕ 001 | 2 |
| 2 | 011 ⊕ 010 | 1 |
| 3 | 011 ⊕ 011 | 0 |
| 4 | 011 ⊕ 100 | 7 |
| 5 | 011 ⊕ 101 | 6 |
| 6 | 011 ⊕ 110 | 5 |
| 7 | 011 ⊕ 111 | 4 |

Reading column 3 from all eight rows now touches eight different sectors, so eight different groups of banks. No conflict.

![Animation: an 8 by 8 tile of sectors before and after each row is reordered by XOR with its row number](../../visuals/gifs/hardware-engineering/03-gpu-kernels/swizzle-xor-rows.gif)

Animation: the tile above, with each cell showing its logical sector number and the banks it occupies marked along the top. Reading sector 3 from all eight rows first hits banks 12 to 15 eight times, so the read takes 8 cycles. Then each row is reordered by "sector XOR row", with the binary sum from the table shown as the row moves. The same read now lands in eight different groups of banks and takes 1 cycle. Every row still holds the same eight sectors, so no space is added. Source: [swizzling.py](../../visuals/src/hardware-engineering/03-gpu-kernels/swizzling.py).

### Why XOR

| Property | Why it is useful |
|---|---|
| For a fixed row, XOR just reorders the eight sectors | No two pieces of data land in the same place, and nothing is lost |
| For a fixed sector, the eight rows give eight different results | Column reads never collide |
| Applying it twice gives back the original | The same formula both stores and finds data |
| It is a single cheap bit operation | Address calculation stays fast |
| Data inside a 16-byte sector stays in order | Row writes remain contiguous and efficient |

### A runnable check

```python
ROWS, SECTORS = 8, 8                 # an 8-row tile; each 128-byte row = 8 sectors of 16 bytes

def banks(row, sector):              # 32 banks of 4 bytes -> one 128-byte row spans every bank once
    start = (row * 128 + sector * 16) // 4 % 32
    return set(range(start, start + 4))

col = 3                              # read logical sector 3 from all 8 rows at once
plain    = [banks(r, col)     for r in range(ROWS)]
swizzled = [banks(r, col ^ r) for r in range(ROWS)]   # physical sector = logical sector XOR row

print(len(set.union(*plain)))        # 4  -> all 8 rows fight over the same 4 banks
print(len(set.union(*swizzled)))     # 32 -> 8 rows land on 8 disjoint groups of banks
```

1. `banks` returns which four banks a given sector of a given row occupies.
2. Without swizzling, all eight rows need the same 4 banks: an eight-way conflict.
3. With swizzling, the eight rows use all 32 banks between them: no conflict.

### The key point: logical versus physical

Swizzling changes where data **is**, not what it **means**. The kernel still thinks in terms of "row 5, column 3". A layout function translates that to a physical address.

The consequence: everything that touches the tile must agree on the layout. The copy that writes it, the layout description, and the instruction that reads it must all use the same swizzle, as the MLSys chapter stresses.

### How it appears in real code

**TMA (H100 and later).** The Tensor Memory Accelerator copies tiles into shared memory asynchronously and can apply the swizzle itself while copying. The [CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) lists four modes:

| Mode | Swizzle width | Pattern repeats after |
|---|---|---|
| None | n/a | n/a |
| 32B | 32 bytes | 256 bytes |
| 64B | 64 bytes | 512 bytes |
| 128B | 128 bytes | 1,024 bytes |

All work in 16-byte chunks. The 128B mode repeats every 8 rows of 128 bytes, which is the example above. The guide's formula also folds in the tile's starting address.

**CuTe (CUTLASS).** The swizzle is a small function with three parameters, defined in [`swizzle.hpp`](https://github.com/NVIDIA/cutlass/blob/bf9da7b76c766d7ee7d536afc77880a4ef1f1156/include/cute/swizzle.hpp) and described in the [CUTLASS docs](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/types.html):

| Parameter | Meaning |
|---|---|
| `BBits` | How many bits take part |
| `MBase` | How many low bits to leave alone |
| `SShift` | How far above the target bits the source bits sit |

It takes one group of address bits and XORs it into another group lower down:

```python
def swizzle(offset, bbits, mbase, sshift):
    mask = (1 << bbits) - 1
    yyy = mask << (mbase + max(0, sshift))        # the bits that are read
    return offset ^ ((offset & yyy) >> sshift)    # ...and XORed into the bits sshift places lower

# Byte offsets, parameters (3, 4, 3): bits 4-6 = sector within a 128-byte row, bits 7-9 = row
for row, sector in [(0, 3), (1, 3), (2, 3), (5, 6)]:
    physical = swizzle(row * 128 + sector * 16, 3, 4, 3)
    print(row, sector, "->", (physical // 16) % 8, "expected", sector ^ row)
```

Reading it against the 128-byte example:

1. `mbase = 4` leaves the low 4 bits alone: the position inside a 16-byte sector.
2. `bbits = 3` means three bits take part: enough to number eight sectors.
3. `sshift = 3` takes the three bits just above (the row number) and XORs them into the sector bits.

![Diagram: the ten bits of byte address 736 in three groups: row 5 is 101, sector 6 is 110, and the place in the sector is 0000. The row bits are copied three places to the right and XORed into the sector bits, which become 011. The result is byte address 688: still row 5, but sector 3.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/swizzle-address-bits.svg)

Diagram: the last case in the code, row 5 and sector 6, one bit per cell. The row bits (blue) stay where they are, and a copy of them changes the sector bits (yellow). The data moves from byte 736 to byte 688, so it is read from other banks. The byte addresses and bank numbers are my arithmetic. Real kernels often count in elements instead of bytes, which changes the parameters. Source: [swizzling_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/swizzling_diagrams.py).

So with these parameters on byte offsets, the general formula reduces to "sector XOR row". This parameter choice is a worked illustration here, checked by running the code. Real kernels pick parameters to match their element size and tile shape.

### Where LLMs meet this

- Every tensor-core matrix multiplication in a tuned library goes through a layout like this.
- [FlashAttention-3](../02-inference-optimisation/flash-attention.md) is built on TMA copies and tensor-core instructions, the setting where TMA swizzle modes apply.
- Inference engines with hand-written kernels use it too. TurboMind (LMDeploy) documents it in the [paper cited above](https://arxiv.org/pdf/2508.15601).

---

## Meaning 2: threadblock swizzle (cache-friendly ordering)

### Setting

A large matrix multiplication $C = AB$ is split into tiles of $C$. Each tile is computed by one **threadblock** (called a "program" in Triton).

- The tile in tile-row $m$, tile-column $n$ needs strip $m$ of $A$ and strip $n$ of $B$.
- Those strips are fetched from main memory through the **L2 cache**, which all threadblocks share.

### The problem

Threadblocks are launched roughly in numerical order. With the obvious numbering (left to right, row by row), the first nine tiles are all in tile-row 0:

- They share one strip of $A$. Good.
- They need nine different strips of $B$. Nothing is reused.

### The fix

Renumber so that consecutive threadblocks cover a compact 2D patch rather than a long thin row. A 3 × 3 patch needs only three strips of $A$ and three of $B$.

The [Triton matrix-multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) does this with a `GROUP_SIZE_M` parameter. For a 9 × 9 grid of tiles, computing the first nine output tiles loads:

| Order | Blocks loaded |
|---|---|
| Row by row | 90 |
| Grouped | 54 |

![Animation: the first nine output tiles computed row by row and in a 3 by 3 group, with a count of blocks loaded](../../visuals/gifs/hardware-engineering/03-gpu-kernels/threadblock-swizzle-order.gif)

Animation: the 9 by 9 grid of output tiles twice, with $A$ to the left and $B$ above, so that a tile's strip of $A$ is in its row and its strip of $B$ is in its column. The first nine tiles are computed in each order. A strip that has to be loaded fills in blue and adds 9 to the counter, and a strip that is already in the cache flashes green. Row by row needs 1 strip of $A$ and 9 of $B$: 90 blocks. Grouped 3 by 3 needs 3 strips of each: 54 blocks. Source: [swizzling.py](../../visuals/src/hardware-engineering/03-gpu-kernels/swizzling.py).

### A runnable check

```python
def tiles_touched(order, n_first=9):
    a_rows = {m for m, n in order[:n_first]}     # each output tile (m, n) needs row-strip m of A
    b_cols = {n for m, n in order[:n_first]}     # ...and column-strip n of B
    return 9 * len(a_rows) + 9 * len(b_cols)     # each strip is 9 blocks long

row_major = [(pid // 9, pid % 9) for pid in range(81)]
GROUP_M = 3
grouped = [(g * GROUP_M + (p % GROUP_M), p // GROUP_M)
           for g in range(9 // GROUP_M) for p in range(GROUP_M * 9)]

print(tiles_touched(row_major))   # 90
print(tiles_touched(grouped))     # 54
```

1. `row_major` visits tiles (0,0), (0,1), (0,2)... One strip of $A$, nine of $B$: 9 + 81 = 90 blocks.
2. `grouped` visits (0,0), (1,0), (2,0), (0,1)... Three strips of each: 27 + 27 = 54 blocks.

### Does it help?

- Triton's tutorial reports 220 to 245 TFLOPS on an A100, more than 10%.
- CUTLASS includes the same idea under the name **threadblock swizzle**: consecutively launched threadblocks are mapped to packed 2D regions to raise the chance of reusing data in the last-level cache ([Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html)).
- It is not guaranteed. [Simon Boehm's worklog](https://siboehm.com/articles/22/CUDA-MMM) tried it and saw no gain, presumably because the L2 hit rate was already about 80%.

Note the assumption underneath: threadblocks really do launch in increasing order of their index. Boehm's write-up flags this explicitly.

---

## Meaning 3: pointer swizzling (loading saved data)

### The classic definition

From [Wikipedia](https://en.wikipedia.org/wiki/Pointer_swizzling):

- In memory, data structures refer to each other by **pointers** (memory addresses).
- Addresses are meaningless once saved to disk, because the data will sit somewhere else next time.
- **Unswizzling** (on save): replace each pointer with something stable, such as an ID or an offset in the file.
- **Swizzling** (on load): convert those IDs or offsets back into real memory addresses.

![Diagram: three linked objects, A to B to C, shown three times. In memory they sit at addresses 5000, 5400 and 5200, and each stores the address of the next. In the file they sit at offsets 0, 100 and 200 and store offsets. Loaded again at 9000, 9100 and 9200, they store the new addresses.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/pointer-swizzling.svg)

Diagram: three objects of 100 bytes, each of which records where the next one is (yellow). Saving replaces the addresses with offsets from the start of the file. Loading adds the new starting address, 9000 here, to every offset, and the links (blue arrows) work again. All the numbers are made up. A program may also place each object separately, and then it needs a table of new addresses. Source: [swizzling_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/swizzling_diagrams.py).

Swizzling costs time on every load, in proportion to the number of references.

### Relevance to LLMs: designing the problem away

This meaning is a general systems idea, not an LLM technique. It is included because modern model file formats are designed so that loading needs almost no fix-up work. The sources below do not use the word "swizzling" themselves; the connection is drawn here.

**llama.cpp and `mmap`.** Described in [Edge AI Just Got Faster](https://jart.dev/mmap/) and the original [GitHub issue](https://github.com/ggml-org/llama.cpp/issues/91):

1. The old loader read the file and copied tensors into freshly built in-memory structures.
2. The new format stores tensor data on disk in exactly the layout used at run time, aligned to 32-byte boundaries.
3. The file is then mapped straight into memory with `mmap`. Nothing is copied or converted.
4. The operating system pages data in on demand, keeps it cached between runs, and shares it between processes.

The article claims load times improved by up to 100× on Linux, once the file is in the page cache.

![Diagram: two processes each see all 42 pages of one file as a row of outlines. Three pages are filled in both rows, and arrows lead from them to the same three pages in the page cache in main memory. One arrow shows those pages being read from the file on disk. The rest of the file is not read.](../../visuals/diagrams/hardware-engineering/05-serving-systems/memory-mapping.svg)

Diagram: steps 3 and 4, for a small file of 42 pages. Two processes use the file as if it were in their own memory, but each page (yellow) is read from disk once and kept once. This works because the bytes on disk are already laid out as the program needs them, so there is nothing to convert. The file is a toy from [Model file formats and loading](../05-serving-systems/model-file-formats-and-loading.md). Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

**safetensors.** Per its [specification](https://github.com/safetensors/safetensors):

| Part of file | Contents |
|---|---|
| First 8 bytes | Size of the header |
| Header | JSON listing each tensor's type, shape and byte offsets |
| Rest | One flat buffer of raw tensor bytes |

Tensors are located by offset into the buffer, so the file can be memory-mapped and individual tensors loaded lazily. The README notes true zero-copy applies on CPU. Loading to a GPU always involves a copy.

---

## Common confusions

- **The three meanings are unrelated.** They share a name and the general flavour of "rearranging", nothing more.
- **Shared-memory swizzling does not change the result.** It is invisible outside the kernel.
- **Bank conflicts are not cache misses.** A bank conflict is about simultaneous access to shared memory within one warp. A cache miss is about data not being in the L2 cache. Meaning 1 fixes the first, meaning 2 the second.
- **Swizzling is not specific to attention.** It is a matrix-multiplication technique. LLMs benefit because they are mostly matrix multiplication.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [FlashAttention](../02-inference-optimisation/flash-attention.md)
- [CUDA execution model](cuda-execution-model.md): threads, warps and blocks, the setting for all of this.
- [Tensor core instructions](tensor-core-instructions.md): the instructions whose access pattern makes the swizzle necessary.
- [Asynchronous data movement](asynchronous-data-movement.md): TMA, which writes swizzled tiles.
- [Kernel languages](kernel-languages.md): CuTe layouts and Triton, which handle the swizzle for you.
- [Quantisation](../02-inference-optimisation/quantisation.md): llama.cpp model files usually hold quantised weights.
- [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md): bank conflicts and coalescing treated together.
- [Model file formats and loading](../05-serving-systems/model-file-formats-and-loading.md): the other meaning of swizzling, and how weights reach the GPU.

## Sources

Shared-memory swizzle:

- [Asynchronous Data Copies, CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) (NVIDIA)
- [Async Data Movement: TMA, Modern GPU Programming for MLSys](https://mlc.ai/modern-gpu-programming-for-mlsys/chapter_tma/index.html)
- [CuTe `swizzle.hpp`, CUTLASS source](https://github.com/NVIDIA/cutlass/blob/bf9da7b76c766d7ee7d536afc77880a4ef1f1156/include/cute/swizzle.hpp) (NVIDIA)
- [CuTe DSL types, CUTLASS documentation](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/types.html) (NVIDIA)
- [Inference with TurboMind (LMDeploy), Appendix C](https://arxiv.org/pdf/2508.15601) (2025)
- [Re-deriving CuTe: layout algebra and a modern GEMM](https://kuanzhou.online/blog/cute-from-scratch/) (blog, in Chinese)

Threadblock swizzle:

- [Matrix Multiplication tutorial, Triton documentation](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- [Efficient GEMM in CUDA, CUTLASS documentation](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) (NVIDIA)
- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM) (Simon Boehm, 2022)

Pointer swizzling and model loading:

- [Pointer swizzling, Wikipedia](https://en.wikipedia.org/wiki/Pointer_swizzling)
- [Edge AI Just Got Faster](https://jart.dev/mmap/) (Justine Tunney, 2023)
- [Should use mmap for model loading, llama.cpp issue 91](https://github.com/ggml-org/llama.cpp/issues/91)
- [safetensors repository and format specification](https://github.com/safetensors/safetensors)
