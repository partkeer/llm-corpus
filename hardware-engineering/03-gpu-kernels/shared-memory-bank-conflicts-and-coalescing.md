# Shared memory, bank conflicts and coalescing

## In one sentence

A GPU reads memory one warp at a time, so the pattern formed by the 32 addresses in each request decides how much of the memory system's capacity is used: neighbouring addresses in global memory merge into a few transactions (coalescing), and addresses spread over the 32 banks of shared memory are all served in one cycle (no bank conflicts).

## Why it matters

- Much of an LLM kernel's time goes on moving data, not on arithmetic. The [FlashAttention-4 paper](https://arxiv.org/html/2603.05451v1) reports that on Blackwell chips, shared-memory traffic and exponentials take 25 to 60% more time than the matrix multiplications themselves.
- The access pattern alone, with the arithmetic unchanged, can change speed many times over. NVIDIA's own worked example goes from 12.8 to 199.4 GB/s.
- It explains choices that otherwise look arbitrary: swizzled tiles, padded arrays, tile shapes, and the order of dimensions in a KV cache.
- Profilers report problems in exactly these terms, so the vocabulary is needed to read them.

This note gathers two ideas introduced separately elsewhere: coalescing, from the [CUDA execution model](cuda-execution-model.md), and bank conflicts, from [Swizzling](swizzling.md). It treats them as two halves of one question: what does one warp's memory request cost?

## Where a kernel's data lives

A kernel can keep data in several places. They differ in speed, size and who can see them.

| Place | Who can see it | Managed by | The rule that matters |
|---|---|---|---|
| Registers | One thread | The compiler | A limited number per thread, see occupancy in [CUDA execution model](cuda-execution-model.md) |
| Shared memory | All threads in one block | The programmer | Avoid bank conflicts |
| L1 cache | One SM | The hardware | Shares its physical memory with shared memory |
| L2 cache | The whole chip | The hardware | Helps when data is reused soon |
| Global memory (the chip's HBM) | Everything | The programmer | Make accesses coalesce |

A few facts to fix the picture:

- Shared memory and the L1 cache are carved out of the same on-chip memory. The [Nsight Compute guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) describes the underlying physical memory as "split between" the two.
- The [CUDA compute capability table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) lists up to 228 KB of shared memory per SM on Hopper (capability 9.0) and Blackwell (10.0), and 32 banks on every listed generation.
- An older NVIDIA tutorial by [Harris (2013)](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/) puts shared memory's latency at roughly 100 times lower than uncached global memory, provided there are no bank conflicts. The figure is old, but the ordering has not changed.

The standard pattern in a fast kernel follows from this table:

1. Load a tile of data from global memory into shared memory, in a coalesced way.
2. Do the arithmetic from shared memory and registers, with no bank conflicts.
3. Write the result back to global memory once, in a coalesced way.

Each step has its own rule. The rest of the note takes them in turn.

## Rule 1: coalescing in global memory

### What the hardware does

When a warp executes a load, its 32 threads present 32 addresses at once. The hardware does not make 32 trips. The [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) says the loads and stores of a warp "are coalesced by the device into as few as possible transactions".

- Global memory is fetched in 32-byte units. Nsight Compute calls them **sectors**.
- On current chips, the cost of a request is the number of distinct 32-byte sectors needed to cover all the addresses.
- A sector is fetched whole, even if only one of its bytes was wanted.

So the question for any load is: how many sectors do my 32 addresses touch, and how much of each do I use?

### The cases

For 32 threads each reading one 4-byte value (128 bytes wanted in total):

| Pattern | Sectors fetched | Bytes fetched | Share used |
|---|---|---|---|
| Consecutive values, aligned to a sector boundary | 4 | 128 | 100% |
| Consecutive values, not aligned | 5 | 160 | 80% |
| Every second value (stride 2) | 8 | 256 | 50% |
| Values 32 bytes or more apart | 32 | 1,024 | 12.5% |

Details from the Best Practices Guide that are easy to miss:

- **Order inside the warp does not matter.** If the threads read the same 32 values in a shuffled order, it is still four sectors.
- **Unused threads do not help.** If only some threads take part, any sector they touch is still fetched whole.
- **Alignment is nearly free to get right.** Memory from `cudaMalloc()` is aligned to at least 256 bytes. Choosing block sizes that are multiples of 32 keeps each warp's slice aligned.

![Animation: one warp's 32 reads landing in global memory for strides 1, 2 and 8, with the sectors fetched and the share used](../../visuals/gifs/hardware-engineering/03-gpu-kernels/coalescing-transactions.gif)

Animation: three rows of the table. Each small box is one 4-byte value, and each outlined group of eight is one 32-byte sector. With a stride of 1 the 32 values fill 4 sectors exactly. With a stride of 2 they spread over 8 sectors, and half of every sector is fetched for nothing. With a stride of 8 values (32 bytes) every thread lands in its own sector: 32 sectors, 1,024 bytes fetched for the same 128 bytes wanted. Source: [shared_memory_bank_conflicts_and_coalescing.py](../../visuals/src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing.py).

### Measured effect

The guide measures simple copy kernels on a Tesla V100:

- An aligned copy reaches about 790 GB/s.
- A misaligned copy needs five sectors instead of four, so four-fifths of the speed would be expected. The measured figure is about nine-tenths, because neighbouring warps reuse the over-fetched sectors from the cache.
- With a stride between threads, there is no such rescue. A stride of 2 gives 50% efficiency, and efficiency keeps falling until every thread has its own sector.

The guide ranks this as a high-priority item: "Ensure global memory accesses are coalesced whenever possible."

### Where strides come from

Nobody writes a stride on purpose. They appear from ordinary data layouts:

- **Walking down a column of a matrix stored row by row.** Neighbouring threads are a whole row apart. For any matrix of 4-byte values wider than 8 columns, that is one sector per thread (my arithmetic).
- **Arrays of records.** If each record holds several fields and the kernel wants one field, neighbouring threads are one record apart.
- **Gathers through an index.** Embedding lookups and paged KV caches fetch rows from arbitrary places. Each row is contiguous, but different rows are not neighbours.

The cure is always the same idea: arrange for thread $i$ and thread $i+1$ to want neighbouring addresses. Either change which thread handles which element, or change the layout of the data.

## Rule 2: bank conflicts in shared memory

### What the hardware does

Shared memory is built differently. It is divided into 32 **banks**, and the banks can all be read in the same cycle.

- Successive 4-byte words go to successive banks. Word 0 is in bank 0, word 31 in bank 31, word 32 in bank 0 again.
- Each bank can deliver one word per cycle.
- If a warp's request needs two different words from the same bank, that is a **bank conflict**. The hardware splits the request into as many conflict-free pieces as needed and serves them one after another.

The Best Practices Guide states the cost exactly: a conflicted request decreases "the effective bandwidth by a factor equal to the number of separate memory requests". An 8-way conflict takes 8 times as long.

Two exceptions:

- **Many threads reading the same word is not a conflict.** The word is read once and broadcast to all of them.
- **Many threads writing the same word** is allowed but only one write succeeds, and the Nsight guide notes that which one is undefined.

### The stride rule

Suppose thread $t$ reads word $t \times s$, for some stride $s$.

- Thread $t$ lands in bank $(t \times s) \bmod 32$.
- The number of threads that share each bank is the largest number dividing both $s$ and 32 (my arithmetic; the code below confirms it).

| Stride in words | Threads per bank | Cycles |
|---|---|---|
| 1 | 1 | 1 |
| Any odd number | 1 | 1 |
| 2 | 2 | 2 |
| 4 | 4 | 4 |
| 16 | 16 | 16 |
| 32 | 32 | 32 |
| 33 | 1 | 1 |

Two things follow.

- Powers of two are the worst strides, and powers of two are exactly the tile widths programmers like.
- A stride of 33 is as good as a stride of 1. That observation is the whole basis of the padding fix below.

![Animation: one warp's 32 requests queueing at the 32 banks for strides 1, 2 and 32](../../visuals/gifs/hardware-engineering/03-gpu-kernels/bank-conflicts-stride.gif)

Animation: the stride table as queues. Each slab is one thread's request, and each box along the bottom is one bank, which serves one word per cycle. With a stride of 1 every request has its own bank, so all 32 are served in 1 cycle. With a stride of 2 they pair up, and half wait a turn. With a stride of 32 they all queue at bank 0, which needs 32 cycles while the other 31 banks sit idle. Source: [shared_memory_bank_conflicts_and_coalescing.py](../../visuals/src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing.py).

### Notice the difference from Rule 1

The two rules are not the same rule twice.

| | Global memory | Shared memory |
|---|---|---|
| Unit | 32-byte sector | 4-byte word in one of 32 banks |
| Good pattern | Addresses close together | Addresses in different banks |
| Stride 33 words | Terrible: 32 sectors | Perfect: no conflicts |
| All threads read one word | One sector, mostly wasted | Free: a broadcast |
| What is lost | Bandwidth: unused bytes are fetched | Time: the request is replayed in pieces |

A pattern can be ideal for one and bad for the other. The next section is the standard example.

## When the two rules collide

The Best Practices Guide works through computing $C = AA^\top$ in tiles, on a Tesla V100. The second factor needs columns of $A$, and $A$ is stored row by row.

| Version | What changed | Effective bandwidth |
|---|---|---|
| 1. Naive | Threads read down columns of $A$ in global memory: a stride of one row | 12.8 GB/s |
| 2. Tile in shared memory | Read $A$ along rows (coalesced), store it transposed in a shared-memory tile | 140.2 GB/s |
| 3. Padded tile | Declare the tile one column wider | 199.4 GB/s |

Step 2 fixes Rule 1 and breaks Rule 2:

- To coalesce the global reads, the warp reads along a row of $A$.
- To store the transpose, it must then write down a column of the shared tile.
- The tile is 32 wide, so neighbouring threads write 32 words apart. Every thread hits the same bank. That is a 32-way conflict.

Step 3 changes one line:

```text
__shared__ float transposedTile[TILE_DIM][TILE_DIM + 1];
```

- Now each row is 33 words long, so walking down a column is a stride of 33.
- As the table above shows, 33 behaves like 1. The conflicts vanish.
- The price is one unused column: 32 extra words.

![Diagram: two grids of shared-memory words shaded by bank. In the tile 32 words wide, every row starts at bank 0, so column 3 is bank 3 in every row. In the tile 33 wide, each row starts one bank later, so column 3 meets banks 3, 4, 5 and so on. Below, bars show 12.8 GB/s without a tile, 140.2 with the 32-wide tile and 199.4 with the 33-wide one.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/padded-tile.svg)

Diagram: the shade of a cell stands for its bank, from 0 (dark) to 31 (bright). A warp writes one column (yellow), and the numbers in it are the banks it meets. Padding moves each row along by one bank, so no two threads want the same one. The cycles are for all 32 rows, from the stride table. The bandwidths are the guide's measurements for the whole kernel, so padding gains 1.4 times (my arithmetic), not 32. Source: [shared_memory_bank_conflicts_and_coalescing_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing_diagrams.py).

The overall gain is 15.6 times (my arithmetic), with not one multiplication added or removed.

The guide lists three reasons to use shared memory at all: to make global accesses coalesce, to avoid loading the same data from global memory more than once, and to avoid wasted bandwidth.

## Fixing bank conflicts

| Fix | How it works | Cost | Where it is used |
|---|---|---|---|
| Change who reads what | Make each warp walk along rows, not down columns | None, when possible | Simple kernels |
| Padding | Make the row length odd (for example 33), so column strides stop sharing banks | A little wasted shared memory; the tile is no longer a neat power of two | Hand-written CUDA |
| Swizzling | Store each row with its columns shuffled by an XOR with the row number | None in space; address arithmetic becomes less obvious | CUTLASS, TMA copies, FlashAttention-3 and later |
| Keep it in registers | Values used many times by one thread never go through shared memory | Registers are limited per thread | Accumulators in matrix kernels |

Why modern kernels swizzle instead of padding:

- Shared memory is scarce. Large tiles for tensor cores already take a large part of an SM's allowance, and padding takes more.
- Hardware copy engines move fixed-shape tiles. On H100 and later, the Tensor Memory Accelerator can apply the swizzle itself while copying. See [Swizzling](swizzling.md) and [Asynchronous data movement](asynchronous-data-movement.md).

## Seeing it in a profiler

These problems are invisible in the source code and plain in a profile. NVIDIA's kernel profiler, Nsight Compute, reports them directly. See [Profiling and utilisation](profiling-and-utilisation.md) for the tool itself.

| Metric | Meaning | Good value |
|---|---|---|
| Sectors per request (`Sectors/Req`) | Average 32-byte sectors per warp-level load or store | 4 for 4-byte values, 8 for 8-byte, 16 for 16-byte, with all 32 threads active |
| L1 hit rate | Share of requested sectors already in the L1 cache | Higher is better |
| Shared-memory bank conflicts | Reported in the shared-memory table of the memory analysis | None |
| Wavefronts | Number of cycles needed to serve the requests | Fewer is better for the same requests |
| Warp stall reasons | Why sampled warps were not making progress | Not dominated by memory waits |

Reading them:

- Sectors per request far above the ideal value means the access is not coalescing. The Nsight guide says exactly this: higher numbers "can imply uncoalesced memory accesses".
- The same request count with more wavefronts means requests are being split and replayed. In shared memory, that is the signature of bank conflicts.
- The Best Practices Guide also names "Global Memory Load Efficiency" and "Global Memory Store Efficiency", which compare bytes wanted with bytes moved. These are the "share used" column in the table above.

## Where LLM kernels meet this

**Matrix multiplication and attention tiles.**

- Tensor-core instructions read their operands from shared memory in a fixed pattern.
- A plain row-by-row tile makes that pattern conflict, so the tile is swizzled. This is the main reason the swizzle exists.

**The order of dimensions in a KV cache.**

- [FlashInfer's documentation](https://docs.flashinfer.ai/tutorials/kv_layout.html) (read December 2026) offers two layouts for the cache: token, then head, then dimension (called NHD), or head, then token, then dimension (HND).
- An attention kernel for one head wants that head's keys for consecutive tokens. In HND they are neighbours in memory. In NHD they are separated by the other heads.
- The documentation says HND is friendlier to the GPU when the cache is stored in 8-bit values, and that the authors saw no significant difference at 16-bit, so NHD is the default for readability.
- The documentation does not explain the 8-bit result further. The practical lesson is that layout effects are measured, not assumed.

![Diagram: two memory strips holding the same 24 keys, for 6 tokens and 4 heads. With the token first, the keys of head 1 are in six separate places, one per token. With the head first, they are six neighbours in one block.](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/cache-dimension-order.svg)

Diagram: a cache of 6 tokens and 4 heads, small enough to draw and made up for this picture. Memory runs from left to right, and each cell is one whole key of D numbers. An attention kernel working on head 1 needs the yellow cells. The gaps between groups are only there to make the picture easier to read: in memory there are none. Source: [shared_memory_bank_conflicts_and_coalescing_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing_diagrams.py).

**Paged KV caches.**

- A [paged cache](../02-inference-optimisation/batching-and-paged-attention.md) scatters a sequence's tokens over fixed-size pages.
- Inside a page, tokens are contiguous, so loads coalesce. Between pages, the kernel jumps.
- The [FlashInfer paper](https://arxiv.org/html/2501.01005) describes the approach: gather the needed rows into contiguous shared memory first, then run dense tensor-core arithmetic on the gathered tile.
- See [Attention kernels in practice](attention-kernels-in-practice.md).

**Embedding lookups.**

- A lookup fetches scattered rows of the embedding table. Each row is long and contiguous, so little is wasted.

**Shared memory as the bottleneck on new chips.**

- From Hopper to Blackwell, tensor-core speed for 16-bit arithmetic rose from about 1 to 2.25 PFLOPs/s, while shared-memory bandwidth grew more slowly or not at all, according to the FlashAttention-4 paper.
- So shared-memory traffic became a limit in its own right, even with no conflicts.
- Blackwell adds 256 KB per SM of **tensor memory**, a separate place where tensor cores put their results. FlashAttention-4 uses it to keep intermediate results out of shared memory.

## A simulation of both rules

A toy model of one warp. It counts sectors for global memory and cycles for shared memory. It models the rules stated above, not real hardware timing.

```python
# Toy model of one warp (32 threads) making one memory request.
# Counts 32-byte sectors (global memory) and bank-conflict degree (shared memory).
WARP, WORD, SECTOR, BANKS = 32, 4, 32, 32

def global_cost(addresses):
    """Sectors fetched, and the share of fetched bytes actually used."""
    sectors = {a // SECTOR for a in addresses}
    used = len(set(addresses)) * WORD
    return len(sectors), used / (len(sectors) * SECTOR)

def shared_cost(addresses):
    """Cycles needed: the largest number of DIFFERENT words in one bank."""
    per_bank = {}
    for a in set(addresses):                 # same word twice = broadcast, no conflict
        per_bank.setdefault((a // WORD) % BANKS, set()).add(a)
    return max(len(words) for words in per_bank.values())

print("Global memory: thread t reads word (offset + t * stride)")
print(f"{'stride':>6} {'offset':>6} {'sectors':>8} {'bytes used':>11}")
for stride, offset in [(1, 0), (1, 3), (2, 0), (4, 0), (8, 0), (32, 0)]:
    addrs = [(offset + t * stride) * WORD for t in range(WARP)]
    n, eff = global_cost(addrs)
    print(f"{stride:>6} {offset:>6} {n:>8} {eff:>10.1%}")

print("\nShared memory: thread t reads word (t * stride)")
print(f"{'stride':>6} {'cycles':>7}   note")
notes = {1: "one word per bank", 3: "odd strides never conflict", 32: "a column of a 32-wide tile",
         33: "the same column after padding to 33", 0: "all read one word: broadcast"}
for stride in [1, 2, 3, 4, 16, 32, 33, 0]:
    addrs = [t * stride * WORD for t in range(WARP)]
    print(f"{stride:>6} {shared_cost(addrs):>7}   {notes.get(stride, '')}")

print("\nColumn c of a 32 x 32 tile, three layouts (cycles for each column):")
def column(layout, c):
    if layout == "plain":
        return [(r * 32 + c) * WORD for r in range(32)]
    if layout == "padded":
        return [(r * 33 + c) * WORD for r in range(32)]
    return [(r * 32 + (c ^ r)) * WORD for r in range(32)]        # XOR swizzle
for layout in ["plain", "padded", "swizzled"]:
    worst = max(shared_cost(column(layout, c)) for c in range(32))
    size = 32 * (33 if layout == "padded" else 32) * WORD
    print(f"{layout:>9}: worst column {worst:>2} cycles, tile uses {size} bytes")
```

Output:

```text
Global memory: thread t reads word (offset + t * stride)
stride offset  sectors  bytes used
     1      0        4     100.0%
     1      3        5      80.0%
     2      0        8      50.0%
     4      0       16      25.0%
     8      0       32      12.5%
    32      0       32      12.5%

Shared memory: thread t reads word (t * stride)
stride  cycles   note
     1       1   one word per bank
     2       2   
     3       1   odd strides never conflict
     4       4   
    16      16   
    32      32   a column of a 32-wide tile
    33       1   the same column after padding to 33
     0       1   all read one word: broadcast

Column c of a 32 x 32 tile, three layouts (cycles for each column):
    plain: worst column 32 cycles, tile uses 4096 bytes
   padded: worst column  1 cycles, tile uses 4224 bytes
 swizzled: worst column  1 cycles, tile uses 4096 bytes
```

Walking through it:

1. **`global_cost`** divides each address by 32 to find its sector, and counts distinct sectors. The share used is bytes wanted over bytes fetched.
2. **`shared_cost`** finds each word's bank (word number modulo 32) and returns the largest number of different words in any bank. That is the number of cycles the request needs.
3. **The `set(addresses)` in `shared_cost`** is the broadcast exception: the same word requested twice counts once.
4. **Global table.** The rows reproduce the cases above: 4 sectors when aligned, 5 when shifted by 3 words, 8 at stride 2, and 32 once the stride reaches 8 words (32 bytes).
5. **Shared table.** Stride 2 costs 2 cycles, stride 32 costs 32, and stride 33 costs 1. Stride 3 costs 1, because odd strides visit every bank once. Stride 0 is the broadcast.
6. **Three layouts.** Reading a column of a plain 32 by 32 tile is a 32-way conflict. Padding fixes it using 128 more bytes. The XOR swizzle fixes it in the original 4,096 bytes.

The two tables disagree about stride 32 and 33 in instructive ways. For global memory both are equally bad. For shared memory one is the worst case and the other is ideal.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Stage data in shared memory | Coalesced loads, data reused many times | Uses scarce shared memory, lowers occupancy |
| Larger tiles | Fewer trips to global memory per multiplication | More shared memory and registers per block |
| Padding | Simple, obviously correct | Wasted space, awkward sizes |
| Swizzling | No wasted space, works with hardware copies | Harder to read and debug |
| Layout chosen for the kernel (for example HND) | Contiguous reads for attention | Needs a transpose somewhere else in the model |
| Larger KV pages | More contiguous reads | More memory wasted in half-empty pages |

## Common confusions

- **"Coalescing and bank conflicts are the same thing."** They are rules for two different memories. One rewards closeness, the other rewards spread.
- **"Shared memory is shared between kernels or blocks."** It belongs to one block and vanishes when the block ends.
- **"A bank conflict is an error."** The result is correct. It only takes longer.
- **"Threads reading the same value conflict."** That is a broadcast and costs nothing extra.
- **"Coalescing needs the threads to read in order."** Any order inside the same sectors is equally good.
- **"Using shared memory is always faster."** It helps when data is reused or when it turns a strided load into a coalesced one. Copying data through it once for no reason only adds traffic.
- **"These are problems for whoever writes CUDA by hand."** Libraries have already solved them for standard shapes. They return when a model does something unusual, such as a new cache layout.

## Related concepts

- [CUDA execution model](cuda-execution-model.md): warps, blocks and occupancy.
- [Swizzling](swizzling.md): the XOR layout in full.
- [Asynchronous data movement](asynchronous-data-movement.md): hardware copies into shared memory.
- [Tiling for matrix multiplication](tiling-for-matrix-multiplication.md): why tiles are staged in shared memory.
- [Tensor core instructions](tensor-core-instructions.md): the consumers of those tiles.
- [Attention kernels in practice](attention-kernels-in-practice.md): these rules applied to attention.
- [Profiling and utilisation](profiling-and-utilisation.md): measuring all of this.
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): why memory traffic sets the speed.

## Sources

- NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) (version 13.5, read December 2026): coalescing rules, V100 measurements, the $AA^\top$ example
- NVIDIA, [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) (read December 2026): sectors, wavefronts, bank rules
- NVIDIA, [CUDA Programming Guide: Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (read December 2026)
- Harris (2013), [Using Shared Memory in CUDA C/C++](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)
- Zadouri et al. (2026), [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/html/2603.05451v1)
- Ye et al. (2025), [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/html/2501.01005)
- FlashInfer, [KV-Cache Layout in FlashInfer](https://docs.flashinfer.ai/tutorials/kv_layout.html) (read December 2026)
