# Animation plan: hardware-engineering track

Last updated: 29 December 2026

This file lists the animations for the hardware-engineering track, the note each one belongs to, and its status. The theory track has its own plan in [PLAN-theory.md](PLAN-theory.md).

See [README.md](README.md) for how animations are built, rendered and embedded. Still pictures for both tracks are listed in [PLAN-diagrams.md](PLAN-diagrams.md).

## How animations were chosen

An animation earns its place only when motion is the explanation. The test applied to every note:

- **Animate** when something unfolds in steps, when two methods run side by side, or when data moves between places. Examples: a cache filling up, requests joining a batch, chunks travelling round a ring.
- **Leave static** when the idea is a table, a ranking, a list of products, or a single labelled picture. Motion would add nothing and would distract.

By that test, 30 of the 49 hardware notes get at least one animation. The other 19 are listed at the end with the reason.

Numbering: hardware animations are numbered H1 to H34 and theory animations T1 to T38, so a number always says which track it belongs to.

## Status key

- **Done**: rendered, checked and embedded in the note.
- **Planned**: not yet made.

## Summary

| Tier | What it holds | Animations | Notes covered |
|---|---|---|---|
| 1 | Core mechanisms that are hard to follow without motion | 12 | 11 |
| 2 | Strong second-wave candidates | 12 | 12 |
| 3 | Useful but optional | 10 | 10 |
| Total | | 34 | 30 (three notes appear in two tiers) |

Progress: 34 of 34 done. Batches A (inference optimisation), B (GPU kernels) and C (fundamentals and training) finished tier 1, batches D and E finished tier 2, and batch F finished tier 3. Every animation planned for the hardware-engineering track is built and embedded.

Coverage by folder:

| Folder | Notes | Notes with an animation | Animations |
|---|---|---|---|
| 01 Compute fundamentals | 8 | 5 | H2, H14, H25, H26, H34 |
| 02 Inference optimisation | 12 | 9 | H1, H3, H4, H5, H6, H7, H8, H15, H24, H28 |
| 03 GPU kernels | 9 | 6 | H9, H10, H11, H13, H16, H17, H29, H30 |
| 04 Training systems | 8 | 6 | H12, H18, H19, H20, H27, H32, H33 |
| 05 Serving systems | 8 | 3 | H21, H22, H31 |
| 06 Hardware landscape | 4 | 1 | H23 |

Build order followed: tier 1 in batches A to C below, then tier 2 in batches D and E, then tier 3 in batch F.

| Batch | Theme | Animations |
|---|---|---|
| A | Inference optimisation (done) | H1, H3, H4, H5, H6, H7, H8 |
| B | GPU kernels (done) | H9, H10, H11 |
| C | Fundamentals and training (done) | H2, H12 |
| D | Tier 2, kernels and fundamentals (done) | H13 to H18 |
| E | Tier 2, training and serving (done) | H19 to H24 |
| F | Tier 3 (done) | H25 to H34 |

---

## Tier 1: core mechanisms

### H1. KV caching: with and without the cache

- **Status**: Done
- **Note**: [KV caching](../hardware-engineering/02-inference-optimisation/kv-caching.md), after "How it works, step by step"
- **Id**: `kv-caching-with-vs-without`
- **Point to land**: without a cache every step redoes all earlier tokens; with one, each step processes a single token, and the output is identical.
- **Storyboard**:
  1. Two rows show the same prompt, "The cat sat". Under each token sits a K V box.
  2. Prefill: both rows process the three prompt tokens.
  3. Each decode step, the top row lights up every K V box again, while the bottom row lights up only the newest and keeps the rest green.
  4. A tally of squares counts tokens processed: 18 against 6.

### H2. The roofline: memory-bound against compute-bound

- **Status**: Done
- **Note**: [GPU architecture and the roofline model](../hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md), in "Part 2: the roofline model", after "Two examples"
- **Id**: `roofline-sliding-dot`
- **Point to land**: below the knee of the roof, speed is set by bytes moved, not by arithmetic; batching moves a workload to the right along the slope.
- **Storyboard**:
  1. The axes for one H100, both logarithmic: arithmetic intensity (operations per byte) across, trillion operations per second up.
  2. The sloped line set by memory bandwidth (3.35 TB/s) is drawn, then the flat roof set by peak arithmetic (989 trillion operations per second). The knee is marked at 295 operations per byte, with "memory-bound" to its left and "compute-bound" to its right.
  3. A dot for one decode step at batch 1 sits at the bottom of the slope. A panel shows the batch size and two bars: memory bandwidth in use (100%) and arithmetic in use (0.3%). A dashed line marks the idle arithmetic between the dot and the roof.
  4. The batch size counts up to 295. The dot climbs the slope to the knee and the arithmetic bar fills.
  5. A second dot labelled "prefill" appears on the flat roof at 1,000 operations per byte.
- **Note**: intensity is taken as equal to the batch size, the note's rough rule. The prefill dot appears at the end, not from the start, so that each beat introduces one thing.

### H3. Static batching against continuous batching

- **Status**: Done
- **Note**: [Batching and PagedAttention](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md), after "Continuous batching, step by step"
- **Id**: `batching-static-vs-continuous`
- **Point to land**: with static batching, finished requests leave their slots idle until the longest one ends; continuous batching refills a slot on the very next step.
- **Storyboard**:
  1. Four GPU slots as rows, time running left to right, a queue of waiting requests on the left.
  2. Top half, static: requests A to D, needing 4, 10, 6 and 2 steps, start together. The short ones finish and their slots show red idle cells until the longest ends, while E, F and G wait.
  3. Bottom half, continuous: the same requests, but each time one finishes the next waiting request (G, then E, then F) moves into the free slot.
  4. A counter of idle slot-steps for each half: 18 of 40 against 0, as in the note.

### H4. PagedAttention: block tables and copy-on-write

- **Status**: Done
- **Note**: [Batching and PagedAttention](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md), in "Part 4: PagedAttention", after "Sharing blocks: copy-on-write"
- **Id**: `paged-attention-block-table`
- **Point to land**: a request's cache looks contiguous to the model but is stored as fixed-size blocks scattered through GPU memory, handed out only when needed and shared where two requests have the same prefix.
- **Storyboard**:
  1. Eight physical blocks of 4 tokens. The old way reserves one 16-token slab per request: only 15 of 32 places hold tokens.
  2. Switch to blocks. Request A's logical blocks 0, 1, 2 map through its block table to physical blocks 7, 1, 3, and request B's to 2, 5, as in the note's table. Blocks are handed out one at a time as the requests grow.
  3. Request C arrives with the same prompt as B and points at B's blocks, which are marked as having 2 users.
  4. C writes a token. Shared block 5 is copied to block 4 first, and only C's table entry changes.

### H5. FlashAttention: tiles and the running softmax

- **Status**: Done
- **Note**: [FlashAttention](../hardware-engineering/02-inference-optimisation/flash-attention.md), after "The full algorithm"
- **Id**: `flash-attention-tiles`
- **Point to land**: the full table of attention scores is never written to main memory; it is computed a tile at a time in fast on-chip memory, with a running maximum and running sum that make the softmax come out exact.
- **Storyboard**:
  1. Standard method, left: the whole score table (drawn 6 by 6) is written to main memory, read back for the softmax, written again and read again. A traffic meter climbs to 40.3 GB, the paper's figure.
  2. FlashAttention, right: the table is shown only as a dashed outline. A 2 by 2 tile window moves across it.
  3. Each tile is computed in the box labelled on-chip memory, where the running maximum m and running sum ℓ update.
  4. The traffic meter for this method stops at 4.4 GB. Both methods end with the same output.

### H6. Quantisation: the grid and the outlier

- **Status**: Done
- **Note**: [Quantisation](../hardware-engineering/02-inference-optimisation/quantisation.md), after "The outlier problem"
- **Id**: `quantisation-grid-and-outlier`
- **Point to land**: quantising means snapping every weight to one of a few evenly spaced levels, and a single outlier stretches the grid so far that the ordinary weights collapse onto two or three levels.
- **Storyboard**:
  1. The note's five weights as dots on a number line. Fifteen tick marks (4 bits, symmetric, levels −7 to 7) appear across their range and each dot snaps to the nearest tick. A row below shows the stored integers: 2, −7, 0, 5, −3.
  2. The outlier 20.0 appears and the view zooms out. The fifteen ticks stretch to reach it (one step grows from 0.18 to 2.86), and all five weights now round to 0.
  3. The fix: the outlier is kept apart at 16 bits and the grid tightens again.
- **Note**: the note's code uses 8 bits. The animation uses 4 so that the levels can be drawn, and the embedded caption says so.

### H7. Speculative decoding: draft, verify, accept

- **Status**: Done
- **Note**: [Speculative decoding](../hardware-engineering/02-inference-optimisation/speculative-decoding.md), after "How it works, step by step"
- **Id**: `speculative-decoding-draft-verify`
- **Point to land**: the large model checks several drafted tokens in one parallel pass, keeps the run of correct ones, and supplies its own token at the first mismatch, so the text is the same but arrives in fewer large-model passes.
- **Storyboard**:
  1. A small draft model quickly emits four tokens, one after another.
  2. The large model checks all four at once: one wide pass, not four.
  3. Ticks appear on the first two tokens and a cross on the third. The third is replaced by the large model's own choice and the fourth is discarded.
  4. A counter: 3 tokens gained for 1 large-model pass. A second round has all four accepted plus a bonus token, giving 8 tokens for 2 passes.

### H8. Prefix caching: the chain of block hashes

- **Status**: Done
- **Note**: [Prompt and prefix caching](../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md), after "Method 1: a chain of block hashes (vLLM)"
- **Id**: `prefix-caching-hash-chain`
- **Point to land**: each block's name depends on every token before it, so a shared beginning is found instantly and one changed token near the start invalidates everything after it.
- **Storyboard**:
  1. Prompt A (12-token system prompt plus a 5-token question, blocks of 4) is cut into blocks. Each block's hash is drawn as a name tag with an arrow from the previous block's tag. The tags show the real hashes from the note's code.
  2. Prompt B arrives with the same system prompt. Its first three hashes match (green) and 12 of 17 tokens are reused.
  3. Prompt C changes one token in the first block. Every hash changes (red) and nothing is reused.
  4. Caption: put what changes at the end of the prompt.

### H9. Bank conflicts

- **Status**: Done
- **Note**: [Shared memory, bank conflicts and coalescing](../hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md), in "Rule 2: bank conflicts in shared memory", after "The stride rule"
- **Id**: `bank-conflicts-stride`
- **Point to land**: shared memory is 32 lanes that each serve one word per cycle; a warp whose addresses spread over the lanes is served at once, and one whose addresses pile onto one lane queues.
- **Storyboard**:
  1. One warp as a row of 32 requests along the top, and the 32 banks as a row of tills along the bottom. A small table on the right collects stride against cycles.
  2. Stride 1: the 32 requests fall into 32 different tills. One cycle.
  3. Stride 2: pairs share a till, and the second of each pair turns red while it waits. Two cycles.
  4. Stride 32: every request lands on bank 0 as a tower of 32. The queue drains over 32 cycles while the other 31 tills sit empty.
- **Note**: the memory itself is not drawn as a grid of words, since a column of 32 rows would not fit. The formula "bank = (t × stride) mod 32" is shown instead.

### H10. Swizzling with XOR

- **Status**: Done
- **Note**: [Swizzling](../hardware-engineering/03-gpu-kernels/swizzling.md), in "Meaning 1", after "The fix: shift each row by a different amount, using XOR"
- **Id**: `swizzle-xor-rows`
- **Point to land**: rearranging each row by XOR with its row number spreads a column read across all the banks, while every row stays a simple reordering of itself.
- **Storyboard**:
  1. An 8 by 8 tile of sectors, each cell showing its logical sector number. Bank groups (0–3 up to 28–31) are marked along the top.
  2. Read logical sector 3 from all eight rows: the eight highlighted cells sit under banks 12–15. A row of tallies below reads 8 under that group, and the cycle count is 8.
  3. Each row reorders itself by "sector XOR row", one row at a time. The binary sum for each row is shown as it moves, matching the table in the note.
  4. Read sector 3 again: the highlighted cells now sit under eight different bank groups. Every tally reads 1, and the cycle count goes from 8 to 1.
  5. Closing caption: same data, same space, only the order changed.
- **Note**: only sector 3 is coloured, so that it can be followed by eye. The planned sweep showing contiguous row writes was dropped, because it did not read clearly without narration.

### H11. Tiling a matrix multiplication

- **Status**: Done
- **Note**: [Tiling for matrix multiplication](../hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md), after "Three levels of tile"
- **Id**: `matmul-tiling-levels`
- **Point to land**: a tile brought from slow memory is reused many times from fast memory before it is thrown away, and the same idea repeats at three sizes.
- **Storyboard**:
  1. Matrices A (128 by 64), B (64 by 128) and C (128 by 128), the sizes of the note's simulation. One 64 by 64 tile of C is chosen. The matching strip of A and strip of B light up.
  2. A thin tile of A and a thin tile of B step along K together, 8 steps of 8. Each step, the C tile fills a little more.
  3. Two counters run: values loaded from main memory (8,192 at the end) and multiply-adds done (262,144). The ratio, 32 per value loaded, is shown against 0.5 for the naive kernel.
  4. The C tile is enlarged to the right and subdivided twice: block tile (64 by 64) to warp tile (32 by 32) to instruction tile (16 by 8), each labelled with the memory move it stands for.
- **Note**: the warp tile size is illustrative. The instruction tile is the output shape of `m16n8k16`. The enlargement is drawn beside the matrices, not as a camera zoom.

### H12. Ring all-reduce

- **Status**: Done
- **Note**: [Collective communication](../hardware-engineering/04-training-systems/collective-communication.md), after "The ring algorithm, step by step"
- **Id**: `ring-all-reduce`
- **Point to land**: every GPU ends up with the full sum after 2(n − 1) steps, and in every step every link carries exactly one chunk, so no link is idle or overloaded.
- **Storyboard**:
  1. Four GPUs in a ring, each holding a gradient cut into four chunks. Each chunk has four small squares, one per GPU, and a filled square means that GPU's gradient is included.
  2. Reduce-scatter: for three steps, each GPU passes one chunk to its neighbour, which adds it to its own. After three steps each GPU holds one fully summed chunk, shown in green.
  3. All-gather: for three more steps, the finished chunks travel round the ring until every GPU has all four.
  4. A step counter and six progress marks reach 6 = 2 × (4 − 1).
- **Note**: the plan called for one colour per GPU. The squares are used instead, so that green keeps its meaning of "finished" and no colour is used only as a category.

---

## Tier 2: strong candidates

### Done (batch D)

| # | Id | Note and section | Point to land | As built |
|---|---|---|---|---|
| H13 | `async-load-pipeline` | [Asynchronous data movement](../hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md), after "Step 2: copies that do not block" | Loading the next tile while multiplying the current one removes the idle gaps | The note's toy model for three tiles, as two timelines. One buffer: load and multiply alternate, the tensor cores are idle half the time, done at 6. Two buffers: each load overlaps the previous multiply, done at 4 |
| H14 | `float-spacing` | [Number formats](../hardware-engineering/01-compute-fundamentals/number-formats.md), after "Spacing and rounding" | Floats have the same number of values in every power-of-two interval, so gaps double as numbers grow; integers are evenly spaced | A float with 2 fraction bits from 1 to 16: four values per interval, gaps 0.25, 0.5, 1, 2. An integer line below for contrast. Two values are rounded, and the larger one is off by four times as much. The whole range fits on screen, so there is no camera pan |
| H15 | `operator-fusion-trips` | [Graph compilation and operator fusion](../hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md), after "Elementwise chains" | Fusion removes the trips to memory between operations | A chain of three operations, shorter than the note's seven. Eager: three kernels, six trips, two temporaries in memory. Fused: one kernel, two trips. A trip counter for each lane |
| H16 | `cuda-hierarchy-zoom` | [CUDA execution model](../hardware-engineering/03-gpu-kernels/cuda-execution-model.md), after "The hierarchy at a glance" | Grid, block, warp and thread are nested, and each maps to a piece of hardware | Four panels side by side, each an enlargement of one piece of the last: grid, thread block, warp, thread. All four stay on screen in place of a camera zoom, so the nesting can be read at a glance. The hardware each level maps to is written under it in blue |
| H17 | `coalescing-transactions` | [Shared memory, bank conflicts and coalescing](../hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md), in "Rule 1", after "The cases" | Neighbouring addresses merge into a few memory transactions; scattered ones each pay for a whole transaction | One warp reads with strides 1, 2 and 8 into a memory of 32 sectors. Used values turn green and fetched but unused values red. A table collects sectors and share used: 4 and 100%, 8 and 50%, 32 and 12.5%. Second scene in the bank-conflicts source file |
| H18 | `fsdp-gather-use-free` | [Data parallelism and FSDP](../hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md), in "Part 3", after "How it works, step by step" | Each GPU stores a shard of every layer and holds a full layer only while using it | Four GPUs and four layers. Layer 1 is gathered, computed and freed slowly with captions, layers 2 to 4 quickly. A memory bar per GPU rests at 25% and marks a peak of 50%, the shards plus one full layer |

### Done (batch E)

| # | Id | Note and section | Point to land | As built |
|---|---|---|---|---|
| H19 | `pipeline-bubble` | [Tensor, pipeline and expert parallelism](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md), after "The bubble" | Stages wait at the start and end of every step; more micro-batches shrink the waiting share | One step on a line of 4 GPUs, drawn three times at the same width with 4, 8 and 16 micro-batches. Forward cells are blue, backward cells violet, waiting cells dark red. The bubble reads 75%, 37.5% and 18.75%, and the last caption states the formula |
| H20 | `activation-checkpointing-sawtooth` | [Activation checkpointing and gradient accumulation](../hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md), in "Part 1", after "How it works, step by step" | Keeping only some activations and recomputing the rest trades memory for time | Two lanes of 12 layers, each with a row of held inputs and a plot of tensors held over time. Storing everything peaks at 12 in 24 steps. A checkpoint every fourth layer gives a sawtooth that peaks at 6 in 33 steps, with a counter of extra layer runs that reaches 9. The counting follows the note's snippet |
| H21 | `prefill-decode-interference` | [Disaggregated prefill and decode](../hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md), after "The problem: interference" | A long prompt arriving on a shared GPU stalls every stream that is mid-answer | Two timelines of the same 600 ms, using the note's example with three of the users shown. One GPU: a 4,000-token prompt arrives at 150 ms and all three streams freeze for 200 ms. Two GPUs: the streams never pause, an arrow shows the KV cache being sent across, and the new user's tokens start after it lands |
| H22 | `queueing-knee` | [Scheduling and service levels](../hardware-engineering/05-serving-systems/scheduling-and-service-levels.md), after "Load and waiting" | Waiting time grows slowly, then explodes as utilisation nears 100% | One server with a load gauge and the work waiting ahead of a new request drawn as squares. The load steps through 50%, 80%, 90% and 95%, giving waits of 1, 4, 9 and 19 service times. A dot traces the curve load / (1 - load) beside it. The 80% step was added so the curve has a point between the note's figures |
| H23 | `ecmp-collisions` | [Cluster networking](../hardware-engineering/06-hardware-landscape/cluster-networking.md), after "Why AI traffic breaks it" | Hashing spreads many small flows evenly, but a few huge flows often land on the same link | One switch with four uplinks of 400 Gb/s. 32 flows of 25 Gb/s travel through the switch and fill the links to 56%, 44%, 50% and 50%. Then four flows of 400 Gb/s: links 1 and 3 reach 100%, link 2 takes two flows and shows 200% in red, and link 4 stays idle. The assignments are a fixed, illustrative draw |
| H24 | `decode-crossover-batch` | [Inference arithmetic](../hardware-engineering/02-inference-optimisation/inference-arithmetic.md), after "The crossover batch size" | At small batch a decode step costs the time to read the weights, so extra sequences are nearly free until arithmetic catches up | Two bars for one decode step of an 8-billion-parameter model on an H100, weights alone: reading the weights (fixed at 4.8 ms) and the arithmetic (0.016 ms per sequence). The batch sweeps from 1 to 295, where the bars meet, and on to 590. A panel shows step time, total tokens per second (rising to about 62,000, then flat) and tokens per second per user (209, then falling to 105). Cache reads are left out, which the embed text says |

---

## Tier 3: optional

### Done (batch F)

| # | Id | Note and section | Point to land | As built |
|---|---|---|---|---|
| H25 | `matmul-shape-decides` | [Matrix multiplication on accelerators](../hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md), after "Shape decides the bottleneck" | Matrix times vector uses each weight once per read; matrix times matrix reuses it for every column | The same 6 by 6 weight matrix used with 1 token (decode) and 8 tokens (prefill). A frame sweeps the rows as they are read, and each weight is marked ×1 or ×8. Readouts: 36 weights read on both sides, 36 against 288 multiplications, 1 against 8 uses per weight read |
| H26 | `memory-sweep-per-token` | [Memory technology](../hardware-engineering/01-compute-fundamentals/memory-technology.md), after "The numbers in code" | One token needs one sweep over the weights, so tokens per second is bandwidth divided by model size | Three lanes: desktop DDR5 (90 GB/s), Apple M5 Max (614) and NVIDIA H100 (3,350). A 16 GB bar fills once per token and a clock runs to 180 ms, shown 50 times slower. Tokens made: 1, 6 and 37. The divisions 90 / 16, 614 / 16 and 3,350 / 16 give 6, 38 and 209 tokens per second |
| H27 | `loss-scaling-underflow` | [Mixed precision training](../hardware-engineering/04-training-systems/mixed-precision-training.md), after "Problem 1: small gradients become zero" | A small gradient falls below the smallest 16-bit value and becomes zero; scaling first keeps it alive | A line of values by size from 10^-10 to 10^6. A 32-bit band that is all green and a 16-bit band with a red zone at each end. A gradient of 0.00000002 drops into the left red zone and becomes 0. Multiplied by 1,024 it lands in the green zone, and dividing by 1,024 afterwards recovers it |
| H28 | `sparsity-patterns` | [Pruning and sparsity](../hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md), in "When sparsity pays off", after "The compromise: 2 of 4" | The same number of zeros helps only when arranged so the hardware can skip them | Three 8 by 8 matrices lose 32 weights each: scattered, 2 in every 4, and whole columns. The survivors are then packed to the left. Scattered gives ragged rows (red), 2 in every 4 gives a regular half-width block, and whole columns give a smaller dense matrix (both green) |
| H29 | `tensor-core-fragments` | [Tensor core instructions](../hardware-engineering/03-gpu-kernels/tensor-core-instructions.md), after "Fragments: who holds what" | Each of the 32 threads holds a fixed slice of each small matrix, and the warp multiplies jointly | `mma.m16n8k16` with A, B and C as grids and the 32 threads as a strip. Threads 0 to 3 are stepped slowly, the rest quickly, each lighting up its 8, 4 and 4 elements until everything is covered once. Then thread 5 alone: its 4 results need rows 1 and 9 of A, 32 values, and it holds 8 |
| H30 | `threadblock-swizzle-order` | [Swizzling](../hardware-engineering/03-gpu-kernels/swizzling.md), in "Meaning 2", after "The fix" | Changing the order in which blocks are processed keeps recently used tiles in cache | Two panels, row by row and grouped 3 by 3, each with A to the left of the output tiles and B above. For the first nine tiles a newly loaded strip fills blue and adds 9 to a counter, and a reused strip flashes green. Totals 90 and 54, as in the note. Second scene in the swizzling source file |
| H31 | `lora-multiplexing` | [Multi-tenant serving](../hardware-engineering/05-serving-systems/multi-tenant-serving.md), after "The fix: keep the adapter separate" | One shared multiply by the base weights, then a small private correction per request | Three requests in one batch, a large box for the base weights, and a small A and B box per request. The batch passes through the base weights together, then each request through its own adapter, and the two parts are added at a plus sign into three answers |
| H32 | `young-daly-interval` | [Checkpointing and fault tolerance](../hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md), after "The Young/Daly rule" | Saving too often wastes time saving; too rarely wastes time redoing lost work | The note's example: failures about every 108 minutes, 1 minute to save. Left: two hours saved every 3, 15 and 60 minutes with a failure at minute 86, giving 29 + 2, 7 + 6 and 1 + 25 minutes lost. Right: the two cost curves and their sum, with dots at 35%, the best point (14.7 minutes, 13.6%) and 29% |
| H33 | `tensor-parallel-split` | [Tensor, pipeline and expert parallelism](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md), in "Part 1", after "How it works, step by step". Also linked from [Multi-GPU inference](../hardware-engineering/05-serving-systems/multi-gpu-inference.md) | A layer's matrices are cut across GPUs and the partial results are summed | The block act(X A) B on one GPU along the top. A is cut by columns and B by rows, and the halves fly down into a lane for each GPU. A dot runs through each lane to a partial output, and one all-reduce adds the two into the same Y. Second scene in the tensor-pipeline source file. Linked from the multi-GPU inference note |
| H34 | `rdma-kernel-bypass` | [Interconnects](../hardware-engineering/01-compute-fundamentals/interconnects.md), after "RDMA: skipping the operating system" | The ordinary path copies data through the operating system; RDMA writes straight into the other machine's memory | Two servers drawn as application memory, operating system and network card. A red route for TCP passes through both operating systems and is counted as 2 copies. A green route for RDMA goes from memory to card to card to memory, past both operating systems, and is counted as 0 copies |

---

## Notes with no animation planned

These are better served by the tables, worked numbers and code they already have. Each of them also has [at least one diagram](PLAN-diagrams.md#what-the-notes-without-an-animation-get).

| Note | Reason |
|---|---|
| [CPU inference](../hardware-engineering/01-compute-fundamentals/cpu-inference.md) | The memory ceiling is the same idea as H2 and H26 |
| [Other accelerators](../hardware-engineering/01-compute-fundamentals/other-accelerators.md) | A comparison of products; a table is the right form |
| [Power and datacentre constraints](../hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) | Arithmetic on fixed quantities; nothing moves |
| [KV cache compression and tiering](../hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) | The bit-reduction idea is shown by H6; tiering is a simple ladder |
| [Model routing and cascades](../hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) | A two-branch flow chart; a still picture is enough |
| [Cost of constrained decoding](../hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) | The masking idea belongs with the theory note on structured output; it is T10 in the theory plan |
| [Kernel languages](../hardware-engineering/03-gpu-kernels/kernel-languages.md) | A comparison of code, best read as code |
| [Attention kernels in practice](../hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) | Builds on H4 and H5; link to those |
| [Profiling and utilisation](../hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) | About reading tool output; screenshots would serve better than animation |
| [Training memory accounting](../hardware-engineering/04-training-systems/training-memory-accounting.md) | A stacked total; a static bar is enough |
| [Data loading and storage](../hardware-engineering/04-training-systems/data-loading-and-storage.md) | A straightforward pipeline with little to reveal through motion |
| [Model file formats and loading](../hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) | File layouts are static diagrams |
| [Inference economics](../hardware-engineering/05-serving-systems/inference-economics.md) | Cost arithmetic and tables |
| [Multi-GPU inference](../hardware-engineering/05-serving-systems/multi-gpu-inference.md) | Reuses H33 by link |
| [On-device inference](../hardware-engineering/05-serving-systems/on-device-inference.md) | Budget arithmetic and tables |
| [Serving engines compared](../hardware-engineering/05-serving-systems/serving-engines-compared.md) | A comparison of products |
| [NVIDIA GPU generations](../hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) | A timeline of specifications; a static chart is better |
| [Memory roadmap](../hardware-engineering/06-hardware-landscape/memory-roadmap.md) | A roadmap table |
| [Inference-specialised chips](../hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) | A comparison of designs |

If any of these turns out to need one after all, add it to tier 3.

## Links between the two tracks

The theory track is planned in [PLAN-theory.md](PLAN-theory.md): 38 animations across 36 of the 53 theory notes, in three tiers, numbered T1 to T38. All 38 are built.

Where a hardware animation and a theory animation show two sides of one idea, each note's caption links to the other. The full table is in [PLAN-theory.md](PLAN-theory.md#links-between-the-two-tracks). The hardware animations it involves:

| Hardware animation | Theory animation |
|---|---|
| H1 `kv-caching-with-vs-without` | T8 `generation-loop-append`, T16 `mask-full-vs-causal` |
| H5 `flash-attention-tiles` | T4 `self-attention-score-mask-blend` |
| H7 `speculative-decoding-draft-verify` | T8 `generation-loop-append` |
| H31 `lora-multiplexing` | T7 `lora-low-rank-update` |

The constrained-decoding mask that this plan deferred is T10 there.

## File map

Every animation is also listed in [manifest.json](manifest.json) under the same number. Paths in the last two columns are relative to this folder. A note with two animations has both scenes in one source file.

| # | Note | Source file | GIF |
|---|---|---|---|
| H1 | [kv-caching.md](../hardware-engineering/02-inference-optimisation/kv-caching.md) | `src/hardware-engineering/02-inference-optimisation/kv_caching.py` | `gifs/hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif` |
| H2 | [gpu-architecture-and-roofline.md](../hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) | `src/hardware-engineering/01-compute-fundamentals/gpu_architecture_and_roofline.py` | `gifs/hardware-engineering/01-compute-fundamentals/roofline-sliding-dot.gif` |
| H3 | [batching-and-paged-attention.md](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) | `src/hardware-engineering/02-inference-optimisation/batching_and_paged_attention.py` | `gifs/hardware-engineering/02-inference-optimisation/batching-static-vs-continuous.gif` |
| H4 | [batching-and-paged-attention.md](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) | `src/hardware-engineering/02-inference-optimisation/batching_and_paged_attention.py` | `gifs/hardware-engineering/02-inference-optimisation/paged-attention-block-table.gif` |
| H5 | [flash-attention.md](../hardware-engineering/02-inference-optimisation/flash-attention.md) | `src/hardware-engineering/02-inference-optimisation/flash_attention.py` | `gifs/hardware-engineering/02-inference-optimisation/flash-attention-tiles.gif` |
| H6 | [quantisation.md](../hardware-engineering/02-inference-optimisation/quantisation.md) | `src/hardware-engineering/02-inference-optimisation/quantisation.py` | `gifs/hardware-engineering/02-inference-optimisation/quantisation-grid-and-outlier.gif` |
| H7 | [speculative-decoding.md](../hardware-engineering/02-inference-optimisation/speculative-decoding.md) | `src/hardware-engineering/02-inference-optimisation/speculative_decoding.py` | `gifs/hardware-engineering/02-inference-optimisation/speculative-decoding-draft-verify.gif` |
| H8 | [prompt-and-prefix-caching.md](../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) | `src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching.py` | `gifs/hardware-engineering/02-inference-optimisation/prefix-caching-hash-chain.gif` |
| H9 | [shared-memory-bank-conflicts-and-coalescing.md](../hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) | `src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing.py` | `gifs/hardware-engineering/03-gpu-kernels/bank-conflicts-stride.gif` |
| H10 | [swizzling.md](../hardware-engineering/03-gpu-kernels/swizzling.md) | `src/hardware-engineering/03-gpu-kernels/swizzling.py` | `gifs/hardware-engineering/03-gpu-kernels/swizzle-xor-rows.gif` |
| H11 | [tiling-for-matrix-multiplication.md](../hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) | `src/hardware-engineering/03-gpu-kernels/tiling_for_matrix_multiplication.py` | `gifs/hardware-engineering/03-gpu-kernels/matmul-tiling-levels.gif` |
| H12 | [collective-communication.md](../hardware-engineering/04-training-systems/collective-communication.md) | `src/hardware-engineering/04-training-systems/collective_communication.py` | `gifs/hardware-engineering/04-training-systems/ring-all-reduce.gif` |
| H13 | [asynchronous-data-movement.md](../hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) | `src/hardware-engineering/03-gpu-kernels/asynchronous_data_movement.py` | `gifs/hardware-engineering/03-gpu-kernels/async-load-pipeline.gif` |
| H14 | [number-formats.md](../hardware-engineering/01-compute-fundamentals/number-formats.md) | `src/hardware-engineering/01-compute-fundamentals/number_formats.py` | `gifs/hardware-engineering/01-compute-fundamentals/float-spacing.gif` |
| H15 | [graph-compilation-and-operator-fusion.md](../hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) | `src/hardware-engineering/02-inference-optimisation/graph_compilation_and_operator_fusion.py` | `gifs/hardware-engineering/02-inference-optimisation/operator-fusion-trips.gif` |
| H16 | [cuda-execution-model.md](../hardware-engineering/03-gpu-kernels/cuda-execution-model.md) | `src/hardware-engineering/03-gpu-kernels/cuda_execution_model.py` | `gifs/hardware-engineering/03-gpu-kernels/cuda-hierarchy-zoom.gif` |
| H17 | [shared-memory-bank-conflicts-and-coalescing.md](../hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) | `src/hardware-engineering/03-gpu-kernels/shared_memory_bank_conflicts_and_coalescing.py` | `gifs/hardware-engineering/03-gpu-kernels/coalescing-transactions.gif` |
| H18 | [data-parallelism-and-fsdp.md](../hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) | `src/hardware-engineering/04-training-systems/data_parallelism_and_fsdp.py` | `gifs/hardware-engineering/04-training-systems/fsdp-gather-use-free.gif` |
| H19 | [tensor-pipeline-and-expert-parallelism.md](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) | `src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism.py` | `gifs/hardware-engineering/04-training-systems/pipeline-bubble.gif` |
| H20 | [activation-checkpointing-and-gradient-accumulation.md](../hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) | `src/hardware-engineering/04-training-systems/activation_checkpointing_and_gradient_accumulation.py` | `gifs/hardware-engineering/04-training-systems/activation-checkpointing-sawtooth.gif` |
| H21 | [disaggregated-prefill-and-decode.md](../hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) | `src/hardware-engineering/05-serving-systems/disaggregated_prefill_and_decode.py` | `gifs/hardware-engineering/05-serving-systems/prefill-decode-interference.gif` |
| H22 | [scheduling-and-service-levels.md](../hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) | `src/hardware-engineering/05-serving-systems/scheduling_and_service_levels.py` | `gifs/hardware-engineering/05-serving-systems/queueing-knee.gif` |
| H23 | [cluster-networking.md](../hardware-engineering/06-hardware-landscape/cluster-networking.md) | `src/hardware-engineering/06-hardware-landscape/cluster_networking.py` | `gifs/hardware-engineering/06-hardware-landscape/ecmp-collisions.gif` |
| H24 | [inference-arithmetic.md](../hardware-engineering/02-inference-optimisation/inference-arithmetic.md) | `src/hardware-engineering/02-inference-optimisation/inference_arithmetic.py` | `gifs/hardware-engineering/02-inference-optimisation/decode-crossover-batch.gif` |
| H25 | [matrix-multiplication-on-accelerators.md](../hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) | `src/hardware-engineering/01-compute-fundamentals/matrix_multiplication_on_accelerators.py` | `gifs/hardware-engineering/01-compute-fundamentals/matmul-shape-decides.gif` |
| H26 | [memory-technology.md](../hardware-engineering/01-compute-fundamentals/memory-technology.md) | `src/hardware-engineering/01-compute-fundamentals/memory_technology.py` | `gifs/hardware-engineering/01-compute-fundamentals/memory-sweep-per-token.gif` |
| H27 | [mixed-precision-training.md](../hardware-engineering/04-training-systems/mixed-precision-training.md) | `src/hardware-engineering/04-training-systems/mixed_precision_training.py` | `gifs/hardware-engineering/04-training-systems/loss-scaling-underflow.gif` |
| H28 | [pruning-and-sparsity.md](../hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) | `src/hardware-engineering/02-inference-optimisation/pruning_and_sparsity.py` | `gifs/hardware-engineering/02-inference-optimisation/sparsity-patterns.gif` |
| H29 | [tensor-core-instructions.md](../hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) | `src/hardware-engineering/03-gpu-kernels/tensor_core_instructions.py` | `gifs/hardware-engineering/03-gpu-kernels/tensor-core-fragments.gif` |
| H30 | [swizzling.md](../hardware-engineering/03-gpu-kernels/swizzling.md) | `src/hardware-engineering/03-gpu-kernels/swizzling.py` | `gifs/hardware-engineering/03-gpu-kernels/threadblock-swizzle-order.gif` |
| H31 | [multi-tenant-serving.md](../hardware-engineering/05-serving-systems/multi-tenant-serving.md) | `src/hardware-engineering/05-serving-systems/multi_tenant_serving.py` | `gifs/hardware-engineering/05-serving-systems/lora-multiplexing.gif` |
| H32 | [checkpointing-and-fault-tolerance.md](../hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) | `src/hardware-engineering/04-training-systems/checkpointing_and_fault_tolerance.py` | `gifs/hardware-engineering/04-training-systems/young-daly-interval.gif` |
| H33 | [tensor-pipeline-and-expert-parallelism.md](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) | `src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism.py` | `gifs/hardware-engineering/04-training-systems/tensor-parallel-split.gif` |
| H34 | [interconnects.md](../hardware-engineering/01-compute-fundamentals/interconnects.md) | `src/hardware-engineering/01-compute-fundamentals/interconnects.py` | `gifs/hardware-engineering/01-compute-fundamentals/rdma-kernel-bypass.gif` |

## Quality checks before an animation is marked done

1. Every number and label matches the note's worked example.
2. Frames have been looked at: text is readable at 800 pixels wide and nothing is clipped at the edges.
3. The first and last frames are identical, so the loop is seamless.
4. The loop is 12 to 25 seconds and the GIF is under 2 MB.
5. The note links to the GIF with alt text and a caption, and the caption links to the source file.
