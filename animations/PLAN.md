# Animation plan

Last updated: 29 December 2026

This file lists the animations planned for the corpus, the note each one belongs to, and its status. It covers the hardware-engineering track first. The theory track will be planned once these are under way.

See [README.md](README.md) for how animations are built, rendered and embedded.

## How animations were chosen

An animation earns its place only when motion is the explanation. The test applied to every note:

- **Animate** when something unfolds in steps, when two methods run side by side, or when data moves between places. Examples: a cache filling up, requests joining a batch, chunks travelling round a ring.
- **Leave static** when the idea is a table, a ranking, a list of products, or a single labelled picture. Motion would add nothing and would distract.

By that test, 30 of the 49 hardware notes get at least one animation. The other 19 are listed at the end with the reason.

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

Progress: 18 of 34 done. Batches A (inference optimisation), B (GPU kernels) and C (fundamentals and training) are complete, which finishes tier 1. Batch D is complete too, which is the first half of tier 2.

Suggested build order: tier 1 in batches A to C below, then tier 2, then tier 3 only where it still seems worth it after seeing the first two tiers in place.

| Batch | Theme | Animations |
|---|---|---|
| A | Inference optimisation (done) | 1, 3, 4, 5, 6, 7, 8 |
| B | GPU kernels (done) | 9, 10, 11 |
| C | Fundamentals and training (done) | 2, 12 |
| D | Tier 2, kernels and fundamentals (done) | 13 to 18 |
| E | Tier 2, training and serving | 19 to 24 |
| F | Tier 3 | 25 to 34 |

---

## Tier 1: core mechanisms

### 1. KV caching: with and without the cache

- **Status**: Done
- **Note**: [KV caching](../hardware-engineering/02-inference-optimisation/kv-caching.md), after "How it works, step by step"
- **Id**: `kv-caching-with-vs-without`
- **Point to land**: without a cache every step redoes all earlier tokens; with one, each step processes a single token, and the output is identical.
- **Storyboard**:
  1. Two rows show the same prompt, "The cat sat". Under each token sits a K V box.
  2. Prefill: both rows process the three prompt tokens.
  3. Each decode step, the top row lights up every K V box again, while the bottom row lights up only the newest and keeps the rest green.
  4. A tally of squares counts tokens processed: 18 against 6.

### 2. The roofline: memory-bound against compute-bound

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

### 3. Static batching against continuous batching

- **Status**: Done
- **Note**: [Batching and PagedAttention](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md), after "Continuous batching, step by step"
- **Id**: `batching-static-vs-continuous`
- **Point to land**: with static batching, finished requests leave their slots idle until the longest one ends; continuous batching refills a slot on the very next step.
- **Storyboard**:
  1. Four GPU slots as rows, time running left to right, a queue of waiting requests on the left.
  2. Top half, static: requests A to D, needing 4, 10, 6 and 2 steps, start together. The short ones finish and their slots show red idle cells until the longest ends, while E, F and G wait.
  3. Bottom half, continuous: the same requests, but each time one finishes the next waiting request (G, then E, then F) moves into the free slot.
  4. A counter of idle slot-steps for each half: 18 of 40 against 0, as in the note.

### 4. PagedAttention: block tables and copy-on-write

- **Status**: Done
- **Note**: [Batching and PagedAttention](../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md), in "Part 4: PagedAttention", after "Sharing blocks: copy-on-write"
- **Id**: `paged-attention-block-table`
- **Point to land**: a request's cache looks contiguous to the model but is stored as fixed-size blocks scattered through GPU memory, handed out only when needed and shared where two requests have the same prefix.
- **Storyboard**:
  1. Eight physical blocks of 4 tokens. The old way reserves one 16-token slab per request: only 15 of 32 places hold tokens.
  2. Switch to blocks. Request A's logical blocks 0, 1, 2 map through its block table to physical blocks 7, 1, 3, and request B's to 2, 5, as in the note's table. Blocks are handed out one at a time as the requests grow.
  3. Request C arrives with the same prompt as B and points at B's blocks, which are marked as having 2 users.
  4. C writes a token. Shared block 5 is copied to block 4 first, and only C's table entry changes.

### 5. FlashAttention: tiles and the running softmax

- **Status**: Done
- **Note**: [FlashAttention](../hardware-engineering/02-inference-optimisation/flash-attention.md), after "The full algorithm"
- **Id**: `flash-attention-tiles`
- **Point to land**: the full table of attention scores is never written to main memory; it is computed a tile at a time in fast on-chip memory, with a running maximum and running sum that make the softmax come out exact.
- **Storyboard**:
  1. Standard method, left: the whole score table (drawn 6 by 6) is written to main memory, read back for the softmax, written again and read again. A traffic meter climbs to 40.3 GB, the paper's figure.
  2. FlashAttention, right: the table is shown only as a dashed outline. A 2 by 2 tile window moves across it.
  3. Each tile is computed in the box labelled on-chip memory, where the running maximum m and running sum ℓ update.
  4. The traffic meter for this method stops at 4.4 GB. Both methods end with the same output.

### 6. Quantisation: the grid and the outlier

- **Status**: Done
- **Note**: [Quantisation](../hardware-engineering/02-inference-optimisation/quantisation.md), after "The outlier problem"
- **Id**: `quantisation-grid-and-outlier`
- **Point to land**: quantising means snapping every weight to one of a few evenly spaced levels, and a single outlier stretches the grid so far that the ordinary weights collapse onto two or three levels.
- **Storyboard**:
  1. The note's five weights as dots on a number line. Fifteen tick marks (4 bits, symmetric, levels −7 to 7) appear across their range and each dot snaps to the nearest tick. A row below shows the stored integers: 2, −7, 0, 5, −3.
  2. The outlier 20.0 appears and the view zooms out. The fifteen ticks stretch to reach it (one step grows from 0.18 to 2.86), and all five weights now round to 0.
  3. The fix: the outlier is kept apart at 16 bits and the grid tightens again.
- **Note**: the note's code uses 8 bits. The animation uses 4 so that the levels can be drawn, and the embedded caption says so.

### 7. Speculative decoding: draft, verify, accept

- **Status**: Done
- **Note**: [Speculative decoding](../hardware-engineering/02-inference-optimisation/speculative-decoding.md), after "How it works, step by step"
- **Id**: `speculative-decoding-draft-verify`
- **Point to land**: the large model checks several drafted tokens in one parallel pass, keeps the run of correct ones, and supplies its own token at the first mismatch, so the text is the same but arrives in fewer large-model passes.
- **Storyboard**:
  1. A small draft model quickly emits four tokens, one after another.
  2. The large model checks all four at once: one wide pass, not four.
  3. Ticks appear on the first two tokens and a cross on the third. The third is replaced by the large model's own choice and the fourth is discarded.
  4. A counter: 3 tokens gained for 1 large-model pass. A second round has all four accepted plus a bonus token, giving 8 tokens for 2 passes.

### 8. Prefix caching: the chain of block hashes

- **Status**: Done
- **Note**: [Prompt and prefix caching](../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md), after "Method 1: a chain of block hashes (vLLM)"
- **Id**: `prefix-caching-hash-chain`
- **Point to land**: each block's name depends on every token before it, so a shared beginning is found instantly and one changed token near the start invalidates everything after it.
- **Storyboard**:
  1. Prompt A (12-token system prompt plus a 5-token question, blocks of 4) is cut into blocks. Each block's hash is drawn as a name tag with an arrow from the previous block's tag. The tags show the real hashes from the note's code.
  2. Prompt B arrives with the same system prompt. Its first three hashes match (green) and 12 of 17 tokens are reused.
  3. Prompt C changes one token in the first block. Every hash changes (red) and nothing is reused.
  4. Caption: put what changes at the end of the prompt.

### 9. Bank conflicts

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

### 10. Swizzling with XOR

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

### 11. Tiling a matrix multiplication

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

### 12. Ring all-reduce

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
| 13 | `async-load-pipeline` | [Asynchronous data movement](../hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md), after "Step 2: copies that do not block" | Loading the next tile while multiplying the current one removes the idle gaps | The note's toy model for three tiles, as two timelines. One buffer: load and multiply alternate, the tensor cores are idle half the time, done at 6. Two buffers: each load overlaps the previous multiply, done at 4 |
| 14 | `float-spacing` | [Number formats](../hardware-engineering/01-compute-fundamentals/number-formats.md), after "Spacing and rounding" | Floats have the same number of values in every power-of-two interval, so gaps double as numbers grow; integers are evenly spaced | A float with 2 fraction bits from 1 to 16: four values per interval, gaps 0.25, 0.5, 1, 2. An integer line below for contrast. Two values are rounded, and the larger one is off by four times as much. The whole range fits on screen, so there is no camera pan |
| 15 | `operator-fusion-trips` | [Graph compilation and operator fusion](../hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md), after "Elementwise chains" | Fusion removes the trips to memory between operations | A chain of three operations, shorter than the note's seven. Eager: three kernels, six trips, two temporaries in memory. Fused: one kernel, two trips. A trip counter for each lane |
| 16 | `cuda-hierarchy-zoom` | [CUDA execution model](../hardware-engineering/03-gpu-kernels/cuda-execution-model.md), after "The hierarchy at a glance" | Grid, block, warp and thread are nested, and each maps to a piece of hardware | Four panels side by side, each an enlargement of one piece of the last: grid, thread block, warp, thread. All four stay on screen in place of a camera zoom, so the nesting can be read at a glance. The hardware each level maps to is written under it in blue |
| 17 | `coalescing-transactions` | [Shared memory, bank conflicts and coalescing](../hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md), in "Rule 1", after "The cases" | Neighbouring addresses merge into a few memory transactions; scattered ones each pay for a whole transaction | One warp reads with strides 1, 2 and 8 into a memory of 32 sectors. Used values turn green and fetched but unused values red. A table collects sectors and share used: 4 and 100%, 8 and 50%, 32 and 12.5%. Second scene in the bank-conflicts source file |
| 18 | `fsdp-gather-use-free` | [Data parallelism and FSDP](../hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md), in "Part 3", after "How it works, step by step" | Each GPU stores a shard of every layer and holds a full layer only while using it | Four GPUs and four layers. Layer 1 is gathered, computed and freed slowly with captions, layers 2 to 4 quickly. A memory bar per GPU rests at 25% and marks a peak of 50%, the shards plus one full layer |

### Still planned

| # | Id | Note and section | Point to land | Storyboard in brief |
|---|---|---|---|---|
| 19 | `pipeline-bubble` | [Tensor, pipeline and expert parallelism](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md), after "The bubble" | Stages wait at the start and end of every step; more microbatches shrink the waiting share | A grid of stages against time. Microbatches flow forward along a diagonal, then backward. Idle cells are shaded. The microbatch count rises and the shaded share falls, matching the formula in the note |
| 20 | `activation-checkpointing-sawtooth` | [Activation checkpointing and gradient accumulation](../hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md), in "Part 1", after "How it works, step by step" | Keeping only some activations and recomputing the rest trades memory for time | Forward through twelve layers. Plain: every activation is stored and a memory bar climbs steadily. Checkpointed: every fourth is kept; on the way back each segment is recomputed and freed, giving a sawtooth and a recompute counter |
| 21 | `prefill-decode-interference` | [Disaggregated prefill and decode](../hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md), after "The problem: interference" | A long prompt arriving on a shared GPU stalls every stream that is mid-answer | Three decode streams emit tokens on a steady beat. A long prefill arrives and the beat pauses. Second half: prefill runs on another GPU, the KV cache is shipped across, and the beat never breaks |
| 22 | `queueing-knee` | [Scheduling and service levels](../hardware-engineering/05-serving-systems/scheduling-and-service-levels.md), after "Load and waiting" | Waiting time grows slowly, then explodes as utilisation nears 100% | Requests arrive at a server with a visible queue. Utilisation steps from 50% to 95%. The queue lengthens sharply while a dot traces the waiting-time curve beside it |
| 23 | `ecmp-collisions` | [Cluster networking](../hardware-engineering/06-hardware-landscape/cluster-networking.md), after "Why AI traffic breaks it" | Hashing spreads many small flows evenly, but a few huge flows often land on the same link | Many thin flows hash onto four uplinks and balance. Then four thick flows: two land on one link, which turns red, while another link sits empty |
| 24 | `decode-crossover-batch` | [Inference arithmetic](../hardware-engineering/02-inference-optimisation/inference-arithmetic.md), after "The crossover batch size" | At small batch a decode step costs the time to read the weights, so extra sequences are nearly free until arithmetic catches up | Two bars per step: read the weights (fixed) and do the arithmetic (grows with batch). Step time is the taller bar. The batch counts up until the bars meet, with tokens per second shown rising |

---

## Tier 3: optional

| # | Id | Note and section | Point to land |
|---|---|---|---|
| 25 | `matmul-shape-decides` | [Matrix multiplication on accelerators](../hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md), after "Shape decides the bottleneck" | Matrix times vector uses each weight once per read; matrix times matrix reuses it for every column |
| 26 | `memory-sweep-per-token` | [Memory technology](../hardware-engineering/01-compute-fundamentals/memory-technology.md), after "The numbers in code" | One token needs one sweep over the weights, so tokens per second is bandwidth divided by model size |
| 27 | `loss-scaling-underflow` | [Mixed precision training](../hardware-engineering/04-training-systems/mixed-precision-training.md), after "Problem 1: small gradients become zero" | A small gradient falls below the smallest 16-bit value and becomes zero; scaling first keeps it alive |
| 28 | `sparsity-patterns` | [Pruning and sparsity](../hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md), in "When sparsity pays off", after "The compromise: 2 of 4" | The same number of zeros helps only when arranged so the hardware can skip them |
| 29 | `tensor-core-fragments` | [Tensor core instructions](../hardware-engineering/03-gpu-kernels/tensor-core-instructions.md), after "Fragments: who holds what" | Each of the 32 threads holds a fixed slice of each small matrix, and the warp multiplies jointly |
| 30 | `threadblock-swizzle-order` | [Swizzling](../hardware-engineering/03-gpu-kernels/swizzling.md), in "Meaning 2", after "The fix" | Changing the order in which blocks are processed keeps recently used tiles in cache |
| 31 | `lora-multiplexing` | [Multi-tenant serving](../hardware-engineering/05-serving-systems/multi-tenant-serving.md), after "The fix: keep the adapter separate" | One shared multiply by the base weights, then a small private correction per request |
| 32 | `young-daly-interval` | [Checkpointing and fault tolerance](../hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md), after "The Young/Daly rule" | Saving too often wastes time saving; too rarely wastes time redoing lost work |
| 33 | `tensor-parallel-split` | [Tensor, pipeline and expert parallelism](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md), in "Part 1", after "How it works, step by step". Also linked from [Multi-GPU inference](../hardware-engineering/05-serving-systems/multi-gpu-inference.md) | A layer's matrices are cut across GPUs and the partial results are summed |
| 34 | `rdma-kernel-bypass` | [Interconnects](../hardware-engineering/01-compute-fundamentals/interconnects.md), after "RDMA: skipping the operating system" | The ordinary path copies data through the operating system; RDMA writes straight into the other machine's memory |

---

## Notes with no animation planned

These are better served by the tables, worked numbers and code they already have.

| Note | Reason |
|---|---|
| [CPU inference](../hardware-engineering/01-compute-fundamentals/cpu-inference.md) | The memory ceiling is the same idea as animations 2 and 26 |
| [Other accelerators](../hardware-engineering/01-compute-fundamentals/other-accelerators.md) | A comparison of products; a table is the right form |
| [Power and datacentre constraints](../hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) | Arithmetic on fixed quantities; nothing moves |
| [KV cache compression and tiering](../hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) | The bit-reduction idea is shown by animation 6; tiering is a simple ladder |
| [Model routing and cascades](../hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) | A two-branch flow chart; a still picture is enough |
| [Cost of constrained decoding](../hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) | The masking idea belongs with the theory note on structured output, to be planned with that track |
| [Kernel languages](../hardware-engineering/03-gpu-kernels/kernel-languages.md) | A comparison of code, best read as code |
| [Attention kernels in practice](../hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) | Builds on animations 4 and 5; link to those |
| [Profiling and utilisation](../hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) | About reading tool output; screenshots would serve better than animation |
| [Training memory accounting](../hardware-engineering/04-training-systems/training-memory-accounting.md) | A stacked total; a static bar is enough |
| [Data loading and storage](../hardware-engineering/04-training-systems/data-loading-and-storage.md) | A straightforward pipeline with little to reveal through motion |
| [Model file formats and loading](../hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) | File layouts are static diagrams |
| [Inference economics](../hardware-engineering/05-serving-systems/inference-economics.md) | Cost arithmetic and tables |
| [Multi-GPU inference](../hardware-engineering/05-serving-systems/multi-gpu-inference.md) | Reuses animation 33 by link |
| [On-device inference](../hardware-engineering/05-serving-systems/on-device-inference.md) | Budget arithmetic and tables |
| [Serving engines compared](../hardware-engineering/05-serving-systems/serving-engines-compared.md) | A comparison of products |
| [NVIDIA GPU generations](../hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) | A timeline of specifications; a static chart is better |
| [Memory roadmap](../hardware-engineering/06-hardware-landscape/memory-roadmap.md) | A roadmap table |
| [Inference-specialised chips](../hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) | A comparison of designs |

If any of these turns out to need one after all, add it to tier 3.

## Quality checks before an animation is marked done

1. Every number and label matches the note's worked example.
2. Frames have been looked at: text is readable at 800 pixels wide and nothing is clipped at the edges.
3. The first and last frames are identical, so the loop is seamless.
4. The loop is 12 to 25 seconds and the GIF is under 2 MB.
5. The note links to the GIF with alt text and a caption, and the caption links to the source file.

## Theory track

Not yet planned. Likely first candidates, to be confirmed when that plan is written: self-attention (queries meeting keys), the causal mask, rotary position encoding as rotation, byte-pair encoding merges, sampling with temperature and top-p, backpropagation through the residual stream, and LoRA's low-rank update.
