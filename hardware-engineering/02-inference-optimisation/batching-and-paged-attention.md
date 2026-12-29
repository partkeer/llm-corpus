# Batching and PagedAttention

## In one sentence

A server runs many users' requests through the model together to make full use of the GPU, and PagedAttention is the memory scheme that lets it pack many requests' KV caches into GPU memory without waste.

## Why it matters

- One request at a time leaves the GPU mostly waiting on memory (see [the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)). Batching is the main lever for cost per token.
- Text generation is awkward to batch: requests arrive at random times and finish after different numbers of steps.
- The number of requests that fit in a batch is limited by KV cache memory, so how that memory is managed sets the throughput.

## Part 1: why batching helps

Each decode step must read every weight from GPU memory. With a batch:

- The weights are read once per step, for everyone.
- Each extra request adds a little arithmetic, which the GPU has spare capacity for.

So throughput (total tokens per second) rises almost for free until the GPU becomes compute-bound or runs out of memory.

## Part 2: three ways to form a batch

| Method | How it works | Problem |
|---|---|---|
| Static batching | Collect a fixed number of requests, run them all to completion | Short requests wait for the longest one. New arrivals wait for the whole batch. |
| Request-level dynamic batching | The batch size is chosen afresh each time, but only after the previous batch has completely finished | Same waiting problem once a batch has started |
| Continuous batching | Re-decide the batch after every single decode step | Needs flexible KV cache memory |

Definitions follow the [Anyscale write-up](https://www.anyscale.com/blog/continuous-batching-llm-inference). Naming is loose in practice: that article treats continuous batching, dynamic batching and iteration-level scheduling as closely related terms.

### The waiting problem, in a picture

Four slots, static batching. `#` is a decode step, `.` is a finished request holding its slot idle:

```
slot 1: ####......
slot 2: ##########
slot 3: ######....
slot 4: ##........
```

Of 40 slot-steps, 18 are idle, and nobody new can start until all ten steps are over.

### Continuous batching, step by step

This idea was introduced as **iteration-level scheduling** in [Orca (Yu et al., 2022)](https://www.usenix.org/system/files/osdi22-yu.pdf).

1. The scheduler picks a set of running requests.
2. The engine runs exactly one decode step for them.
3. Any request that produced its stop token is returned to its user immediately.
4. Freed slots are filled from the waiting queue.
5. Go to step 1.

```
slot 1: ####EEEEEE      (E, F, G = new requests admitted mid-flight)
slot 2: ##########
slot 3: ######FFFF
slot 4: ##GGGGGGGG
```

Reported effects:

- Orca: 36.9× the throughput of NVIDIA FasterTransformer at the same latency on a 175B model.
- Anyscale's benchmark: up to 23× over naive static batching when combined with vLLM's memory optimisations.

![Animation: four GPU slots under static batching and under continuous batching](../../animations/gifs/hardware-engineering/02-inference-optimisation/batching-static-vs-continuous.gif)

Animation: the four-slot example above, run both ways. With static batching, finished requests hold their slots idle for 18 of the 40 slot-steps while E, F and G wait. With continuous batching, each freed slot is refilled on the next step and no slot-step is idle. Source: [batching_and_paged_attention.py](../../animations/src/hardware-engineering/02-inference-optimisation/batching_and_paged_attention.py).

### A complication: mixed phases

A newly admitted request needs prefill (many tokens at once). Running requests need decode (one token each). These have different shapes.

Orca's answer is **selective batching**: batch the operations that do not care about sequence position, such as the feed-forward layers, across all tokens of all requests, and run attention separately per request.

## Part 3: the memory problem

Each request's KV cache grows by one token per step, and nobody knows in advance how long the reply will be.

The simple approach reserves one contiguous slab per request, sized for the maximum possible length. The [vLLM paper (Kwon et al., 2023)](https://arxiv.org/pdf/2309.06180) identifies two kinds of waste:

| Waste | Meaning |
|---|---|
| Internal fragmentation | Reserved space inside a slab that the request never uses, because it stopped early |
| External fragmentation | Gaps between slabs that are too small to hold another slab |

Their measurement: existing systems used only 20.4% to 38.2% of KV cache memory for real token data.

## Part 4: PagedAttention

The fix borrows an old operating-system idea, paging.

1. Split GPU memory for KV caches into small fixed-size **blocks**. Each holds the keys and values for a fixed number of tokens.
2. Give each request a **block table**: a list mapping its logical blocks (first, second, third...) to physical blocks, which can be anywhere.
3. Allocate a new physical block only when the request's last block is full.
4. When the request finishes, return its blocks to the free pool.
5. Rewrite the attention kernel to gather keys and values through the block table, since they are no longer contiguous.

Small example with blocks of 4 tokens:

| Request | Tokens so far | Logical blocks | Physical blocks |
|---|---|---|---|
| A | 10 | 0, 1, 2 | 7, 1, 3 |
| B | 5 | 0, 1 | 2, 5 |

Request A's only waste is the two empty places in its last block (physical block 3). Nothing else is reserved.

Results from the paper:

- 96.3% of KV cache memory holds real token data.
- 2 to 4× the throughput of FasterTransformer and Orca at the same latency.

### Sharing blocks: copy-on-write

Because blocks are reached through a table, two sequences can point at the same physical block.

1. Each physical block keeps a reference count: how many sequences use it.
2. Sequences with a common beginning share those blocks.
3. When one sequence needs to write into a shared block, the block is copied first and only that sequence's table is updated.

Memory saved in the paper's tests: 6.1% to 9.8% for parallel sampling (several replies to one prompt), and 37.6% to 55.2% for beam search. The same block structure is what makes [prefix caching](kv-caching.md) across requests possible.

![Animation: KV cache blocks handed out through block tables, then shared and copied on write](../../animations/gifs/hardware-engineering/02-inference-optimisation/paged-attention-block-table.gif)

Animation: three stages. First the old way: one slab per request, reserved at maximum length, where only 15 of the 32 token places are ever used. Then PagedAttention with the block tables from the example above, A in physical blocks 7, 1, 3 and B in blocks 2, 5. Finally a third request, C, with the same prompt as B. It shares B's blocks until it writes a token, at which point block 5 is copied to block 4 and only C's table changes. The slab size of 16 tokens and request C are added for illustration. Source: [batching_and_paged_attention.py](../../animations/src/hardware-engineering/02-inference-optimisation/batching_and_paged_attention.py).

## Throughput versus latency

Batching is a trade:

| Larger batch gives | At the cost of |
|---|---|
| More total tokens per second, lower cost | Slower individual steps once the GPU is compute-bound |
| Better use of memory bandwidth | More KV cache memory |

Two metrics are usually tracked: time to first token (dominated by queueing and prefill) and time per output token (dominated by decode step time).

## Common confusions

- **Batching does not change any request's output.** Each sequence is computed independently within the batch.
- **Continuous batching and PagedAttention are separate ideas.** One is about scheduling, the other about memory. vLLM uses both.
- **PagedAttention is not a new kind of attention.** The maths is the same. Only where the keys and values sit in memory changes.

## Related concepts

- [KV caching](kv-caching.md)
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [Decoding and sampling](../../theory/04-generation/decoding-and-sampling.md)
- [Prompt and prefix caching](prompt-and-prefix-caching.md): sharing blocks between requests with the same opening.
- [Serving engines compared](../05-serving-systems/serving-engines-compared.md): the engines built on these ideas, and how to measure them.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): moving prefill off the GPUs that decode.
- [Inference arithmetic](inference-arithmetic.md): the latency and throughput sums behind batching.
- [Attention kernels in practice](../03-gpu-kernels/attention-kernels-in-practice.md): how a kernel reads the paged cache.
- [Scheduling and service levels](../05-serving-systems/scheduling-and-service-levels.md): which requests join the batch, and in what order.
- [Inference economics](../05-serving-systems/inference-economics.md): what batch size is worth in money.

## Sources

- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/system/files/osdi22-yu.pdf) (Yu et al., OSDI 2022)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180) (Kwon et al., 2023)
- [How continuous batching enables 23x throughput in LLM inference](https://www.anyscale.com/blog/continuous-batching-llm-inference) (Anyscale, 2023)
