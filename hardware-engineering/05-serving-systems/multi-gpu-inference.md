# Multi-GPU inference

## In one sentence

When a model or its working memory does not fit on one GPU, it is split across several, and the way it is split (within layers, between layers, or as independent copies) decides how much time is spent computing and how much is spent passing intermediate results between chips.

## Why it matters

- **Large models do not fit.** A 70-billion-parameter model at 16 bits is about 141 GB. An 80 GB GPU cannot hold it.
- **Fitting is not enough.** Serving needs room for the [KV cache](../02-inference-optimisation/kv-caching.md) as well. A model that just fits leaves almost nothing for users' conversations.
- **Splitting is not free.** GPUs that share one model must exchange activations many times per token. On slow links this exchange can cost more than the computation.
- **The best split differs by stage.** Reading a prompt and generating a reply stress the system differently, so one layout is rarely best for both.

## Three ways to use more than one GPU

| Approach | What is split | Communication | Main purpose |
|---|---|---|---|
| Replicas (data parallelism) | Nothing. Each GPU holds a full copy | None between GPUs | More throughput |
| Tensor parallelism | Each weight matrix, across GPUs | Twice per layer | Fit a large model; lower latency |
| Pipeline parallelism | The stack of layers, into consecutive stages | Once per stage boundary | Fit a very large model across servers |

![Diagram: the same batch of four examples and four-layer model, drawn four times and shared between two GPUs. Data parallelism splits the examples, tensor parallelism halves every matrix, pipeline parallelism gives each GPU two layers, and expert parallelism gives each GPU two of the four experts in every layer.](../../visuals/diagrams/hardware-engineering/04-training-systems/four-ways-to-split.svg)

Diagram: the table's three ways are the first three columns. A replica has the whole model and serves its own requests. Tensor parallelism halves every matrix, and pipeline parallelism gives each GPU some of the layers. The cut is yellow. The last column is for mixture-of-experts models. The "once per step" at the bottom is for training: when serving, replicas do not talk to each other at all. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

The [vLLM documentation](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) (read December 2026) gives a decision ladder:

1. **Fits on one GPU**: do not distribute. Run it on that GPU.
2. **Too big for one GPU, fits on one server**: use tensor parallelism across that server's GPUs.
3. **Too big for one server**: combine tensor parallelism within each server with pipeline parallelism between servers.

The first rung matters most. If a model fits on one GPU with enough room for the cache, more GPUs should be used as replicas behind a router (see [Scheduling and service levels](scheduling-and-service-levels.md)). Replicas scale throughput linearly and have no communication cost.

The mechanics of tensor and pipeline parallelism are explained step by step, from the training side, in [Tensor, pipeline and expert parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md). This note covers what changes for serving. That note also has an animation of a [feed-forward block cut between two GPUs](../../visuals/gifs/hardware-engineering/04-training-systems/tensor-parallel-split.gif).

## Tensor parallelism for serving

### The mechanism in brief

Each large weight matrix is cut into $n$ pieces, one per GPU. As the [vLLM blog on distributed inference](https://vllm.ai/blog/2025-02-17-distributed-inference) (2025) describes it:

- **Column parallelism** splits a matrix along its columns. Each GPU computes part of the output; the parts are concatenated. Used for projections that widen.
- **Row parallelism** splits along rows. Each GPU computes a partial sum; the partial sums are added with an **all-reduce**. Used for projections that narrow.

Pairing a column-parallel layer with a row-parallel layer means only one all-reduce is needed per pair. A transformer layer has two such pairs: attention and the feed-forward block. So each layer costs two all-reduces, and each one moves a full set of activations: one vector of width $d_{\text{model}}$ for every token being processed.

An all-reduce is a collective operation: every GPU contributes a tensor and every GPU ends up with the sum. See [Collective communication](../04-training-systems/collective-communication.md).

One practical constraint from the vLLM documentation: the number of attention heads must be divisible by the tensor-parallel size, since heads are dealt out whole. A model with 32 heads cannot be split across 3 GPUs.

### What it buys: memory first

The weights are divided, so each GPU holds $1/n$ of them. Everything left over is cache space.

The effect is strongly non-linear. Going from 2 to 4 GPUs does not double the cache; it can multiply it many times, because with 2 GPUs nearly all memory went to weights. The worked example below shows a 70B model going from about 21,000 tokens of cache on two 80 GB GPUs to about 472,000 on four.

![Diagram: four groups of 80 GB columns, one column per GPU. On one GPU the 141 GB of weights reach far above the top. On two GPUs the weights and a reserved slice fill almost everything and leave 6.8 GB, or 20,752 tokens of cache. On four GPUs 154.8 GB is free, for 472,412 tokens. On eight, 450.8 GB, for 1,375,732 tokens.](../../visuals/diagrams/hardware-engineering/05-serving-systems/room-for-cache.svg)

Diagram: each column is one GPU of the worked example, drawn to scale. The weights (blue) are always 141 GB, cut into more pieces. After a 6 GB allowance on each GPU, the rest is room for the cache (yellow), totalled above each group. It grows most where the model only just fits: 23 times from two GPUs to four, but about 3 times from four to eight (my arithmetic). Source: [multi_gpu_inference_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/multi_gpu_inference_diagrams.py).

The vLLM blog reports the same effect measured: moving from one GPU to two gave 13.9 times more KV-cache blocks and 3.9 times more token throughput. The post does not name the model or hardware, so treat this as an illustration of the shape, not a general figure.

More cache means larger batches, and larger batches are what make decode efficient (see [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md)).

### What it buys: latency

Decode is limited by how fast weights can be read from memory (see [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md)). With $n$ GPUs, each reads $1/n$ of the weights per step, all at the same time. So the compute part of a step shrinks by about $n$.

This is the one layout that lowers the time per token for a single request. Replicas and pipelines do not.

### What it costs: communication

The activations are not divided. [Su et al. (2025)](https://arxiv.org/html/2503.06433v1), in the Seesaw paper, put it this way: "while model weights are partitioned, activations in tensor parallelism remain fully replicated across GPUs, leading to a constant activation size regardless of the degree of tensor parallelism."

So as GPUs are added:

- Compute per GPU falls as $1/n$.
- The amount of data all-reduced stays the same.
- All-reduce gets slower with more participants.

Communication's share of the time therefore rises with $n$. The paper measures this on LLaMA2-13B across 8 GPUs and finds the effect worst in prefill.

Why prefill is worse:

| | Decode step | Prefill |
|---|---|---|
| Tokens processed at once | One per request in the batch | The whole prompt |
| Activation data per all-reduce | Small (tens of vectors) | Large (thousands of vectors) |
| Compute per token | High: whole model read from memory for few tokens | Low: the same read is shared by thousands of tokens |
| Communication relative to compute | Small | Large |

Communication volume grows in step with the number of tokens. Decode's compute cost barely changes with batch size, while prefill's compute is efficient per token. So prefill has the worst ratio.

### The link matters

The vLLM documentation states it plainly: "On GPUs without NVLink, frequent tensor parallel collectives can be expensive."

[Interconnects](../01-compute-fundamentals/interconnects.md) gives the figures used across this corpus: about 450 GB/s in one direction for NVLink on an H100, against about 63 GB/s for PCIe 5.0 x16. That factor of seven goes straight into every all-reduce.

![Diagram: two plots of the share of each step spent communicating, against 2, 4 and 8 GPUs. Over NVLink, decode takes 2, 5 and 11% and prefill 8, 20 and 36%. Over PCIe, decode takes 11, 27 and 47% and prefill 37, 64 and 80%. Only prefill over PCIe crosses the line at one half.](../../visuals/diagrams/hardware-engineering/05-serving-systems/link-share.svg)

Diagram: the same work over a fast link and a slow one, from the worked example below. Above the yellow line, the GPUs spend more time passing results round than computing. Prefill gets there on PCIe with four GPUs. The step does still get shorter with each GPU added, but by less and less on the slow link. These are ideal link speeds, so real shares are higher. Source: [multi_gpu_inference_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/multi_gpu_inference_diagrams.py).

This is why tensor parallelism is normally confined to one server, or one rack built as a single NVLink domain. Between ordinary servers the link is Ethernet or InfiniBand, slower again, and a different layout is used.

## Pipeline parallelism for serving

The stack of layers is cut into consecutive stages. Stage 1 holds the first group of layers, stage 2 the next, and so on. Activations cross a boundary once per stage, not twice per layer.

According to the vLLM blog:

- Communication overhead is lower than tensor parallelism "since data transfer occurs once per pipeline stage".
- It "does not inherently decrease inference latency as tensor parallelism does". A token still passes through every layer in sequence.
- It is the tool for models too large for one server, with stages placed on different servers.

The vLLM documentation adds that stages may have different numbers of layers, so pipeline parallelism also works when the GPU count does not divide the head count.

The cost shows up in decode. To keep every stage busy, the batch is divided into micro-batches that follow each other through the pipeline. The Seesaw paper notes that a pipeline of depth $p$ then needs $p$ times more forward passes for the same batch, and each pass re-reads the stage's weights from memory. Since decode is memory-bound, that repeated reading is exactly the expensive part.

So the two layouts have opposite weaknesses:

| Stage | Tensor parallelism | Pipeline parallelism |
|---|---|---|
| Prefill | Heavy all-reduce traffic | Good: little communication, compute is efficient |
| Decode | Good: weights read once per step, in parallel | Repeated weight reads across micro-batches |

## Beyond one fixed layout

### Switching layout between stages

Seesaw's idea is **re-sharding**: use a pipeline-heavy layout for prefill and a tensor-heavy layout for decode, moving weights between the two arrangements. To avoid switching constantly, it buffers finished prefill results (KV caches) in host memory and switches only when the buffer is full.

It reports up to 1.78 times (1.36 times on average) the throughput of vLLM. Two cautions: these are the authors' measurements, and the design targets throughput-oriented work such as offline batch jobs, since buffering delays first tokens.

An alternative is to give the two stages separate machines altogether; see [Disaggregated prefill and decode](disaggregated-prefill-and-decode.md).

### Choosing how to cut the matrices

[Pope et al. (2022)](https://arxiv.org/pdf/2211.05102), working with Google's TPUs, analyse the layouts more finely:

- **1D weight-stationary.** Each matrix is cut along one axis. This is ordinary tensor parallelism. Communication time per layer is proportional to the activation size and does not shrink as chips are added.
- **2D weight-stationary.** Each matrix is cut along both axes. Communication time then falls in proportion to $1/\sqrt{n_{\text{chips}}}$.
- **Weight-gathered.** For very large batches, the activations outweigh the weights. It becomes cheaper to keep activations where they are and send the weights round instead.

Their rule: weight-stationary layouts for small batches (decode), weight-gathered for large batches (prefill or bulk scoring). With PaLM 540B on 64 TPU v4 chips they report 29 ms per generated token at low batch size (with 8-bit weights), and 76% model FLOPs utilisation for large-batch input processing.

Mainstream GPU engines implement the 1D layout. The finer layouts matter most at dozens of chips per model.

### Splitting the sequence

**Context parallelism** divides the tokens instead of the weights: with $N$ GPUs, each holds $1/N$ of the sequence, and attention exchanges queries, keys or values between them. It suits very long prefills.

A recent paper, [Lightning Context Parallel](https://arxiv.org/html/2612.04363) (2026), reports that its kernels cut transformer forward-pass latency by 4 to 17% on LLM prefill when integrated into serving engines, with larger gains on video and image models. This is a new, author-reported result.

### Expert placement

For [mixture-of-experts](../../theory/02-architecture/mixture-of-experts.md) models, experts can be placed on different GPUs so that tokens travel to their experts. This is covered with the training layouts in [Tensor, pipeline and expert parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md).

## A worked example

The code is a planning calculation, not a simulation. It takes a 70B-class model (80 layers, width 8,192, 8 key-value heads of size 128) and asks two things for 2, 4 and 8 GPUs: how much memory is left for cache, and how communication compares with compute in each stage.

```python
# Back-of-envelope planner for tensor-parallel serving of a 70B-class model.
# All hardware figures are round assumptions; the point is the relative sizes.
GB = 1e9
LAYERS, D_MODEL, KV_HEADS, HEAD_DIM = 80, 8192, 8, 128
PARAMS = 70.6e9
BYTES = 2                                   # 16-bit weights, activations and cache
GPU_MEM = 80 * GB                           # per GPU
RESERVED = 6 * GB                           # activations, runtime (assumed)
MEM_BW = 3.35e12                            # bytes/s a GPU can read from its own memory
PEAK_OPS = 990e12                           # arithmetic operations per second per GPU
LINKS = {"NVLink": 450e9, "PCIe": 63e9}     # bytes/s in one direction (idealised)
ALLREDUCES_PER_LAYER = 2                    # one after attention, one after the MLP

weights = PARAMS * BYTES
kv_per_token = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES
print(f"weights {weights / GB:.0f} GB, KV cache {kv_per_token / 1024:.0f} KiB per token of context")

print("\nMemory: what is left for the KV cache")
print(f"{'GPUs':>4}{'weights/GPU':>13}{'free total':>12}{'cache tokens':>14}")
for n in (1, 2, 4, 8):
    per_gpu = weights / n
    free = n * (GPU_MEM - RESERVED - per_gpu)
    if free <= 0:
        print(f"{n:>4}{per_gpu / GB:>10.1f} GB{'does not fit':>26}")
        continue
    print(f"{n:>4}{per_gpu / GB:>10.1f} GB{free / GB:>9.1f} GB{free / kv_per_token:>14,.0f}")

def allreduce_seconds(payload_bytes, n, link_bw):
    """Ring all-reduce: each GPU sends 2(n-1)/n of the payload. Bandwidth term only."""
    return 2 * (n - 1) / n * payload_bytes / link_bw

def step(tokens, n, memory_bound):
    """Return (compute seconds, bytes all-reduced) for one forward pass over `tokens` tokens."""
    if memory_bound:                        # decode: every weight is read once per step
        compute = (weights / n) / MEM_BW
    else:                                   # prefill: limited by arithmetic
        compute = 2 * PARAMS * tokens / (n * PEAK_OPS)
    payload = LAYERS * ALLREDUCES_PER_LAYER * tokens * D_MODEL * BYTES
    return compute, payload

for label, tokens, bound in (("Decode step, 64 requests in the batch", 64, True),
                             ("Prefill of one 4,096-token prompt", 4096, False)):
    print(f"\n{label}")
    print(f"{'GPUs':>4}{'compute':>11}{'all-reduced':>13}{'NVLink':>10}{'share':>7}{'PCIe':>10}{'share':>7}")
    for n in (2, 4, 8):
        compute, payload = step(tokens, n, bound)
        cells = ""
        for bw in LINKS.values():
            comm = allreduce_seconds(payload, n, bw)
            cells += f"{comm * 1e3:>7.1f} ms{comm / (comm + compute):>7.0%}"
        print(f"{n:>4}{compute * 1e3:>8.1f} ms{payload / GB:>10.2f} GB{cells}")
```

Output:

```text
weights 141 GB, KV cache 320 KiB per token of context

Memory: what is left for the KV cache
GPUs  weights/GPU  free total  cache tokens
   1     141.2 GB              does not fit
   2      70.6 GB      6.8 GB        20,752
   4      35.3 GB    154.8 GB       472,412
   8      17.6 GB    450.8 GB     1,375,732

Decode step, 64 requests in the batch
GPUs    compute  all-reduced    NVLink  share      PCIe  share
   2    21.1 ms      0.17 GB    0.4 ms     2%    2.7 ms    11%
   4    10.5 ms      0.17 GB    0.6 ms     5%    4.0 ms    27%
   8     5.3 ms      0.17 GB    0.7 ms    11%    4.7 ms    47%

Prefill of one 4,096-token prompt
GPUs    compute  all-reduced    NVLink  share      PCIe  share
   2   292.1 ms     10.74 GB   23.9 ms     8%  170.4 ms    37%
   4   146.0 ms     10.74 GB   35.8 ms    20%  255.7 ms    64%
   8    73.0 ms     10.74 GB   41.8 ms    36%  298.3 ms    80%
```

Walking through it:

1. **The constants describe the model and hardware.** Weights come to 141 GB. Each token of context needs 320 KiB of KV cache: keys and values, for 80 layers, 8 heads of 128 numbers, 2 bytes each.
2. **The memory table divides the weights by the GPU count.** What remains on each GPU, after a 6 GB allowance, is summed across GPUs.
3. **One GPU cannot hold it. Two can, barely.** Two GPUs leave 6.8 GB: about 21,000 tokens of cache in total, a handful of conversations.
4. **Four GPUs leave 154.8 GB.** That is 23 times the cache of two GPUs for twice the hardware (my arithmetic). This is the non-linear effect described above.
5. **`step` estimates compute time.** For decode it is the time to read one GPU's share of the weights at 3.35 TB/s. For prefill it is the arithmetic (2 operations per parameter per token) divided across GPUs at their peak rate. Both are optimistic bounds.
6. **`payload` counts bytes all-reduced.** Two all-reduces per layer, each carrying one 8,192-wide vector per token. It does not depend on the GPU count.
7. **`allreduce_seconds` applies the ring formula.** Each GPU sends $2(n-1)/n$ of the payload. Only bandwidth is counted; per-message delays and software overhead are left out, so real figures are higher.
8. **Decode on NVLink is nearly free.** At 4 GPUs, 0.6 ms of communication against 10.5 ms of compute.
9. **Decode on PCIe is noticeable.** At 8 GPUs the communication share reaches 47%. Compute keeps halving while the data to move does not.
10. **Prefill is where it hurts.** One 4,096-token prompt all-reduces 10.74 GB. On PCIe at 4 GPUs, communication (256 ms) exceeds compute (146 ms). On NVLink it is 20% of the total.
11. **The pattern matches the measurements.** Communication share rises with the GPU count and is worst in prefill, as the Seesaw paper observes. The absolute numbers here are idealised.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Replicas | Linear throughput; no communication; simple failure handling | Model must fit on one GPU; no latency gain |
| Tensor parallelism | Fits large models; large cache; lower time per token | Two all-reduces per layer; needs fast links; head count must divide |
| Pipeline parallelism | Fits very large models across servers; light communication | No latency gain; repeated weight reads in decode |
| Higher tensor-parallel degree | More cache, faster decode | Communication share grows; one failed GPU stops all of them |
| Re-sharding between stages | Best layout for each stage | Switching overhead; delays first tokens |
| Quantising to fit fewer GPUs | Fewer GPUs, less communication | Possible quality loss (see [Quantisation](../02-inference-optimisation/quantisation.md)) |

A point on reliability: GPUs in a tensor-parallel group form one unit. If one fails, the whole group stops. Eight GPUs as eight replicas lose one-eighth of capacity to a single failure; as one tensor-parallel group they lose all of it.

## Common confusions

**"More GPUs per model means proportionally more throughput."** Sometimes more than proportional (when cache was the limit), sometimes much less (when communication dominates). It depends on memory headroom and the link.

**"Tensor parallelism and replicas are alternatives for the same job."** Replicas add capacity for a model that already fits. Tensor parallelism makes a model fit and speeds each step. If the model fits comfortably, prefer replicas.

**"Pipeline parallelism makes generation faster."** It makes a model fit. Each token still passes through every layer in turn.

**"Communication cost is the same in prefill and decode."** The all-reduced volume scales with the number of tokens in the pass. A long prefill moves far more data than a decode step.

**"The GPUs split the activations as well as the weights."** In standard tensor parallelism the activations entering each layer are replicated on every GPU. Only the weights are divided.

**"Any multi-GPU server will do."** Without a fast GPU-to-GPU link, tensor parallelism can spend more time communicating than computing.

## Related concepts

- [Tensor, pipeline and expert parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md): the mechanics, with a runnable check that the split gives the same answer.
- [Collective communication](../04-training-systems/collective-communication.md): all-reduce and its ring cost.
- [Interconnects](../01-compute-fundamentals/interconnects.md): NVLink, PCIe and network links.
- [Cluster networking](../06-hardware-landscape/cluster-networking.md): links between servers and racks.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): why decode is memory-bound and prefill compute-bound.
- [KV caching](../02-inference-optimisation/kv-caching.md): what the freed memory is used for.
- [Disaggregated prefill and decode](disaggregated-prefill-and-decode.md): separate machines for the two stages.
- [Serving engines compared](serving-engines-compared.md): which engines support which layouts.
- [Scheduling and service levels](scheduling-and-service-levels.md): routing across replicas.

## Sources

- vLLM, [Parallelism and scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) (read December 2026)
- vLLM (2025), [Distributed Inference with vLLM](https://vllm.ai/blog/2025-02-17-distributed-inference)
- Su et al. (2025), [Seesaw: High-throughput LLM Inference via Model Re-sharding](https://arxiv.org/html/2503.06433v1)
- Pope et al. (2022), [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102)
- Aryan et al. (2026), [Lightning Context Parallel](https://arxiv.org/html/2612.04363)
