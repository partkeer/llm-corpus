# Multi-tenant serving

## In one sentence

Multi-tenant serving means many customers, fine-tuned variants or whole models sharing the same GPUs, which saves a great deal of hardware but requires deliberate work to stop one tenant slowing down, crowding out, or learning about another.

## Why it matters

- **Most tenants are idle most of the time.** A GPU reserved for one small customer sits unused for hours. Sharing turns that idle time into capacity for someone else.
- **Fine-tuning creates thousands of near-identical models.** Each customer's variant differs from the base by a fraction of a per cent of its weights. Storing and serving them as separate models wastes almost all of the memory.
- **Organisations run many models.** A chat model, a code model, an embedding model and a vision model rarely all need a full GPU at once.
- **Sharing creates risk.** Performance interference and information leaks both come from shared resources, and both have been demonstrated on real systems.

## Three kinds of sharing

"Tenant" covers several situations. They need different techniques.

| What is shared | Example | Technique |
|---|---|---|
| One model, many customers | A public API serving one model to thousands of organisations | Batching, fair scheduling, cache scoping |
| One base model, many fine-tuned variants | Per-customer [LoRA](../../theory/03-training/fine-tuning-and-peft.md) adapters | Adapter multiplexing |
| One GPU or fleet, many different models | An internal platform with a long tail of rarely used models | Model swapping, GPU partitioning |

The first case is ordinary serving plus fairness and isolation; see [Scheduling and service levels](scheduling-and-service-levels.md) for fair queueing. This note concentrates on the second and third, then returns to isolation.

## LoRA multiplexing

### The opportunity

A **LoRA adapter** represents a fine-tune as a small low-rank addition to each weight matrix. Instead of a new matrix $W'$, the fine-tune stores two thin matrices $A$ and $B$ so that

$$W' = W + AB$$

where $A$ has shape $d \times r$, $B$ has shape $r \times d$, and the rank $r$ is small (often 8 to 64). The background is in [Fine-tuning and parameter-efficient methods](../../theory/03-training/fine-tuning-and-peft.md).

For size: Apple describes rank-16 adapters for its roughly 3-billion-parameter on-device model as typically needing "tens of megabytes" ([Apple, 2024](https://machinelearning.apple.com/research/introducing-apple-foundation-models)), against gigabytes for the base.

So a thousand customers' fine-tunes can share one copy of the base weights, with only the small adapters differing.

### Why merging blocks batching

The original LoRA recipe for inference is to **merge**: compute $W + AB$ once and serve the result as an ordinary model with no extra cost per token.

That works for one adapter. For many it fails, as the [S-LoRA paper](https://arxiv.org/html/2311.03285) (Sheng et al., 2023) explains:

- Merged weights are specific to one adapter. Requests for different adapters cannot share a batch.
- Switching adapters means subtracting one and adding another across the whole model.
- Keeping one merged copy per adapter multiplies memory by the number of adapters.

Since batching is where serving efficiency comes from (see [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md)), losing it is expensive.

### The fix: keep the adapter separate

Leave $W$ untouched and compute the adapter's contribution on the side:

$$xW' = xW + (xA)B$$

- $xW$ is the same operation for every request, so the whole mixed batch runs through it together.
- $(xA)B$ is two small multiplications per request, using that request's own adapter.

The cost is some extra arithmetic per token. The gain is that requests for any mixture of adapters ride in one batch.

S-LoRA builds a full system on this idea:

| Component | What it does |
|---|---|
| Adapter store in host memory | All adapters are kept in main memory; only those needed by running requests are copied to the GPU |
| Unified paging | One memory pool, in fixed-size pages, holds both adapter weights and KV-cache tensors, so neither fragments the other's space |
| Custom kernels | Batched computation over adapters of different ranks stored in non-contiguous pages |
| Tensor-parallel strategy | Adapter computation split across GPUs alongside the base model |

It reports serving thousands of adapters on a single GPU, with throughput up to 30 times that of the Hugging Face PEFT library and up to 4 times that of vLLM's then-naive adapter support. Those are the authors' 2023 measurements. Per-request adapter serving is now a documented feature of vLLM, described next.

![Animation: three requests with different adapters sharing one multiply by the base weights](../../visuals/gifs/hardware-engineering/05-serving-systems/lora-multiplexing.gif)

Animation: a batch of three requests, each from a customer with its own adapter. All three pass through the base weights $W$ together, in one multiply. Each request then passes through its own two small matrices, $A$ then $B$. The two results are added to give each request's answer. Only the small multiplies differ between requests, so any mix of adapters can share a batch. How one adapter is built, trained and merged is animated in [Fine-tuning and PEFT](../../theory/03-training/fine-tuning-and-peft.md#the-details-that-make-it-work). Source: [multi_tenant_serving.py](../../visuals/src/hardware-engineering/05-serving-systems/multi_tenant_serving.py).

### What this looks like in an engine

The [vLLM documentation](https://docs.vllm.ai/en/latest/features/lora/) (read December 2026) says adapters "can be efficiently served on a per-request basis with minimal overhead". In practice:

- The server starts with the base model and a list of adapters, each given a name.
- Each adapter appears as its own model name. A client selects it through the ordinary `model` field.
- Requests for the base model and for different adapters are processed in parallel, provided the limit on adapters per batch (`max_loras`) is high enough.
- A maximum rank is set at start-up (`max_lora_rank`). The documentation warns that setting it too high wastes memory.
- A separate setting (`max_cpu_loras`) bounds how many adapters are kept in host memory.
- Adapters can be loaded and unloaded while the server runs, through dedicated endpoints, or fetched on demand from local files or object storage by resolver plugins.

### Routing with adapters

With several replicas, a request should go to a replica that already has its adapter on the GPU. The [GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) (read December 2026) includes adapter affinity in its scoring: it favours a server with the requested adapter active, or with room to load it.

### Limits

- **All adapters must share one base model**, down to the exact version. A new base model means retraining every adapter.
- **Per-token cost rises a little** for adapter requests, and grows with rank.
- **Prefix caches cannot be shared between adapters.** Cached keys and values depend on the weights that produced them, so a prefix computed under one adapter is wrong for another.
- **Full fine-tunes do not fit this scheme.** Only low-rank or similarly small modifications can be multiplexed.

## Model swapping

When tenants need different base models, weights cannot be shared. The question becomes which models are in GPU memory at any moment.

### Load on demand, evict when idle

The simplest policy: load a model when a request for it arrives, and unload it after a period without use.

[Ollama's documentation](https://docs.ollama.com/faq) (read December 2026) describes a typical implementation:

- A model stays loaded for 5 minutes after its last request by default.
- Several models can be loaded at once if memory allows. The default limit is 3 per GPU.
- A request for a model that does not fit is queued. As loaded models become idle, they are unloaded to make room.
- For GPU inference, each newly loaded model must fit completely in GPU memory.

[llama-swap](https://github.com/mostlygeek/llama-swap) (read December 2026) applies the same idea as a proxy in front of any local server: it reads the model name in each request, starts the matching server, stops others as needed, and can unload after a time limit.

### Multiplexing across a fleet

At cluster scale the same policy runs per replica, with a router that knows what is loaded where. [Ray Serve's model multiplexing](https://docs.ray.io/en/latest/serve/model-multiplexing.html) (read December 2026) works like this:

- Many models share one pool of replicas.
- Each replica holds up to a set number of models and evicts the least recently used when it needs room.
- Each request names its model in a header. The router prefers a replica that already has that model loaded.
- If none becomes available within a short timeout, the request goes to any replica, which loads the model.

### The cost is cold starts

Every swap is a cold start: tens of seconds for a large model (see [Model file formats and loading](model-file-formats-and-loading.md)). Swapping only pays when:

- Requests for each model come in bursts, so a load is followed by many uses.
- Callers tolerate an occasional long wait.
- The alternative is a GPU per model that sits mostly idle.

![Diagram: a timeline for starting Llama 3.2 3B in vLLM, with one row per step. Fetching the file is drawn as an untimed box. Then come framework bootstrap at 7.89 seconds, tokeniser at 0.29, model loading with 0.92 for the weights, torch.compile at 8.53, KV cache profiling at 1.52 and CUDA graph capture at 1.00. The model is ready at 20.32 seconds.](../../visuals/diagrams/hardware-engineering/05-serving-systems/cold-start-stages.svg)

Diagram: why a swap is slow even for a small model. Llama 3.2 3B takes 20 seconds to start in vLLM, and the weights (yellow) are under one second of that. The rest is the serving software getting ready. A larger model adds more time for its weights. The files were already in main memory and the compiled code was cached, so a first start takes longer. The times are in Figure 2 and section 2.2 of ["Breaking the Ice"](https://arxiv.org/html/2606.07362), and the sums per step are mine. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

Systems such as ServerlessLLM, described in the loading note, exist to shrink that cold start so that swapping becomes viable for more workloads.

The worked example below shows how sharply the number of swaps depends on how many models fit at once.

![Diagram: a bar chart of the share of requests that waited for a load, for 1 to 6 models kept loaded out of six: 73.6, 51.1, 32.6, 17.3, 7.4 and 0.3%.](../../visuals/diagrams/hardware-engineering/05-serving-systems/swap-loads.svg)

Diagram: the worked example's 2,000 requests for six models. Even with four of the six kept loaded, about one request in six still waits for a cold start (yellow). Only when all six stay loaded do the waits all but disappear. The bar for five is my own run of the same code. Each request picks its model at random here, and bursts of real traffic would need fewer loads. Source: [multi_tenant_serving_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/multi_tenant_serving_diagrams.py).

## Running several models on one GPU at once

If two models both fit in memory, they can run side by side. The question is how the GPU's time and memory are divided. NVIDIA's [Dynamo documentation on GPU sharing](https://docs.nvidia.com/dynamo/dev/gpu-sharing) (read December 2026) compares four methods:

| | Time-slicing | HAMi | MPS (GPU fractions) | MIG |
|---|---|---|---|---|
| How it shares | One process's work runs at a time | As time-slicing, plus enforced caps | Different models' kernels run at the same time | Hardware split into up to seven instances |
| Memory cap per model | None | Yes | Yes | Yes, fixed by profile |
| Memory bandwidth | Shared | Shared | Shared | Partitioned |
| A fault affects | Only that model | Only that model | Every model on the GPU | Only its own instance |
| Suggested use | Development clusters, bursty traffic | Caps where models need not run simultaneously | Distinct, lightly loaded models that trust each other | Tenants that must not affect each other; strict tail-latency targets |

![Diagram: four panels, one per method, each showing how models A and B share the processors, the memory bandwidth and the memory of one GPU over time. Time-slicing has no limits. HAMi limits memory. MPS runs both at once and limits processors and memory. MIG divides all three. If A crashes, B stops only under MPS.](../../visuals/diagrams/hardware-engineering/05-serving-systems/sharing-one-gpu.svg)

Diagram: two models, A and B, on one GPU under each method. A yellow line is a limit that neither can cross: there is none under time-slicing and one for every resource under MIG. Under MPS, nothing divides the bandwidth. In the memory row, A keeps asking for more memory until something stops it. The sizes are made up. HAMi can also limit a model's share of processor time, not drawn here. Source: [multi_tenant_serving_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/multi_tenant_serving_diagrams.py).

Three points from the Dynamo page are specific to LLMs:

- **Time-slicing wastes the chip.** The GPU runs one context at a time, so one model's kernels wait even when the running model leaves most of the processor idle.
- **Bandwidth is the shared bottleneck.** Decode reads a model's whole weights every step and is limited by memory bandwidth, not by processing units. MPS does not divide bandwidth, so two decoding models slow each other in a way that compute caps do not prevent.
- **Fixed partitions round up.** With MIG, a model needing 30% of an H100's processors and 24 GB of memory gets the next profile up: 43% of the processors and 40 GB. The difference is unused.

In NVIDIA's own two-models-per-GPU benchmark on that page, MPS delivered 60.4% to 87.9% of a dedicated GPU's throughput per model. Two models on one GPU are thus worth more than one dedicated GPU, but less than two.

## Isolation

Sharing saves money precisely because resources are pooled. Each pooled resource is also a path by which tenants affect one another.

### Performance isolation

| Shared resource | What goes wrong | Mitigation |
|---|---|---|
| Batch slots | A heavy tenant fills the batch | Token-based fair queueing, rate limits |
| KV-cache memory | Long contexts from one tenant evict others | Per-tenant memory budgets |
| Memory bandwidth | Co-located models slow each other | Hardware partitioning (MIG) or separate GPUs |
| Model-loading capacity | One tenant's rare model evicts another's hot one | Pinning, reserved capacity |

### Information isolation: cache timing

Prefix caching lets a request skip work if another request already processed the same opening tokens (see [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md)). If the cache is shared across tenants, the saved time is observable.

[Addagada (2026)](https://arxiv.org/html/2608.09225) measures the signal on an A100 with a 7B model: a 2,119-token prefix took 149.6 ms to first token when cold and 32.8 ms when cached. A difference that large is easy to detect.

An attacker can use it as a yes-or-no test: send a candidate prompt and time the response. A fast response means some other tenant recently sent a prompt starting the same way. The same paper summarises published attacks:

- **PromptPeek** fingerprinted other tenants' cached prompts with 99 to 100% attack success against one engine's shared prefix cache.
- **InputSnatch** reconstructed structured prompts field by field, with 62% success on one medical field and 13.5% on another.

[Pennas et al. (2026)](https://arxiv.org/html/2603.10726), in the CacheSolidarity paper, describe the general method: repeated timing probes can reconstruct a victim's prompt word by word, or recover private fields such as names, dates and identifiers.

Defences, from simplest to most refined:

| Defence | How | Cost |
|---|---|---|
| Per-tenant cache | Mix a tenant-specific value into the cache key, so tenants never share entries | Identical public prefixes are stored and computed once per tenant |
| Selective isolation | Share by default; detect prefixes with suspicious cross-user reuse and stop sharing those | Monitoring logic; CacheSolidarity reports up to 70% higher cache reuse than full per-user isolation |
| Salt at the divergence point | Share the common opening blocks, separate only where prompts start to differ | Addagada estimates 93% of the caching benefit is kept, in simulation |
| Added timing noise | Blur the difference | Slower responses for everyone |

The two refined defences are recent, author-reported research; the second paper is single-authored and evaluated in simulation. Per-tenant scoping is what large API providers document today, as the prefix-caching note describes.

LoRA multiplexing has a natural partition here: a cache entry is only valid for the adapter that produced it. But tenants sharing one adapter, or the base model, are in the same position as any other shared cache.

## A worked example

The code is a toy in two parts. Part A checks that serving adapters unmerged gives the same numbers as merged copies, and counts what each approach stores. Part B replays 2,000 requests for six models through a least-recently-used cache of loaded models.

```python
# Toy example: (A) one base model serving several LoRA adapters in a single batch,
# and (B) how often models must be reloaded when only a few fit in memory at once.
import numpy as np
from collections import OrderedDict

rng = np.random.default_rng(0)

# ---------- Part A: batched serving of different adapters ----------
d, rank, n_adapters = 512, 16, 3
W = rng.standard_normal((d, d)) / np.sqrt(d)                       # shared base weight
A = [rng.standard_normal((d, rank)) / np.sqrt(d) for _ in range(n_adapters)]
B = [rng.standard_normal((rank, d)) / np.sqrt(rank) for _ in range(n_adapters)]

x = rng.standard_normal((6, d))                                    # six requests in one batch
adapter_of = [0, 2, 1, 0, 2, 2]                                    # which adapter each request wants

# Merged: build a full private matrix per adapter, run each request alone.
merged = np.stack([x[i] @ (W + A[a] @ B[a]) for i, a in enumerate(adapter_of)])

# Unmerged: one batched multiply by W for everyone, then a small per-request correction.
base = x @ W
delta = np.stack([(x[i] @ A[a]) @ B[a] for i, a in enumerate(adapter_of)])
unmerged = base + delta

print("same result           :", bool(np.allclose(merged, unmerged)))
print(f"base matrix           : {W.size:,} numbers")
print(f"one adapter (rank {rank}) : {A[0].size + B[0].size:,} numbers "
      f"({100 * (A[0].size + B[0].size) / W.size:.2f}% of the base)")
for n in (10, 1000):
    separate = n * W.size
    shared = W.size + n * (A[0].size + B[0].size)
    print(f"{n:>5} tenants         : {separate:>13,} numbers as merged copies, "
          f"{shared:>11,} shared ({separate / shared:.1f}x less)")

# ---------- Part B: model swapping with a least-recently-used policy ----------
models = ["chat", "code", "summarise", "translate", "extract", "vision"]
popularity = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
trace = rng.choice(len(models), size=2000, p=popularity)
LOAD_SECONDS = 20                                                  # assumed cold-start time

print()
print(f"{'models kept loaded':<20}{'loads':>7}{'requests that waited':>22}{'time spent loading':>20}")
for capacity in (1, 2, 3, 4, 6):
    loaded, loads = OrderedDict(), 0
    for m in trace:
        if m in loaded:
            loaded.move_to_end(m)                                  # mark as recently used
        else:
            loads += 1
            if len(loaded) >= capacity:
                loaded.popitem(last=False)                         # evict least recently used
            loaded[m] = True
    print(f"{capacity:<20}{loads:>7}{loads / len(trace):>21.1%}{loads * LOAD_SECONDS / 60:>16.0f} min")
```

Output:

```text
same result           : True
base matrix           : 262,144 numbers
one adapter (rank 16) : 16,384 numbers (6.25% of the base)
   10 tenants         :     2,621,440 numbers as merged copies,     425,984 shared (6.2x less)
 1000 tenants         :   262,144,000 numbers as merged copies,  16,646,144 shared (15.7x less)

models kept loaded    loads  requests that waited  time spent loading
1                      1472                73.6%             491 min
2                      1023                51.1%             341 min
3                       652                32.6%             217 min
4                       346                17.3%             115 min
6                         6                 0.3%               2 min
```

Walking through it:

1. **One base matrix and three adapters.** `W` is 512 by 512. Each adapter is a pair: `A` (512 by 16) and `B` (16 by 512).
2. **Six requests want different adapters.** `adapter_of` assigns them: two for adapter 0, one for adapter 1, three for adapter 2.
3. **The merged path builds a private matrix per request.** `W + A @ B` is a full 512 by 512 matrix each time, and each request is multiplied alone.
4. **The unmerged path batches the expensive part.** `x @ W` runs once for all six requests. The correction `(x @ A) @ B` is two thin multiplications per request.
5. **The results agree.** This is just the distributive law, but it is the whole basis of adapter multiplexing.
6. **Storage.** One adapter here is 6.25% of the base matrix. In a real model the width is in the thousands and the share is far smaller: at width 4,096 and rank 16 it would be 0.78% (my arithmetic).
7. **Scaling tenants.** A thousand merged copies need 262 million numbers; shared base plus adapters need 16.6 million, 15.7 times less. The ratio keeps growing with the tenant count until adapters dominate.
8. **Part B draws a request trace.** Six models with unequal popularity, from 40% down to 4%.
9. **The loop is a least-recently-used cache.** A hit moves the model to the fresh end. A miss counts as a load and, if the cache is full, evicts the stalest model.
10. **With room for one model, 73.6% of requests trigger a load.** At an assumed 20 seconds each, that is 491 minutes of loading for 2,000 requests.
11. **Each extra slot removes a large share.** Three slots cut loads to 32.6%; four to 17.3%. With room for all six, only the six initial loads remain.
12. **The trace is the pessimistic case.** Requests here are independent draws. Real traffic comes in bursts per model, which makes swapping cheaper than this suggests.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Dedicated GPUs per tenant | Strong isolation, predictable latency | Idle hardware |
| Unmerged LoRA multiplexing | Thousands of variants on one base; mixed batches | Small per-token overhead; one base model for all |
| Merged adapters | No per-token overhead | One copy per adapter; no mixed batching |
| Model swapping | A long tail of models on few GPUs | Cold starts on every miss |
| Keeping models warm | No cold starts | Memory held by idle models |
| MPS-style co-location | Tight packing, concurrent execution | Shared fault domain and memory bandwidth |
| MIG partitions | Hardware isolation | Fixed sizes; unused remainder |
| Shared prefix cache | Highest cache hit rate | Timing side channel |
| Per-tenant cache | No cross-tenant leak | Duplicated work on common prefixes |

## Common confusions

**"Each fine-tuned customer model needs its own GPU."** If the fine-tunes are adapters on a common base, they share the base weights and can share batches.

**"Merging LoRA weights is always the efficient way to serve."** It is for a single adapter. With many, merging prevents batching, which costs far more than the small unmerged overhead.

**"Two models on one GPU each get half the performance."** It depends on the sharing method and the load. In NVIDIA's benchmark each got 60 to 88% of a dedicated GPU with MPS; with plain time-slicing one waits while the other runs.

**"Memory limits are enough to isolate tenants."** They stop one tenant exhausting memory. They do not divide memory bandwidth, and they do nothing about timing leaks.

**"Prompt caches only leak if the attacker can read memory."** The leak is in response time. No memory access is needed, only the ability to send requests and use a stopwatch.

**"Swapping is free if the weights are on a fast drive."** The drive removes the download. Loading to the GPU and engine warm-up remain.

## Related concepts

- [Fine-tuning and parameter-efficient methods](../../theory/03-training/fine-tuning-and-peft.md): what a LoRA adapter is and how it is trained.
- [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md): the paging idea that S-LoRA extends to adapters.
- [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md): cache keys, salts and the timing leak in more detail.
- [Scheduling and service levels](scheduling-and-service-levels.md): fair queueing and priority between tenants.
- [Model file formats and loading](model-file-formats-and-loading.md): what each swap costs.
- [Serving engines compared](serving-engines-compared.md): engines with adapter and multi-model support.
- [Model routing and cascades](../02-inference-optimisation/model-routing-and-cascades.md): choosing among models per request.
- [Inference economics](inference-economics.md): why utilisation drives the case for sharing.
- [Memorisation and privacy](../../theory/08-safety/memorisation-and-privacy.md): leaks through the model itself, as opposed to the serving system.

## Sources

- Sheng et al. (2023), [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/html/2311.03285)
- vLLM, [LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora/) (read December 2026)
- NVIDIA, [Dynamo: GPU Sharing](https://docs.nvidia.com/dynamo/dev/gpu-sharing) (read December 2026)
- Ollama, [FAQ](https://docs.ollama.com/faq) (read December 2026)
- mostlygeek, [llama-swap](https://github.com/mostlygeek/llama-swap) (read December 2026)
- Ray, [Model Multiplexing](https://docs.ray.io/en/latest/serve/model-multiplexing.html) (read December 2026)
- Google Cloud, [About GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) (read December 2026)
- Addagada (2026), [Governing the KV Cache: Preventing Timing Side-Channel Leakage in Multi-Tenant LLM Inference](https://arxiv.org/html/2608.09225)
- Pennas et al. (2026), [CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-Tenant LLM Serving Systems](https://arxiv.org/html/2603.10726)
- Apple (2024), [Introducing Apple's On-Device and Server Foundation Models](https://machinelearning.apple.com/research/introducing-apple-foundation-models)
