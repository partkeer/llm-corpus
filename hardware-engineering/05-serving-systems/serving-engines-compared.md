# Serving engines compared

Status: the engine descriptions are written as of December 2026. These projects release often, and one of them (TGI) has already been retired. The section on how to compare engines changes much more slowly.

## In one sentence

A serving engine is the program that turns a set of model weights into a service that answers many users at once, and the well-known engines (vLLM, SGLang, TensorRT-LLM, TGI, llama.cpp, MLX) share the same core techniques while targeting different hardware and users.

## Why it matters

- The same model on the same GPU can differ several-fold in cost per token depending on the engine and its settings.
- Almost every optimisation in this corpus (KV caching, batching, quantisation, prefix caching) reaches users through one of these programs.
- Engine benchmarks are easy to get wrong. Knowing the metrics protects against misleading comparisons.

## What a serving engine does

Follow one request through any of them:

1. **Receive.** An HTTP server accepts the request, usually in the format of OpenAI's API.
2. **Prepare.** The chat template is applied and the text is [tokenised](../../theory/01-foundations/tokenisation.md).
3. **Schedule.** A scheduler decides when the request joins the running batch. See [batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md).
4. **Prefill.** The prompt is processed and its [KV cache](../02-inference-optimisation/kv-caching.md) is built, reusing any cached prefix.
5. **Decode.** Each step runs the model for every active request and [samples](../../theory/04-generation/decoding-and-sampling.md) one token each.
6. **Stream.** Tokens are sent back as they appear.
7. **Clean up.** When a request ends, its memory is freed or kept for [prompt caching](../02-inference-optimisation/prompt-and-prefix-caching.md).

An engine is therefore mostly a scheduler and a memory manager wrapped around fast GPU kernels.

![Diagram: seven numbered steps: receive, prepare, schedule, prefill, decode, stream and clean up. An arrow loops from decode back to schedule once per token. Schedule, prefill, decode and clean up all have arrows to a shared store of KV cache memory, divided into blocks.](../../visuals/diagrams/hardware-engineering/05-serving-systems/request-path.svg)

Diagram: the model itself runs only in steps 4 and 5. Most of what the engine adds is the scheduler and the memory it manages (yellow). Follow the loop at the top: after every token the scheduler decides again who is in the batch. A request passes through prefill once, and then only the loop repeats. The number of blocks is made up. Source: [serving_engines_compared_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/serving_engines_compared_diagrams.py).

## What they all share

By 2026 these features are standard, not differentiators:

| Feature | What it is | Explained in |
|---|---|---|
| Continuous batching | Requests join and leave the batch at every step | [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md) |
| Paged KV cache | Cache memory handed out in small blocks | Same note |
| Prefix caching | Reuse the cache of a shared prompt prefix | [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md) |
| Quantised weights | Fewer bits per weight | [Quantisation](../02-inference-optimisation/quantisation.md) |
| OpenAI-compatible API | Same request format as OpenAI's, so clients work unchanged | Below |
| Token streaming | Send each token as it is produced | Below |

Naming varies. TensorRT-LLM calls continuous batching "in-flight batching". llama.cpp calls its batch positions "slots".

The real differences are: which hardware, how much tuning, how many machines, and who maintains it.

## Three kinds of software

| Kind | Job | Examples |
|---|---|---|
| Data-centre engine | Maximum tokens per GPU for many users | vLLM, SGLang, TensorRT-LLM, TGI |
| Local engine | Run on a laptop, phone or single workstation | llama.cpp, MLX, Ollama |
| Orchestration layer | Route requests across many engine instances | NVIDIA Dynamo, llm-d, Triton Inference Server |

A [2025 survey of inference systems](https://arxiv.org/html/2506.21901) draws a similar line between single-replica and multi-replica runtimes.

![Diagram: two set-ups side by side. On the left, many users reach one orchestration layer, which passes requests to three engines, each with its own GPUs. On the right, one user talks straight to a local engine on one computer. The examples from the table are named beside each part.](../../visuals/diagrams/hardware-engineering/05-serving-systems/software-layers.svg)

Diagram: the orchestration layer (yellow) is not another engine. It chooses which engine gets each request, so it earns its place only above several of them. A local engine has one machine and one user, and nothing to choose between. Three engines and four GPUs each are made up for the picture. Source: [serving_engines_compared_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/serving_engines_compared_diagrams.py).

## The data-centre engines

### vLLM

- **Origin.** The Sky Computing Lab at UC Berkeley, as the project behind the [PagedAttention paper](https://arxiv.org/pdf/2309.06180).
- **Known for.** Breadth. Its [README](https://github.com/vllm-project/vllm) lists NVIDIA, AMD and Intel GPUs, several CPU families, many quantisation formats, and over 2,000 contributors.
- **Architecture.** The [architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) describes separate processes:
  1. An API server process handles HTTP and tokenisation.
  2. An engine core process runs the scheduler and manages the KV cache.
  3. One worker process per GPU runs the model.
- **Scheduler.** Each step fills a budget of tokens across running and waiting requests. Policies are first-come-first-served or priority.
- **Status.** The original "V0" engine is fully deprecated in favour of the re-architected V1, per the [V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide/). Chunked prefill is on by default.

### SGLang

- **Origin.** A research project, now hosted by the non-profit LMSYS.
- **Known for.** RadixAttention. Finished requests' KV caches are kept in a radix tree (a tree keyed by shared prefixes), so any new request sharing a prefix reuses it automatically, with least-recently-used eviction ([Zheng et al., 2023](https://arxiv.org/pdf/2312.07104)).
- **Also.** Built-in [prefill and decode disaggregation](disaggregated-prefill-and-decode.md).
- **Adoption.** The [project's own claim](https://docs.sglang.io/.md) is trillions of tokens per day across more than 400,000 GPUs.

### TensorRT-LLM

- **Origin.** NVIDIA, open source, NVIDIA GPUs only.
- **Known for.** Kernels tuned for each GPU generation. The [overview](https://nvidia.github.io/TensorRT-LLM/latest/overview.html) lists FP8 on H100 and later, FP4 weights on B200, and speculative decoding (EAGLE, MTP, n-gram).
- **Architecture.** Now described as PyTorch-native, with a Python API. It plugs into Dynamo and Triton Inference Server for deployment.
- **Scheduler.** The [in-flight batching documentation](https://nvidia.github.io/TensorRT-LLM/latest/features/paged-attention-ifb-scheduler.html) describes two limits per step: a maximum number of requests and a maximum number of tokens. Requests already generating are scheduled first, then new prompts fill what is left.

### TGI (Text Generation Inference)

- **Origin.** Hugging Face. A Rust and Python server that made continuous batching and token streaming widely available.
- **Status.** Retired.
  - In maintenance mode since 11 December 2025, per [Hugging Face's Inference Endpoints documentation](https://huggingface.co/docs/inference-endpoints/engines/tgi).
  - The [GitHub repository](https://github.com/huggingface/text-generation-inference) was archived, read-only, on 21 March 2026.
- **What to use now.** The [TGI documentation](https://huggingface.co/docs/text-generation-inference/en/index) recommends vLLM and SGLang, or llama.cpp and MLX for local use.

TGI still appears in older tutorials and benchmarks, which is the main reason to know the name.

## The local engines

### llama.cpp

- **What it is.** LLM inference in plain C and C++, built on the ggml tensor library ([README](https://github.com/ggml-org/llama.cpp)).
- **Known for.** Running almost anywhere. The [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) covers CPU-only builds plus Metal, CUDA, Vulkan, SYCL, OpenCL and WebGPU backends, among others.
- **File format.** GGUF, a single file holding quantised weights and metadata. See [quantisation](../02-inference-optimisation/quantisation.md).
- **Split across CPU and GPU.** The `-ngl` option sets how many layers live in GPU memory. The rest run on the CPU, so a model larger than the GPU still runs.
- **Server.** `llama-server` offers an OpenAI-compatible API. From its [README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md):
  - `-np` sets the number of parallel slots, and continuous batching is on by default.
  - The context size is divided among the slots.
  - Output can be constrained by a grammar or a JSON schema (see [structured output and constrained decoding](../../theory/04-generation/structured-output-and-constrained-decoding.md)).
  - Started without a model, it runs in router mode and loads models on demand.

### MLX and mlx-lm

- **What it is.** [MLX](https://github.com/ml-explore/mlx) is Apple's array framework for Apple silicon. [mlx-lm](https://github.com/ml-explore/mlx-lm) is the package on top for running and fine-tuning language models.
- **Known for.** Unified memory. On Apple silicon the CPU and GPU share one pool of memory, so arrays never need copying between them. A Mac with a lot of memory can hold a model that would need several GPUs elsewhere.
- **Server.** `mlx_lm.server` offers an API similar to OpenAI's. Its [documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) says plainly that it "is not recommended for production as it only implements basic security checks".

### Ollama

Ollama is a convenience layer: a model library, a download command and a local API. Its [README](https://github.com/ollama/ollama) lists llama.cpp as its backend, and its [FAQ](https://docs.ollama.com/faq) also refers to an MLX backend on Macs.

By default most backends process one request per model at a time, and up to 512 requests wait in a queue. It is built for one person's machine.

## The layer above: orchestration

One engine process manages one model on one group of GPUs. A fleet needs more.

- **NVIDIA Dynamo.** Its [README](https://github.com/ai-dynamo/dynamo) states that it "doesn't replace SGLang, TensorRT-LLM, or vLLM". It adds cache-aware routing, disaggregated serving and autoscaling across many of them.
- **llm-d.** A Kubernetes-based equivalent around vLLM and SGLang ([documentation](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation)).
- **Triton Inference Server.** NVIDIA's older, general model server for many frameworks, with dynamic batching ([README](https://github.com/triton-inference-server/server)). It is unrelated to the Triton kernel language in [kernel languages](../03-gpu-kernels/kernel-languages.md).

## Side by side

| Engine | Maintainer | Hardware | Best fit | Watch out for |
|---|---|---|---|---|
| vLLM | Community, from UC Berkeley | Broad: several GPU vendors and CPUs | General-purpose production serving | Many settings to tune |
| SGLang | LMSYS | NVIDIA, AMD and others | Heavy prefix reuse, large deployments | Smaller ecosystem than vLLM |
| TensorRT-LLM | NVIDIA | NVIDIA only | Peak performance on NVIDIA GPUs | Vendor lock-in |
| TGI | Hugging Face | NVIDIA mainly | Existing deployments only | Archived, no new features |
| llama.cpp | ggml-org community | CPUs, Apple, most GPUs | Laptops, edge, small servers | Not built for large multi-GPU fleets |
| mlx-lm | Apple | Apple silicon only | Macs | Server not meant for production |
| Ollama | Ollama | Via its backends | Easiest local start | Low concurrency by default |

The "best fit" and "watch out" columns are this note's summary, not a benchmark result.

## How to compare engines fairly

### The metrics

| Metric | Meaning | What the user feels |
|---|---|---|
| TTFT (time to first token) | Arrival of the request to the first output token. Includes queueing and prefill | How long before anything appears |
| TPOT (time per output token) | Average gap between later tokens. Also called inter-token latency | How fast the text flows |
| Interactivity | Roughly 1 divided by TPOT, in tokens per second per user | Same, as a speed |
| Throughput | Total tokens (or requests) per second across all users | Nothing directly. It is the operator's cost measure |
| SLO attainment | Share of requests meeting the latency targets | Whether the service feels reliable |
| Goodput | Highest request rate at which SLO attainment stays above a goal, such as 90% | The capacity that counts |

SLO stands for service-level objective: a target such as "TTFT under 500 ms". TTFT, TPOT and goodput are defined this way in [DistServe](https://arxiv.org/pdf/2401.09670). Interactivity is defined by [InferenceX](https://inferencex.semianalysis.com/about).

![Diagram: Two timelines. In the first, one request waits in a queue, goes through prefill and then produces ten evenly spaced tokens, with brackets for time to first token, inter-token latency and end-to-end latency. In the second, four overlapping requests share the GPU, and a frame picks out a stretch of time in which 11 tokens arrive.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/request-timeline.svg)

Diagram: where the metrics sit on one request's timeline. TTFT covers the queue as well as prefill, so a busy server makes it longer even for a short prompt. The gaps between the later tokens (yellow) are the inter-token latency, and TPOT is their average. Throughput, in the lower half, counts the tokens of every request in a stretch of time. The times are made up. Source: [inference_arithmetic_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/inference_arithmetic_diagrams.py).

Throughput alone is misleading. The [DistServe authors' example](https://haoailab.com/blogs/distserve/): a system completes 10 requests per second, but only 3 per second meet the latency targets. Its goodput is 3.

### A metrics harness

The snippet simulates a toy engine at increasing request rates, records the timestamp of every token, and computes each metric from those timestamps. The same `metrics` function would work on timestamps from a real engine.

```python
import numpy as np

def simulate(rate, seconds=300, max_batch=64, seed=0):
    """Toy single-GPU engine with continuous batching. Returns per-request records."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / rate, size=int(rate * seconds)))
    waiting = [{"arrive": t,
                "prompt": int(rng.integers(200, 1800)),
                "out": int(rng.integers(50, 350)),
                "tokens": []} for t in arrivals]
    now, running, done = 0.0, [], []
    while waiting or running:
        if not running and waiting[0]["arrive"] > now:
            now = waiting[0]["arrive"]
        admitted = []
        while waiting and waiting[0]["arrive"] <= now and len(running) + len(admitted) < max_batch:
            admitted.append(waiting.pop(0))
        step = 0.020 + 0.00025 * len(running) + sum(0.00005 * r["prompt"] for r in admitted)
        now += step
        for r in running + admitted:
            r["tokens"].append(now)                     # timestamp of each output token
        running = running + admitted
        done += [r for r in running if len(r["tokens"]) == r["out"]]
        running = [r for r in running if len(r["tokens"]) < r["out"]]
    return done

def metrics(reqs, ttft_slo=0.5, tpot_slo=0.040):
    ttft = np.array([r["tokens"][0] - r["arrive"] for r in reqs])
    tpot = np.array([(r["tokens"][-1] - r["tokens"][0]) / (len(r["tokens"]) - 1) for r in reqs])
    span = max(r["tokens"][-1] for r in reqs) - min(r["arrive"] for r in reqs)
    return {
        "tok/s": sum(len(r["tokens"]) for r in reqs) / span,
        "ttft_p50": np.percentile(ttft, 50), "ttft_p99": np.percentile(ttft, 99),
        "tpot_p50": np.percentile(tpot, 50), "tpot_p99": np.percentile(tpot, 99),
        "attain": np.mean((ttft <= ttft_slo) & (tpot <= tpot_slo)),
    }

print("SLO: TTFT <= 500 ms and TPOT <= 40 ms, for at least 90% of requests")
print(" rate   tok/s  TTFT p50  TTFT p99  TPOT p50  TPOT p99  SLO met")
goodput = 0.0
for rate in (1, 2, 3, 4, 5, 6, 7, 8, 10):
    m = metrics(simulate(rate))
    if m["attain"] >= 0.90:
        goodput = rate
    print(f"{rate:5d} {m['tok/s']:7.0f} {m['ttft_p50'] * 1000:7.0f}ms {m['ttft_p99'] * 1000:7.0f}ms "
          f"{m['tpot_p50'] * 1000:7.1f}ms {m['tpot_p99'] * 1000:7.1f}ms {m['attain']:8.1%}")
print(f"Goodput: {goodput:.0f} requests/s (highest tested rate with at least 90% of requests inside the SLO)")
```

Output:

```text
SLO: TTFT <= 500 ms and TPOT <= 40 ms, for at least 90% of requests
 rate   tok/s  TTFT p50  TTFT p99  TPOT p50  TPOT p99  SLO met
    1     171      83ms     161ms    22.1ms    24.2ms   100.0%
    2     369      89ms     189ms    24.8ms    28.7ms   100.0%
    3     563      95ms     222ms    28.9ms    34.4ms   100.0%
    4     740     100ms     229ms    33.2ms    40.7ms    98.2%
    5     936     110ms     276ms    39.2ms    47.6ms    58.7%
    6    1125     157ms    2259ms    48.2ms    56.2ms    11.4%
    7    1202   16013ms   35372ms    51.2ms    57.1ms     0.5%
    8    1212   37342ms   81289ms    51.3ms    57.5ms     0.2%
   10    1215   87173ms  177102ms    51.6ms    58.0ms     0.0%
Goodput: 4 requests/s (highest tested rate with at least 90% of requests inside the SLO)
```

Walking through it:

1. `simulate` is a stand-in engine. Requests arrive at random. Each step admits waiting requests up to `max_batch`, and takes longer with more requests and with more prompt tokens to prefill.
2. Every request keeps a list, `tokens`, of the time each output token appeared. That list is all the metrics need.
3. In `metrics`, TTFT is the first timestamp minus the arrival time.
4. TPOT is the time from first to last token, divided by the number of gaps.
5. Throughput is all tokens divided by the whole time span.
6. `attain` is the share of requests that meet both targets at once.
7. The loop raises the request rate. Up to 4 requests per second everything is healthy.
8. At 5 and 6, throughput is still climbing (936, then 1,125 tokens per second) while the share of requests inside the targets collapses to 59%, then 11%.
9. From 7 upwards the engine is saturated. Throughput flattens near 1,200 and the queue grows without limit, so TTFT runs to tens of seconds.
10. Goodput is 4 requests per second, about 740 tokens per second. The peak throughput figure of 1,215 overstates useful capacity by roughly 60% (my arithmetic).

![Diagram: two plots over the same request rates, from 1 to 10 per second. Tokens per second climb from 171 to 740 at rate 4 and level off at 1,215. The share of requests served in time stays near 100% up to rate 4, then falls to 58.7%, 11.4% and almost zero.](../../visuals/diagrams/hardware-engineering/05-serving-systems/throughput-and-goodput.svg)

Diagram: the harness's output as two curves. Look to the right of the goodput line (yellow): the upper curve keeps climbing while the lower one collapses, so the extra tokens reach almost nobody in time. "In time" means a first token within 500 ms and at most 40 ms per token after that. Rate 9 was not tested. Source: [serving_engines_compared_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/serving_engines_compared_diagrams.py).

Percentiles matter here. `p99` is the value that 99% of requests beat. Averages hide the slow tail that users remember.

### What must be held equal

A comparison means little unless these match:

- **Model and precision.** The same weights at the same [quantisation](../02-inference-optimisation/quantisation.md). An FP8 run against a 16-bit run compares formats, not engines.
- **Hardware.** Same GPU, same count, same [interconnect](../01-compute-fundamentals/interconnects.md).
- **Prompt and answer lengths.** Long prompts stress prefill, long answers stress decode.
- **Load.** The same request rate or number of concurrent users.
- **Caching.** Prefix caching on or off for both, with realistic prompts if it is on.
- **Extras.** [Speculative decoding](../02-inference-optimisation/speculative-decoding.md) and similar features on for both or neither.
- **Latency target.** Each engine tuned for the same target, then compared on goodput.

Report a curve, not a point. Every engine trades throughput against interactivity, so the fair picture is throughput per GPU plotted against tokens per second per user.

### An open benchmark: InferenceX

[InferenceX](https://inferencex.semianalysis.com/about), run by SemiAnalysis, does this publicly across vLLM, SGLang and TensorRT-LLM (often under Dynamo) on many GPUs.

- It reports throughput per chip against interactivity, for 1k/1k, 1k/8k and 8k/1k token workloads.
- Benchmarks rerun when a configuration changes.

Its [v2 write-up](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper) (February 2026) is frank about limits. The fixed-length tests used random tokens with prefix caching disabled, so the authors call the results a baseline that real workloads should beat.

One finding is worth remembering: software moves fast. The same GB200 hardware gained 20% in maximum throughput in a little over a month from software updates alone. A benchmark from six months ago may describe a different engine.

## Choosing one

| Situation | Reasonable starting point |
|---|---|
| A laptop or single workstation | llama.cpp or Ollama. mlx-lm on a Mac |
| One or a few GPU servers, standard models | vLLM |
| Many requests sharing long prefixes (agents, few-shot prompts) | SGLang, or vLLM with prefix caching |
| NVIDIA-only fleet chasing the last few percent | TensorRT-LLM |
| A fleet with routing, autoscaling, disaggregation | Dynamo or llm-d on top of an engine |
| An existing TGI deployment | Plan a migration |

These are starting points. The honest answer is to measure goodput on your own traffic.

## Common confusions

- **"vLLM is the model."** vLLM runs models. The weights are separate.
- **"OpenAI-compatible means it behaves like OpenAI's service."** It means the request and response format matches. Speed, limits and supported options differ.
- **"Tokens per second is one number."** Per user and across all users are different quantities, and they pull in opposite directions.
- **"The fastest engine in a benchmark is the fastest for me."** Results depend on prompt lengths, load and the latency target.
- **"Ollama and llama.cpp are competitors."** Ollama uses llama.cpp as a backend.
- **"Triton Inference Server uses the Triton language."** They share a name only.
- **"Local engines are slow engines."** They optimise for a different goal: one user, limited memory, any hardware.

## Related concepts

- [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md): the scheduler and memory manager inside every engine.
- [Disaggregated prefill and decode](disaggregated-prefill-and-decode.md): splitting an engine's two phases across machines.
- [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md): SGLang's radix tree and llama.cpp's cache.
- [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md): where idle caches go.
- [Quantisation](../02-inference-optimisation/quantisation.md): GGUF and the weight formats engines load.
- [Speculative decoding](../02-inference-optimisation/speculative-decoding.md): an optional engine feature.
- [Kernel languages](../03-gpu-kernels/kernel-languages.md): what the engines' GPU kernels are written in.
- [CPU inference](../01-compute-fundamentals/cpu-inference.md): what CPU-first engines such as llama.cpp rely on.
- [Graph compilation and operator fusion](../02-inference-optimisation/graph-compilation-and-operator-fusion.md): how engines use compilers.
- [Model file formats and loading](model-file-formats-and-loading.md): what each engine loads, and how long it takes.
- [Scheduling and service levels](scheduling-and-service-levels.md): queues, fairness and autoscaling above the engine.
- [Multi-GPU inference](multi-gpu-inference.md): when one GPU is not enough.
- [Multi-tenant serving](multi-tenant-serving.md): many models and adapters on shared hardware.
- [Inference economics](inference-economics.md): throughput turned into cost.
- [On-device inference](on-device-inference.md): engines on phones and laptops.

## Sources

- Kwon et al. (2023), [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180)
- vLLM, [GitHub repository](https://github.com/vllm-project/vllm), [Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/), [vLLM V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide/)
- Zheng et al. (2023), [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/pdf/2312.07104)
- SGLang, [documentation](https://docs.sglang.io/.md), [GitHub repository](https://github.com/sgl-project/sglang)
- NVIDIA, [TensorRT-LLM overview](https://nvidia.github.io/TensorRT-LLM/latest/overview.html), [Paged Attention, IFB, and Request Scheduling](https://nvidia.github.io/TensorRT-LLM/latest/features/paged-attention-ifb-scheduler.html)
- Hugging Face, [Text Generation Inference documentation](https://huggingface.co/docs/text-generation-inference/en/index), [GitHub repository](https://github.com/huggingface/text-generation-inference), [Inference Endpoints: TGI](https://huggingface.co/docs/inference-endpoints/engines/tgi)
- ggml-org, [llama.cpp](https://github.com/ggml-org/llama.cpp), [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md), [llama-server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- Apple, [MLX](https://github.com/ml-explore/mlx), [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-lm server documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)
- Ollama, [GitHub repository](https://github.com/ollama/ollama), [FAQ](https://docs.ollama.com/faq)
- NVIDIA, [Dynamo](https://github.com/ai-dynamo/dynamo), [Triton Inference Server](https://github.com/triton-inference-server/server)
- llm-d documentation, [Deploy Prefill/Decode Disaggregation](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation)
- Zhong et al. (2024), [DistServe](https://arxiv.org/pdf/2401.09670), and the authors' [blog post on goodput](https://haoailab.com/blogs/distserve/)
- Pan and Li (2025), [A Survey of LLM Inference Systems](https://arxiv.org/html/2506.21901)
- SemiAnalysis, [InferenceX: about](https://inferencex.semianalysis.com/about), [InferenceX v2 write-up](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)
