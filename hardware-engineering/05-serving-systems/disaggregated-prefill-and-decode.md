# Disaggregated prefill and decode

## In one sentence

Disaggregated serving runs the two phases of generation on different GPUs: one group reads prompts (prefill), then ships the resulting KV cache over the network to another group that writes the answers (decode).

## Why it matters

- The two phases want opposite things from hardware. Sharing a GPU forces a compromise that suits neither.
- A long prompt arriving on a shared GPU makes every other user's text stutter.
- By late 2026 the major serving stacks all offer it: NVIDIA Dynamo, SGLang, llm-d, and vLLM in experimental form.
- It is an inference workload that depends on the [network](../01-compute-fundamentals/interconnects.md), which serving usually does not.

## Two phases, two personalities

Generation has two phases, introduced in [KV caching](../02-inference-optimisation/kv-caching.md).

| | Prefill | Decode |
|---|---|---|
| What it does | Processes the whole prompt in one pass | Produces one token per step |
| Tokens per step | Thousands | One per request |
| Limited by | Compute | Memory bandwidth |
| User-facing metric | Time to first token (TTFT) | Time per output token (TPOT) |
| Best batch size | Small | Large |

The evidence for each row:

- **Prefill is compute-bound.** One 512-token prompt on a 13-billion-parameter model can fully occupy an A100, so there is little to gain from batching more ([DistServe](https://arxiv.org/pdf/2401.09670)).
- **Decode is bandwidth-bound.** Each step reads all the weights to produce one token per request. Batching is nearly free: at batch size 64, time between tokens only doubled ([Splitwise](https://arxiv.org/pdf/2311.18677)).
- **Power differs too.** Capping GPU power by more than half barely changed decode latency, while prefill slowed substantially (Splitwise).

Why compute-bound and bandwidth-bound behave differently is the subject of [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md).

## The problem: interference

With [continuous batching](../02-inference-optimisation/batching-and-paged-attention.md), a GPU mixes both phases in one step. A new request's prefill is batched with everyone else's decode.

The step takes as long as its slowest member. So:

1. Twenty users are receiving tokens every 25 ms.
2. A 4,000-token prompt arrives and joins the next step.
3. That step now takes 200 ms or more.
4. All twenty users see their text freeze for that long.

Measurements from [TetriInfer](https://arxiv.org/pdf/2401.11181):

- A short decode request slowed by 5 times when a single heavy prefill shared its batch.
- A short prefill slowed by more than 10 times when run alongside heavy prefills.

DistServe adds that the two phases also want different parallelism, and that the best layout for each depends on its own latency target. A shared deployment has to pick one layout for both.

![Animation: a long prompt freezing other users on one GPU, and not on two](../../visuals/gifs/hardware-engineering/05-serving-systems/prefill-decode-interference.gif)

Animation: the example above on a 600 ms timeline, with three of the users shown. On one GPU the 4,000-token prompt joins a step, that step takes 200 ms, and every stream freezes until it ends. With prefill on a second GPU the streams keep their 25 ms beat. The new request's KV cache is sent across, and its tokens start once it lands. Source: [disaggregated_prefill_and_decode.py](../../visuals/src/hardware-engineering/05-serving-systems/disaggregated_prefill_and_decode.py).

## The idea, step by step

Give each phase its own GPUs. A request then flows as follows, in the three steps [NVIDIA Dynamo's documentation](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving) lists:

1. A **prefill worker** processes the prompt and builds its KV cache.
2. The KV cache is **transferred** to a decode worker.
3. The **decode worker** generates the remaining tokens.

A **router** in front chooses both workers. Decode workers now run only short, regular steps, so the stutter disappears. Prefill workers run only prompts, so they can be tuned for that.

The price is step 2: gigabytes of cache must cross a network for every request.

![Diagram: a router sends each request to one GPU in a pool of prefill workers and one in a pool of decode workers. A thick arrow between the two chosen GPUs carries the 10.5 GB KV cache of a 4,000-token prompt. Two bars show how long that takes: 3,355 ms over 25 Gb Ethernet and 210 ms over 400 Gb RDMA.](../../visuals/diagrams/hardware-engineering/05-serving-systems/split-pools.svg)

Diagram: each phase has its own GPUs, so the KV cache has to travel between them (yellow). The two bars share one scale: the same 10.5 GB takes 16 times longer on the slower link (my arithmetic). The size is for a 4,000-token prompt on a model with 80 layers of width 8,192, at 16 bits per value. The next section works it out. Three GPUs per pool is made up. Source: [disaggregated_prefill_and_decode_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/disaggregated_prefill_and_decode_diagrams.py).

## A toy simulation

The snippet below models both layouts with the same two GPUs. It is a deliberately simple simulation, not a benchmark. The timing constants are assumptions chosen to be plausible.

```python
import numpy as np

PREFILL_MS_PER_TOKEN = 0.05      # a 4,000-token prompt takes 200 ms
DECODE_BASE_MS = 20.0            # one decode step for a batch of one
DECODE_MS_PER_REQ = 0.25         # extra time per extra request in the batch

def make_requests(rate, prompt_len, out_len, seconds=120, seed=0):
    rng = np.random.default_rng(seed)
    t, reqs = 0.0, []
    while True:
        t += rng.exponential(1000.0 / rate)            # Poisson arrivals, in ms
        if t > seconds * 1000:
            return reqs
        reqs.append({"arrive": t, "prompt": prompt_len, "out": out_len, "tokens": []})

def run_gpu(reqs, prefill_here=True, decode_here=True):
    """One GPU running continuous batching. Each loop turn is one step."""
    queue = sorted(reqs, key=lambda r: r["ready"])
    now, running, handed_over = 0.0, [], []
    while queue or running:
        if not running and queue[0]["ready"] > now:
            now = queue[0]["ready"]                    # idle: jump to next arrival
        step = 0.0
        if decode_here and running:
            step += DECODE_BASE_MS + DECODE_MS_PER_REQ * len(running)
        new = None
        if queue and queue[0]["ready"] <= now:
            new = queue.pop(0)
            if prefill_here:
                step += PREFILL_MS_PER_TOKEN * new["prompt"]   # stretches this step
        now += step
        for r in running:
            r["tokens"].append(now)                    # everyone gets one token
        running = [r for r in running if len(r["tokens"]) < r["out"]]
        if new is not None:
            if prefill_here:
                new["tokens"].append(now)              # prefill emits the first token
            if decode_here:
                running.append(new)
            else:
                handed_over.append(new)
    return handed_over

def colocated(reqs):
    for i in (0, 1):                                   # two GPUs, round-robin
        half = reqs[i::2]
        for r in half:
            r["ready"] = r["arrive"]
        run_gpu(half)

def disaggregated(reqs, transfer_ms):
    for r in reqs:
        r["ready"] = r["arrive"]
    moved = run_gpu(reqs, decode_here=False)           # GPU 1: prefill only
    for r in moved:
        r["ready"] = r["tokens"][0] + transfer_ms      # KV cache crosses the network
    run_gpu(moved, prefill_here=False)                 # GPU 2: decode only

def report(name, reqs, ttft_slo=1000.0, tpot_slo=40.0):
    ttft = np.array([r["tokens"][0] - r["arrive"] for r in reqs])
    tpot = np.array([(r["tokens"][-1] - r["tokens"][0]) / (r["out"] - 1) for r in reqs])
    gap = np.concatenate([np.diff(r["tokens"]) for r in reqs])
    ok = np.mean((ttft <= ttft_slo) & (tpot <= tpot_slo))
    print(f"  {name:20s} TTFT p90 {np.percentile(ttft, 90):7.0f} ms | "
          f"TPOT p90 {np.percentile(tpot, 90):5.1f} ms | "
          f"worst 1% gap {np.percentile(gap, 99):5.0f} ms | SLO met {ok:6.1%}")

def kv_bytes(tokens, layers, kv_width, bytes_per_value=2):
    return 2 * layers * kv_width * bytes_per_value * tokens    # keys and values

check = kv_bytes(512, layers=64, kv_width=9216)                # OPT-66B, as in DistServe
print(f"Check: 512 tokens on OPT-66B = {check / 2**30:.2f} GiB")
size = kv_bytes(4000, layers=80, kv_width=8192)
print(f"KV cache for a 4,000-token prompt (80 layers, width 8,192, 16-bit): {size / 1e9:.1f} GB")
for label, gbit in (("25 Gb Ethernet", 25), ("400 Gb RDMA", 400)):
    print(f"  over {label:14s}: {size * 8 / (gbit * 1e9) * 1000:6.0f} ms")
transfer = size * 8 / 400e9 * 1000

for title, rate, prompt, out in (("Long prompts, short answers (4,000 in, 150 out), 4 requests/s", 4, 4000, 150),
                                 ("Short prompts, long answers (200 in, 600 out), 4 requests/s", 4, 200, 600)):
    print("\n" + title)
    a = make_requests(rate, prompt, out); colocated(a); report("2 colocated", a)
    b = make_requests(rate, prompt, out); disaggregated(b, transfer * prompt / 4000); report("1 prefill + 1 decode", b)
```

Output:

```text
Check: 512 tokens on OPT-66B = 1.12 GiB
KV cache for a 4,000-token prompt (80 layers, width 8,192, 16-bit): 10.5 GB
  over 25 Gb Ethernet:   3355 ms
  over 400 Gb RDMA   :    210 ms

Long prompts, short answers (4,000 in, 150 out), 4 requests/s
  2 colocated          TTFT p90     289 ms | TPOT p90  42.4 ms | worst 1% gap   224 ms | SLO met  79.6%
  1 prefill + 1 decode TTFT p90     772 ms | TPOT p90  25.7 ms | worst 1% gap    24 ms | SLO met  95.6%

Short prompts, long answers (200 in, 600 out), 4 requests/s
  2 colocated          TTFT p90      61 ms | TPOT p90  29.0 ms | worst 1% gap    38 ms | SLO met 100.0%
  1 prefill + 1 decode TTFT p90      10 ms | TPOT p90  43.9 ms | worst 1% gap    46 ms | SLO met  34.0%
```

Walking through it:

1. The three constants are the whole hardware model. Prefill costs 0.05 ms per prompt token. A decode step costs 20 ms plus a little per request in the batch.
2. `make_requests` creates Poisson arrivals, meaning requests arrive at random at a steady average rate.
3. `run_gpu` is one GPU's loop. Each turn it runs one decode step for everyone in `running`, and admits at most one new request. If `prefill_here` is true, the new prompt's cost is added to that same step. That one line is the interference.
4. `colocated` splits the requests between two ordinary GPUs. `disaggregated` sends all of them through a prefill-only GPU, adds the transfer time, then through a decode-only GPU.
5. `report` computes TTFT, TPOT, the worst 1% of gaps between tokens, and the share of requests meeting both a 1-second TTFT target and a 40 ms TPOT target.
6. `kv_bytes` is the KV cache size: two tensors (keys and values) per layer, per token. The check reproduces DistServe's figure of about 1.13 GB for 512 tokens on OPT-66B.
7. A 4,000-token cache for the model assumed here is 10.5 GB. That takes 3.4 seconds over 25 Gb Ethernet and 0.2 seconds over a 400 Gb RDMA link.
8. **Long prompts, short answers.** Colocated, the worst gaps between tokens reach 224 ms. Split, they stay at 24 ms, and far more requests meet the target. The cost is TTFT: one prefill GPU is busier than two shared ones.
9. **Short prompts, long answers.** The result reverses. The prefill GPU sits almost idle while the single decode GPU is overloaded, and only 34% of requests meet the target. The colocated pair meets it every time.

The second case is the important caution. Disaggregation fixes interference, and it also removes the freedom to use any GPU for any work.

## The cost of moving the KV cache

### How big it is

The cache grows with layers, width and prompt length. See [KV caching](../02-inference-optimisation/kv-caching.md) for the formula.

- DistServe: 1.13 GB for a 512-token request on OPT-66B. At 10 requests per second that is 90 Gb/s of network traffic.
- Models with grouped-query attention store far fewer numbers per token, so their caches are several times smaller.

### How systems hide it

| System | Reported overhead | How |
|---|---|---|
| DistServe | Under 0.1% of total latency on OPT-175B, and under 30 ms for over 95% of requests | Places a request's prefill and decode GPUs on the same server when the network is slow, so the transfer uses NVLink |
| Splitwise | 0.8% of end-to-end latency. Second token delayed by 16.5%, against 64% for a naive transfer | Sends each layer's cache as soon as that layer finishes, overlapping with the rest of prefill |
| Mooncake | Not given as a single figure | Streams layer by layer during prefill, over GPUDirect RDMA |

The pattern: start sending before prefill finishes, and use the fastest link available. [GPUDirect RDMA](../01-compute-fundamentals/interconnects.md) lets the network card read GPU memory directly.

The user only notices the transfer in one place: the gap between the first and second token.

## Four papers that established it

| System | Date | Main contribution | Headline result |
|---|---|---|---|
| [Splitwise](https://arxiv.org/pdf/2311.18677) | November 2023 | Measured the two phases on production traces. Proposed separate prompt and token machine pools, plus a mixed pool for bursts | 2.15 times the throughput of an all-A100 baseline at the same power and cost |
| [DistServe](https://arxiv.org/pdf/2401.09670) | January 2024 | Framed the goal as goodput, and searched for the best GPU allocation and parallelism per phase | Up to 7.4 times more requests, or 12.6 times tighter latency targets |
| [TetriInfer](https://arxiv.org/pdf/2401.11181) | January 2024 | Fixed-size prefill chunks, plus a predictor of answer length to schedule decode | 97% better average TTFT on short-prompt, long-answer workloads |
| [Mooncake](https://arxiv.org/pdf/2407.00079) | 2024 | Built the scheduler around where KV caches already are. Production system at Moonshot AI | About 75% more requests within targets on real traces |

**Goodput** is the key idea from DistServe. It is the highest request rate at which a set share of requests (for example 90%) still meets the latency targets. Raw throughput counts tokens whether or not anyone was kept waiting. More on this in [serving engines compared](serving-engines-compared.md).

These are each paper's own results against its own baselines, on 2023-era hardware and models.

## Matching hardware to phase

Once the phases are apart, each pool can be different.

- **Different GPUs.** Splitwise suggests newer, compute-heavy GPUs for prompts and older or power-capped GPUs for tokens.
- **Different parallelism.** The [llm-d](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation) default for one model runs prefill on 1 GPU and decode on 4 GPUs with tensor parallelism.
- **Different counts.** The ratio is written xPyD: x prefill workers to y decode workers. For a workload of 8,000 tokens in and 1,000 out, benchmark recipes used ratios such as 4P1D and 7P2D ([InferenceX v2](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)).

The right ratio follows the workload. Long prompts need more prefill workers, long answers more decode workers. The simulation shows what a wrong ratio costs.

## How current software does it

As of December 2026.

### NVIDIA Dynamo

Dynamo is an orchestration layer that sits above an engine (vLLM, SGLang or TensorRT-LLM). Its [documentation](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving) describes the flow:

1. A prefill router picks a prefill worker, by load and by how much of the prompt that worker already has cached.
2. The prefill worker computes the cache and returns a small description of where it lives.
3. The router attaches that description to the request and sends it to a decode worker.
4. The decode worker pulls the cache directly, GPU to GPU.

The transfer library is **NIXL**. According to its [overview](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl.md), it moves KV caches and other tensors between GPU memory, host memory and storage, over the fastest path available: NVLink, RDMA or TCP. It carries only the bytes. The decision of what to move travels separately.

### SGLang

[SGLang's documentation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md) gives the same motivation: prefill batches interrupt decode batches. A server is started with `--disaggregation-mode prefill` or `--disaggregation-mode decode`, and a router sits in front. The transfer backend is selectable, with Mooncake's transfer engine as the default and NIXL as an option.

### vLLM

vLLM marks the feature [experimental](https://docs.vllm.ai/en/stable/features/disagg_prefill/). Its documentation is unusually direct about the limits:

- It helps tune TTFT and inter-token latency separately.
- It helps control tail inter-token latency.
- "Disaggregated prefill DOES NOT improve throughput."

It also notes that chunked prefill with a suitable chunk size can achieve a similar effect on tail latency.

### llm-d

llm-d is a Kubernetes-based stack built around vLLM and SGLang. Its [guide](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation) schedules every request twice, once to a prefill pod and once to a decode pod. NIXL is the default transfer path. It works over TCP, but RDMA is "highly recommended" for production.

## The cheaper alternative: chunked prefill

Before splitting a fleet, there is a simpler fix on a single GPU.

**Chunked prefill** cuts a long prompt into pieces and processes one piece per step. No step is ever very long, so decode users see a small, steady slowdown instead of a freeze. vLLM enables it by default where possible ([vLLM V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide/)).

It reduces interference. It does not remove it, and it does not let the phases use different hardware.

![Diagram: three timelines of 700 ms, with a dot whenever the users get a token. With the whole prompt in one step, one gap lasts 225 ms. With the prompt in 16 chunks, sixteen steps last 37.5 ms each. With the prompt on another GPU, every step lasts 25 ms.](../../visuals/diagrams/hardware-engineering/05-serving-systems/chunked-prefill.svg)

Diagram: the same 4,000-token prompt arrives at 50 ms in each row. Compare the longest wait between two tokens (yellow). The timings are the note's: 25 ms per decode step, plus 0.05 ms for each prompt token in it. The 16 chunks of 250 tokens are my choice. A step does both jobs at once, but they are drawn one after the other. The new request's answer is left out. Source: [disaggregated_prefill_and_decode_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/disaggregated_prefill_and_decode_diagrams.py).

## When it helps and when it hurts

| Situation | Disaggregate? | Why |
|---|---|---|
| Long prompts, strict limits on token gaps | Yes | Interference is the main problem |
| Large fleet with a stable traffic mix | Yes | Pools can be sized and specialised |
| Fast network (RDMA or NVLink) between workers | Yes | Transfer is cheap |
| Short prompts | Usually not | Little interference to remove, and transfer is pure overhead |
| A few GPUs in total | Usually not | A fixed split wastes whichever pool is idle |
| Traffic mix that swings through the day | With care | Needs a mixed pool or autoscaling to rebalance |
| Only ordinary Ethernet and TCP | Usually not | Seconds of transfer per long prompt |
| Maximising raw throughput only | No | It targets latency, as vLLM states |

TetriInfer reports its own losing case. For long-prompt, short-answer workloads it still improved latency, but used 43% more resources, and vLLM was 14% better on performance per dollar.

That is the same workload where the toy simulation showed the clearest latency gain. Steadier latency and lower cost are separate questions.

Two practical details:

- Some systems decide per request. With vLLM, llm-d can disaggregate conditionally, because a vLLM decode worker can also run a prefill itself.
- [Prompt caching](../02-inference-optimisation/prompt-and-prefix-caching.md) interacts with routing. A cached prefix is only useful on the worker that holds it, so routers weigh cache overlap against load.

## Trade-offs

| Gain | Cost |
|---|---|
| Steady token gaps | Extra latency before the second token |
| Each phase tuned and scaled separately | Two pools to size, and a ratio to get wrong |
| Hardware matched to phase | Needs a fast network between pools |
| Higher goodput under strict targets | A router, a transfer library, and more ways to fail |

## Common confusions

- **"Disaggregation makes the model faster."** No single request computes faster. It stops requests from slowing each other down.
- **"It raises throughput."** It raises goodput under latency targets. Raw throughput can stay the same or fall.
- **"The KV transfer makes it impractical."** With RDMA and layer-by-layer streaming, the papers report overheads of a few percent or less. Over slow Ethernet, it does become impractical.
- **"Prefill produces no output."** The prefill pass ends by producing the first token. The decode worker takes over from the second.
- **"It is the same as tensor parallelism."** Tensor parallelism splits one layer's work across GPUs. Disaggregation splits the two phases of a request across GPUs. They combine freely.
- **"Disaggregated always refers to prefill and decode."** The word is also used for separating KV cache storage from GPUs, covered in [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md).

## Related concepts

- [KV caching](../02-inference-optimisation/kv-caching.md): what is being transferred.
- [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md): continuous batching, where the interference comes from.
- [Serving engines compared](serving-engines-compared.md): the engines that implement this, and the metrics.
- [Interconnects](../01-compute-fundamentals/interconnects.md): RDMA and GPUDirect, which make the transfer cheap.
- [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md): cache-aware routing.
- [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md): storing caches off the GPU.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): compute-bound versus bandwidth-bound.
- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): chips specialised for one phase.
- [Scheduling and service levels](scheduling-and-service-levels.md): the latency targets that motivate the split.
- [Inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md): hardware built for the decode phase alone.

## Sources

- Patel et al. (2023), [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/pdf/2311.18677)
- Zhong et al. (2024), [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/pdf/2401.09670)
- Hu et al. (2024), [Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads](https://arxiv.org/pdf/2401.11181)
- Qin et al. (2024), [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/pdf/2407.00079)
- Hao AI Lab (2024), [Throughput is Not All You Need: Maximizing Goodput in LLM Serving using Prefill-Decode Disaggregation](https://haoailab.com/blogs/distserve/)
- NVIDIA, [Dynamo documentation: Disaggregated Serving](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving)
- NVIDIA, [Dynamo documentation: NIXL Overview](https://docs.nvidia.com/dynamo/v1.8.0/knowledge-base/modular-components/nixl.md)
- SGLang documentation, [PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md)
- vLLM documentation, [Disaggregated Prefilling (experimental)](https://docs.vllm.ai/en/stable/features/disagg_prefill/)
- vLLM documentation, [vLLM V1 guide](https://docs.vllm.ai/en/latest/usage/v1_guide/)
- llm-d documentation, [Deploy Prefill/Decode Disaggregation](https://llm-d.ai/docs/well-lit-paths/foundations/pd-disaggregation)
- SemiAnalysis (2026), [InferenceX v2: NVIDIA Blackwell vs AMD vs Hopper](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)
