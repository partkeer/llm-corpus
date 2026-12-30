# Scheduling and service levels

## In one sentence

Scheduling is deciding which waiting request gets the next free slot on which machine, and service levels are the latency promises that decision has to keep; together they determine how much real traffic a fixed set of GPUs can carry.

## Why it matters

- **The same hardware carries very different loads.** Published schedulers report roughly doubling the traffic a GPU can serve within its latency targets, with no change to the model or the chip.
- **Latency is mostly queueing once a system is busy.** Above about 80% load, time spent waiting grows much faster than load does.
- **Requests are wildly unequal.** One user asks for a one-word answer, another for a 4,000-token essay. Serving them in arrival order makes the short request wait behind the long one.
- **GPUs are slow to add.** A new copy of a model takes tens of seconds to minutes to start, so scaling decisions must be made before the queue is long.
- **Shared services need fairness.** Without it, one heavy client degrades everyone.

## The targets: service levels

Three terms from operations practice:

| Term | Meaning | Example |
|---|---|---|
| Service level indicator (SLI) | A measured quantity | Time to first token for each request |
| Service level objective (SLO) | A target for that quantity | 95% of requests see a first token within 500 ms |
| Service level agreement (SLA) | A contract with consequences if the target is missed | Service credits |

For LLMs the indicators are the ones defined in [Serving engines compared](serving-engines-compared.md):

- **Time to first token (TTFT)**: how long before anything appears. Covers queueing plus [prefill](../02-inference-optimisation/kv-caching.md).
- **Time per output token (TPOT)**: the gap between tokens once streaming starts.
- **End-to-end time**: matters for callers that wait for the whole answer, such as tool-using agents.

![Diagram: Two timelines. In the first, one request waits in a queue, goes through prefill and then produces ten evenly spaced tokens, with brackets for time to first token, inter-token latency and end-to-end latency. In the second, four overlapping requests share the GPU, and a frame picks out a stretch of time in which 11 tokens arrive.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/request-timeline.svg)

Diagram: the three indicators on one request's timeline. Waiting in the queue delays the first token, and slow decode steps widen the gaps between later ones (yellow), so each needs its own target. The gap is labelled inter-token latency here. In the lower half four requests share one GPU, and throughput counts the tokens of all of them. The times are made up. Source: [inference_arithmetic_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/inference_arithmetic_diagrams.py).

Two properties make LLM targets unusual:

- **They are per stage.** A request can meet its TTFT target and then miss its TPOT target, or the reverse. The [SLOs-Serve paper](https://arxiv.org/html/2504.08784) (Chen et al., 2025) treats these as separate prefill-stage and decode-stage objectives.
- **They are stated as percentiles.** A mean hides the slow tail. Targets are usually set at the 90th, 95th or 99th percentile.

What counts as good enough depends on the application. Meta's [autoscaling guide for self-hosted Llama models](https://dev.meta.ai/llama/docs/deployment/autoscaling) (read December 2026) suggests, for interactive use, TTFT under 500 ms and 20 to 50 tokens per second per user.

**Goodput** joins throughput to targets: it is the highest request rate at which a chosen share of requests (say 90%) still meet their targets. It is the number a scheduler should be judged on. See [Disaggregated prefill and decode](disaggregated-prefill-and-decode.md) for where the term comes from.

## Why queues form

### Load and waiting

Take a system with $c$ slots, each finishing requests at rate $\mu$, and requests arriving at rate $\lambda$. Its **utilisation** is

$$\rho = \frac{\lambda}{c\,\mu}$$

A queue is stable only when $\rho < 1$. But waiting starts long before that, because arrivals are random and bunch up.

For the textbook case (random arrivals, random service times), the [Erlang C formula](https://en.wikipedia.org/wiki/M/M/c_queue) gives the probability $C$ that an arriving request finds all slots busy, and the mean time in the queue:

$$W_q = \frac{C}{c\,\mu - \lambda}$$

Two lessons come out of it, both shown numerically in the worked example below:

- **Waiting explodes near full load.** With one slot, mean waiting is $\rho/(1-\rho)$ service times: 1 at 50% load, 9 at 90%, 19 at 95%.
- **Pooling helps a great deal.** Many slots sharing one queue wait far less than the same slots each with their own queue.

This is why a serving fleet cannot be planned to run at 100% utilisation and still be responsive. The gap is the price of low latency, and it is a main term in [Inference economics](inference-economics.md).

![Animation: waiting time against load for a single server](../../visuals/gifs/hardware-engineering/05-serving-systems/queueing-knee.gif)

Animation: one server with requests arriving at random. The load steps through 50%, 80%, 90% and 95%, and the work waiting ahead of a new request grows from 1 service time to 4, 9 and 19. The dot traces the curve load / (1 - load), which turns sharply upwards near full load. Source: [scheduling_and_service_levels.py](../../visuals/src/hardware-engineering/05-serving-systems/scheduling_and_service_levels.py).

![Diagram: a line plot of mean wait, in service times, against load from 50% to 95%. The line for 1 slot climbs steeply to 19. The lines for 4, 16 and 64 slots stay far lower and end at 4.457, 0.975 and 0.184. The line for 64 slots lies almost on the zero line.](../../visuals/diagrams/hardware-engineering/05-serving-systems/pooled-queues.svg)

Diagram: compare the four ends at 95% load. Every slot is equally busy, but one slot alone keeps a request waiting for 19 service times, and 64 slots behind one queue (yellow) for less than a fifth of one. In a large pool, some slot is nearly always about to come free. The curves use the Erlang C formula above, and each slot serves one request at a time. Source: [scheduling_and_service_levels_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/scheduling_and_service_levels_diagrams.py).

### What makes LLM queues different

**A slot is not a fixed thing.** With [continuous batching](../02-inference-optimisation/batching-and-paged-attention.md), a GPU serves many requests at once, and the limit is memory for the [KV cache](../02-inference-optimisation/kv-caching.md), not a count. A long conversation takes more room than a short one.

**Adding a request slows the others.** Each extra request in the batch lengthens every decode step a little. So admitting work trades TTFT for the new request against TPOT for the ones already running.

**Service time is unknown in advance.** The system knows the prompt length on arrival but not how long the answer will be. [Zheng et al. (2026)](https://arxiv.org/html/2604.00499v1) observe that output length follows a heavy-tailed distribution, and that the same prompt run repeatedly gives different lengths because sampling is random.

**Prefill and decode compete.** A long prompt arriving mid-stream can stall token generation for everyone in the batch unless it is processed in chunks.

## Deciding the order

![Diagram: three rows show one slot working through the same eight requests over 49 seconds. First come, first served puts client B's two short requests fourth and last, and they finish after 36.75 seconds on average. Shortest first serves them first, at 0.75 seconds. Fair by client serves them after one long request, at 8.75 seconds.](../../visuals/diagrams/hardware-engineering/05-serving-systems/ordering-policies.svg)

Diagram: one slot serves the same eight requests in three orders. All eight are waiting at the start. Moving client B's two half-second requests (yellow) forward saves them up to 36 seconds on average, and delays each long request from client A by a second at most (my arithmetic). The total work never changes. The queue is the toy from the worked example, and a real engine would overlap the requests. Source: [scheduling_and_service_levels_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/scheduling_and_service_levels_diagrams.py).

### First come, first served

Requests are served in arrival order. It is simple, and it is the default in popular engines.

Its weakness is **head-of-line blocking**: a long request at the front delays every short request behind it. With heavy-tailed lengths, this happens constantly.

### Shortest job first

If lengths were known, serving the shortest first would minimise mean waiting. They are not known, so systems predict them:

- Earlier systems trained a small classifier to predict one output length per request, or only to rank requests by likely length.
- [Zheng et al. (2026)](https://arxiv.org/html/2604.00499v1) argue a single predicted number is the wrong object, since length is random. They predict a distribution per request and schedule on that, reporting 2.31 times lower per-token latency online and 1.42 times higher throughput offline against three baselines.

The risk is **starvation**: under high load, a steady stream of short requests can keep a long one waiting indefinitely. Practical versions add ageing, so that time spent waiting raises a request's priority. Zheng et al. include such a term.

### Priorities and tiers

Not all traffic is equally urgent. A chat user is waiting; a nightly summarisation job is not. Systems express this as priority classes.

- The [GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) (read December 2026) gives each workload a numeric priority. It queues requests by priority, and under pressure drops requests with priority below 0 first, returning a 429 error.
- Commercial APIs sell the same idea as price tiers. [OpenAI's flex processing](https://developers.openai.com/api/docs/guides/flex-processing) charges batch rates "in exchange for slower responses and occasional resource unavailability", returning a 429 with code `flex_unavailable` when there is no spare capacity. Its [Fast mode](https://developers.openai.com/api/docs/guides/priority-processing) charges more for faster and more consistent responses. Both pages were read in December 2026.

Lower tiers are how a provider fills the spare capacity that queueing theory forces it to keep. Urgent traffic gets the headroom; patient traffic gets whatever is left.

### Fairness between clients

Arrival-order service has no **isolation**: a client that sends a flood of requests takes most of the capacity.

The common fix is a rate limit, such as requests per minute per client. [Sheng et al. (2023)](https://arxiv.org/html/2401.00588v1) point out its flaw: a client "will be restricted even if the system is underutilized", which wastes scarce GPUs.

Their **Virtual Token Counter** borrows fair queueing from networking:

1. Keep a counter per client of service received so far.
2. Measure service in tokens, not requests, since requests differ hugely in size. Input and output tokens are weighted differently, reflecting that output tokens cost more.
3. When a slot frees up, admit a request from the waiting client with the smallest counter.
4. When a client returns after being idle, lift its counter to the current minimum, so it cannot bank unused credit and then flood the system.

The scheduler is **work-conserving**: if anyone is waiting and there is room, it serves them. The paper proves a bound of 2 times on the service difference between two clients that both have work queued.

It does not preempt. Once a request is in the batch it runs to completion, so fairness is enforced at admission.

### Admission control and shedding

When load exceeds capacity, something must give. The choices are:

| Choice | Effect |
|---|---|
| Queue everything | All requests get slower; many miss targets; some time out anyway |
| Reject early | Some requests fail fast with a clear error; the rest meet targets |
| Degrade | Route to a smaller model or shorter output limit (see [Model routing and cascades](../02-inference-optimisation/model-routing-and-cascades.md)) |

SLOs-Serve takes the second route with a planner: it admits a request only if it can find a schedule in which that request and all already-admitted ones meet their targets, and declined requests get best-effort service or go to another replica. It reports 2.2 times higher per-GPU capacity on average than prior systems (vLLM, Sarathi-Serve and DistServe) across six application scenarios. As with all results in this section, those are the authors' own measurements.

## Deciding the machine: routing

With several replicas, a request must be sent to one of them. Ordinary load balancers rotate through servers in turn or pick the one with fewest connections. For LLMs that ignores three things that matter:

- **How loaded each replica really is.** Queue length and KV-cache memory in use vary widely between replicas with the same number of connections.
- **What each replica has cached.** A replica that already holds this conversation's prefix can skip most of prefill (see [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md)).
- **Which adapters are loaded.** See [Multi-tenant serving](multi-tenant-serving.md).

The Kubernetes [Gateway API Inference Extension](https://kubernetes.io/blog/2025/06/05/introducing-gateway-api-inference-extension/) (2025) adds an endpoint picker that reads such metrics from each model server. Google's managed version scores servers on KV-cache utilisation, pending queue depth, length of prefix-cache match, and adapter affinity.

![Diagram: one request can go two ways. Taking turns sends it to replica 2, which has six requests queued, 90% of its cache in use, no stored prefix and no adapter, so it reads everything again. The endpoint picker sends it to replica 3, which has two queued and 60% in use, but holds this conversation and the adapter, so it reads only the new part.](../../visuals/diagrams/hardware-engineering/05-serving-systems/endpoint-picker.svg)

Diagram: two routing rules choose for the same request. Replica 2 is next in line, so taking turns picks it without looking at its state. The endpoint picker compares all three and chooses replica 3, which already holds this conversation (yellow), although replica 1 has no queue at all. The queues and percentages are made up. With a longer queue at replica 3, the choice could change. Source: [scheduling_and_service_levels_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/scheduling_and_service_levels_diagrams.py).

The project's own test, on 10 replicas of a Llama 2 model on H100s, found throughput on par with a plain Kubernetes service and "significantly lower p90 latency at higher QPS (500+)".

These signals pull in different directions. Sending every request with a shared prefix to one replica maximises cache hits and overloads that replica. Routers therefore combine scores instead of following any single one.

## Autoscaling

Autoscaling adds replicas when load rises and removes them when it falls.

### What to scale on

[Google's GKE guidance](https://docs.cloud.google.com/kubernetes-engine/docs/best-practices/machine-learning/inference/autoscaling) (read December 2026) is specific:

| Signal | Use it when | Note |
|---|---|---|
| Queue size | Optimising throughput and cost within a latency target | Start with a threshold of 3 to 5 and raise it until latency reaches the target |
| Batch size (requests in flight) | Latency targets tighter than queue-based scaling can reach | Scales before a queue forms |
| GPU utilisation | Not recommended | It measures the share of time the GPU is active, not how much work is done |

The last row is the point made in [Profiling and utilisation](../03-gpu-kernels/profiling-and-utilisation.md): a GPU serving one request and a GPU serving fifty can both read as busy. Meta's guide agrees: it says inference workloads typically show 80 to 95% utilisation even under normal load, and it calls queue depth the most reliable signal.

### The cold-start problem

Scaling up is slow. The new replica must obtain the weights, load them, and warm up (see [Model file formats and loading](model-file-formats-and-loading.md)). Meta's guide gives rough stages for a 70B model: 30 to 60 seconds from storage to host memory, 60 to 120 seconds from there to GPU memory, and 10 to 30 seconds of initialisation.

![Diagram: a timeline for starting Llama 3.2 3B in vLLM, with one row per step. Fetching the file is drawn as an untimed box. Then come framework bootstrap at 7.89 seconds, tokeniser at 0.29, model loading with 0.92 for the weights, torch.compile at 8.53, KV cache profiling at 1.52 and CUDA graph capture at 1.00. The model is ready at 20.32 seconds.](../../visuals/diagrams/hardware-engineering/05-serving-systems/cold-start-stages.svg)

Diagram: a small model, Llama 3.2 3B, starting in vLLM on one H100. The files were already in main memory and the compiled code was cached, and it still took 20 seconds. The weights (yellow) are under one second of that, so faster storage would not help here. With a 70B model the weights take far longer, as Meta's figures above show. The times are in Figure 2 and section 2.2 of ["Breaking the Ice"](https://arxiv.org/html/2606.07362), and the sums per step are mine. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

During that time the existing replicas absorb the surge. The mitigations all cost something:

| Mitigation | Cost |
|---|---|
| Scale earlier (lower thresholds) | More replicas running on average |
| Keep warm standby replicas | Idle GPUs; the guide notes this can double infrastructure cost |
| Keep weights on local fast storage | Storage on every node; the guide estimates 50 to 70% less loading time than object storage |
| Shed or defer low-priority traffic during the gap | Some requests fail or wait |

Scaling down has its own trap: removing a replica throws away its caches and any conversations pinned to it. Scale-down is therefore usually delayed longer than scale-up.

## A worked example

The code is a toy in two parts. Part A evaluates the Erlang C formula. Part B replays one fixed queue of eight requests under three ordering policies, on a single slot with no batching.

```python
# Toy example: (A) how queueing delay grows with utilisation, using the Erlang C formula,
# and (B) how the order of service changes who waits. Not a model of a real engine.
from math import factorial

# ---------- Part A: waiting time against utilisation ----------
def erlang_c(c, a):
    """Probability that an arriving request must queue. c servers, offered load a = lambda/mu."""
    rho = a / c
    top = a**c / factorial(c) / (1 - rho)
    return top / (sum(a**k / factorial(k) for k in range(c)) + top)

def mean_wait(c, rho):
    """Mean time in queue, in units of one mean service time."""
    a = rho * c
    return erlang_c(c, a) / (c * (1 - rho))

print("Mean queueing delay, as a multiple of the mean service time")
print(f"{'utilisation':<12}" + "".join(f"{f'{c} slots':>11}" for c in (1, 4, 16, 64)))
for rho in (0.50, 0.70, 0.80, 0.90, 0.95):
    print(f"{rho:<12.0%}" + "".join(f"{mean_wait(c, rho):>11.3f}" for c in (1, 4, 16, 64)))

# ---------- Part B: service order ----------
# One slot generating 100 tokens/s. All requests are already waiting at time zero.
# Client A sent six long requests; client B sent two short ones, slightly later.
SPEED = 100
queue = [("A", 800), ("A", 800), ("A", 800), ("B", 50), ("A", 800), ("A", 800), ("A", 800), ("B", 50)]

def run(order):
    t, done = 0.0, []
    for client, tokens in order:
        t += tokens / SPEED
        done.append((client, t))
    return done

def fcfs(q):
    return list(q)

def shortest_first(q):
    return sorted(q, key=lambda r: r[1])           # stable: ties keep arrival order

def fair(q):
    """Virtual-token-counter idea: always serve the client that has received least so far."""
    served, pending, order = {"A": 0, "B": 0}, list(q), []
    while pending:
        client = min({c for c, _ in pending}, key=lambda c: (served[c], c))
        req = next(r for r in pending if r[0] == client)
        pending.remove(req)
        served[client] += req[1]
        order.append(req)
    return order

print()
print(f"{'policy':<16}{'mean finish':>12}{'A mean':>9}{'B mean':>9}{'B worst':>9}")
for name, policy in (("first come", fcfs), ("shortest first", shortest_first), ("fair by client", fair)):
    done = run(policy(queue))
    mean = sum(t for _, t in done) / len(done)
    a = [t for c, t in done if c == "A"]
    b = [t for c, t in done if c == "B"]
    print(f"{name:<16}{mean:>10.2f} s{sum(a)/len(a):>7.2f} s{sum(b)/len(b):>7.2f} s{max(b):>7.2f} s")
```

Output:

```text
Mean queueing delay, as a multiple of the mean service time
utilisation     1 slots    4 slots   16 slots   64 slots
50%               1.000      0.087      0.001      0.000
70%               2.333      0.357      0.027      0.000
80%               4.000      0.746      0.095      0.004
90%               9.000      1.969      0.370      0.049
95%              19.000      4.457      0.975      0.184

policy           mean finish   A mean   B mean  B worst
first come           30.38 s  28.25 s  36.75 s  49.00 s
shortest first       21.94 s  29.00 s   0.75 s   1.00 s
fair by client       23.81 s  28.83 s   8.75 s   9.00 s
```

Walking through it:

1. **`erlang_c` is the textbook formula.** Given $c$ slots and an offered load $a = \lambda/\mu$, it returns the probability that a new arrival has to queue.
2. **`mean_wait` converts that to a delay.** Dividing by $c(1-\rho)$ gives mean time in the queue, measured in mean service times, so the table is independent of how long a request actually takes.
3. **Read the first table down a column.** With one slot, waiting goes from 1 service time at 50% load to 19 at 95%. The curve is not a straight line.
4. **Read it across a row.** At 80% load, one slot waits 4 service times, 16 slots wait 0.095, and 64 slots wait 0.004. Larger pools can run hotter for the same delay. This is one reason large providers have a cost advantage.
5. **Part B sets up an unfair queue.** Client A has six 800-token requests; client B has two 50-token requests, both stuck behind A's.
6. **First come, first served** makes B's second request finish at 49 seconds, although it needs half a second of work.
7. **Shortest first** runs B's requests immediately. Mean finishing time falls from 30.38 to 21.94 seconds, and A's mean barely moves (28.25 to 29.00 seconds). Short jobs gain a lot; long jobs lose little.
8. **Fair by client** picks the client that has received least service. One of A's requests runs first, then both of B's, because B has still received far less. B's mean is 8.75 seconds: worse than shortest-first, but it needed no knowledge of lengths and cannot be gamed by splitting a long job into short ones.
9. **What the toy leaves out.** Real engines batch, so requests overlap instead of running one at a time, and lengths are not known. The ordering effects are the same in kind but smaller in size.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| First come, first served | Simple, predictable, no starvation | Head-of-line blocking; no isolation |
| Shortest job first | Lowest mean latency | Needs length prediction; can starve long requests |
| Priority tiers | Urgent traffic protected; spare capacity sold | Low tiers see failures and delays |
| Token-based fair queueing | Isolation without idle capacity | Extra bookkeeping; no help within one client |
| Rate limits | Very simple isolation | Wastes capacity when the system is quiet |
| Admission control | Admitted requests meet targets | Some requests are refused |
| Cache-aware routing | Fewer repeated prefills | Can pile load onto one replica |
| Aggressive autoscaling | Short queues | More idle replicas |
| Scale to zero | No cost when idle | Full cold start for the first request |

## Common confusions

**"High GPU utilisation means it is time to scale."** The number shows that the GPU is active, not that it is full. Queue length and requests in flight are the useful signals.

**"Running at 95% load is efficient."** It is efficient in tokens per GPU-hour and poor in latency. Whether that is right depends on whether anyone is waiting for the answer.

**"Throughput and goodput are the same."** Throughput counts all tokens produced. Goodput counts only requests that met their targets. A system can raise the first while lowering the second.

**"Fairness means equal requests per client."** Requests differ by orders of magnitude in cost. Fair schedulers count tokens, weighted by stage.

**"An SLO on average latency is enough."** Users experience the tail. A mean of 300 ms is compatible with one request in twenty taking several seconds.

**"A better scheduler makes the GPU faster."** It changes who waits and how much traffic meets its targets. The tokens per second of a full batch are unchanged.

## Related concepts

- [Serving engines compared](serving-engines-compared.md): definitions of TTFT, TPOT and the engines that implement these policies.
- [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md): continuous batching, the mechanism every scheduler here sits on.
- [Disaggregated prefill and decode](disaggregated-prefill-and-decode.md): goodput, and separating the two stages so they stop competing.
- [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md): why routing by cache content pays.
- [Model file formats and loading](model-file-formats-and-loading.md): what a cold start consists of.
- [Multi-tenant serving](multi-tenant-serving.md): sharing one fleet among many models and customers.
- [Inference economics](inference-economics.md): what the idle headroom costs.
- [Model routing and cascades](../02-inference-optimisation/model-routing-and-cascades.md): choosing a model, as opposed to a replica.
- [Profiling and utilisation](../03-gpu-kernels/profiling-and-utilisation.md): what the utilisation number does and does not show.
- [Inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md): hardware for latency targets that batching cannot meet.

## Sources

- Sheng et al. (2023), [Fairness in Serving Large Language Models](https://arxiv.org/html/2401.00588v1)
- Zheng et al. (2026), [Scheduling LLM Inference with Uncertainty-Aware Output Length Predictions](https://arxiv.org/html/2604.00499v1)
- Chen et al. (2025), [SLOs-Serve: Optimized Serving of Multi-SLO LLMs](https://arxiv.org/html/2504.08784)
- Kubernetes (2025), [Introducing Gateway API Inference Extension](https://kubernetes.io/blog/2025/06/05/introducing-gateway-api-inference-extension/)
- Google Cloud, [About GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/about-gke-inference-gateway) (read December 2026)
- Google Cloud, [Best practices for autoscaling LLM inference workloads with GPUs on GKE](https://docs.cloud.google.com/kubernetes-engine/docs/best-practices/machine-learning/inference/autoscaling) (read December 2026)
- Meta, [Autoscaling self-hosted Llama models](https://dev.meta.ai/llama/docs/deployment/autoscaling) (read December 2026)
- OpenAI, [Flex processing](https://developers.openai.com/api/docs/guides/flex-processing) and [Fast mode](https://developers.openai.com/api/docs/guides/priority-processing) (read December 2026)
- Wikipedia, [M/M/c queue](https://en.wikipedia.org/wiki/M/M/c_queue) (Erlang C formula)
