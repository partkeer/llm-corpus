# Inference economics

## In one sentence

The cost of a generated token is the hourly cost of the hardware divided by how many useful tokens it produces in that hour, so almost everything that determines price comes down to three things: what the hardware costs, how fast it runs, and how much of the time it is actually busy.

## Why it matters

- **It connects engineering to money.** Every optimisation in this corpus raises tokens per second, lowers hardware needed, or raises utilisation. This note shows what each is worth.
- **The same GPU can cost 10 to 30 times more per token** depending on load. Utilisation is the largest factor and the one most often left out.
- **Prices fall fast.** The price of a fixed level of capability has fallen by roughly an order of magnitude per year. Decisions that look sensible at today's price may not in a year.
- **It explains API price lists.** Why output tokens cost more than input, why cached input is nearly free, why batch jobs are half price: each follows from how the hardware is used.
- **It decides build or buy.** Renting GPUs beats paying per token only above a certain steady volume.

Prices in this note are as of December 2026 and will date quickly. The structure will not.

## The basic equation

$$\text{cost per million tokens} = \frac{\text{hardware cost per hour}}{\text{tokens per second} \times 3600 \times \text{utilisation}} \times 10^6$$

Three levers:

| Lever | What moves it |
|---|---|
| Hardware cost per hour | Chip price, power, datacentre, financing, or the rental rate |
| Tokens per second | Model size, batching, quantisation, kernels, caching |
| Utilisation | Traffic pattern, latency targets, scheduling, sharing |

The rest of the note takes them in turn.

## Lever 1: what an hour of hardware costs

### Renting

The simplest number is a market rental rate. One price index, [Ornn's OCPI-H100](https://data.ornn.com/markets/h100-sxm), put an H100 at \$2.62 per GPU-hour on 28 December 2026.

Things to know about such figures:

- **Posted and paid prices differ.** The same page shows posted on-demand rates at four GPU clouds from 33% to 135% above the index. The index is described as a volume-weighted average of actual transactions.
- **They move.** The index had fallen 16.3% in thirty days.
- **The source is a vendor.** Ornn also sells reserved GPU capacity priced against its own index. Treat the figure as indicative.
- **Terms matter.** On-demand, reserved for a year, and interruptible capacity are priced very differently.

### Owning

An owner's hourly cost is the **total cost of ownership (TCO)** spread over the hardware's useful life:

- The chips, servers and networking, written off over a few years.
- Electricity, including cooling overhead (see [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md)).
- The building, staff, and cost of capital.

The capital part dominates, which is why idle hardware is so expensive: most of the cost is incurred whether or not tokens are produced.

Comparing chips fairly means dividing throughput by cost. The [InferenceMAX benchmark](https://newsletter.semianalysis.com/p/inferencemax-open-source-inference) (SemiAnalysis, 2025) does this, and gives a conditional example: if one chip has 1.5 times the throughput of another but 2 times the hourly TCO, the slower chip is the better buy. Speed alone settles nothing.

Where power is the scarce resource, the relevant ratio becomes tokens per megawatt. InferenceMAX reports that as well.

## Lever 2: tokens per second

This is the subject of most of the hardware track. Briefly:

| Technique | Effect on cost |
|---|---|
| [Batching](../02-inference-optimisation/batching-and-paged-attention.md) | The largest single factor: many users share each read of the weights |
| [Quantisation](../02-inference-optimisation/quantisation.md) | Fewer bytes to read per token; more cache space |
| [Prompt caching](../02-inference-optimisation/prompt-and-prefix-caching.md) | Skips prefill for repeated prefixes |
| [Speculative decoding](../02-inference-optimisation/speculative-decoding.md) | Several tokens per pass of the large model |
| Smaller or [distilled](../../theory/03-training/distillation-and-synthetic-data.md) models | Fewer parameters per token |
| [Routing](../02-inference-optimisation/model-routing-and-cascades.md) | Sends easy requests to cheap models |

### Speed for one user costs throughput for all

Batching has a price. InferenceMAX frames it as the fundamental trade-off of serving:

- **Throughput** is tokens per second per GPU.
- **Interactivity** is tokens per second per user.

Larger batches raise the first and lower the second, because each decode step takes longer when it serves more requests. With a fixed hourly cost, the article notes, higher interactivity means fewer tokens per hour and a higher cost per million tokens.

So there is no single "cost per token" for a model on a chip. There is a curve, and a provider chooses a point on it. A product that streams text to a reader needs a comfortable reading speed for each user. A background job needs nothing but throughput.

![Diagram: a curve of cost per million output tokens, on a log scale, against the speed each user sees. Batch 1 gives 205 tokens per second at \$3.546, batch 8 gives 185 at \$0.493, batch 32 gives 137 at \$0.166, batch 64 gives 102 at \$0.111, and batch 128 gives 68 at \$0.084.](../../visuals/diagrams/hardware-engineering/05-serving-systems/speed-against-cost.svg)

Diagram: what a million output tokens cost for Llama 3.1 8B on one H100, against the speed each user sees. The batch is the number of users served together, and every point on the curve is a choice a provider can make. Going from one user to 64 halves the speed and makes a token 32 times cheaper (yellow). These are ideal lower bounds, from the worked example below. Source: [inference_economics_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/inference_economics_diagrams.py).

That choice is visible in price lists. [OpenAI's Fast mode](https://developers.openai.com/api/docs/guides/priority-processing) (read December 2026) is described as up to 2.5 times faster, and the pricing page lists it at twice the standard rate for GPT-6.3 Astra (\$16 input and \$80 output per million tokens). Buying speed means buying a smaller share of someone's batch.

### Input and output tokens cost different amounts

From [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md):

- **Input tokens** are processed together in prefill. The GPU is limited by arithmetic and works efficiently.
- **Output tokens** are produced one step at a time. Each step re-reads the weights, and the GPU is limited by memory bandwidth.

An output token therefore uses several times more GPU time than an input token, and the ratio depends on batch size. In the worked example it is 9.4 at batch 64.

![Diagram: two bars of equal length for one request. By tokens, the prompt is 80% (2,000) and the output 20% (500). By cost, the prompt is 30% (\$23.6 per million requests) and the output 70% (\$55.7).](../../visuals/diagrams/hardware-engineering/05-serving-systems/one-request-cost.svg)

Diagram: one request from the worked example, split first by its tokens and then by its cost. Each bar shows shares of a whole. The output (yellow) is a fifth of the tokens and 70% of the cost. This is what the GPU time costs at batch 64, always busy, and not what a customer is charged. With a longer prompt or a shorter answer, the balance shifts towards the input. Source: [inference_economics_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/inference_economics_diagrams.py).

Price lists reflect this. As of December 2026:

| Model | Input | Cached input | Output | Output ÷ input |
|---|---|---|---|---|
| GPT-6.3 Astra ([OpenAI](https://developers.openai.com/api/docs/pricing.md)) | \$8.00 | \$0.40 | \$40.00 | 5 |
| GPT-6 Luna (OpenAI) | \$0.10 | \$0.01 | \$0.50 | 5 |
| Claude Fable 5.2 ([Anthropic](https://platform.claude.com/docs/en/about-claude/pricing)) | \$8 | \$0.20 | \$40 | 5 |
| Claude Opus 5.6 (Anthropic) | \$4 | \$0.20 | \$20 | 5 |
| Claude Haiku 5.5, prompts up to 100,000 tokens (Anthropic) | \$0.10 | \$0.01 | \$0.50 | 5 |

Prices are US dollars per million tokens at standard rates.

Three patterns stand out:

- **Output is five times input** across both providers. Prices are set by policy, not derived from a cost formula, but the direction matches the hardware.
- **Cached input is 2.5% to 10% of the normal input price.** A cache hit skips prefill; what remains is memory to hold the cache and the cost of reading it.
- **The cheapest model is 80 times cheaper than the flagship** from the same provider. Model choice outweighs every other lever a customer controls.

Long prompts can cost more per token: OpenAI lists higher rates above 272,000 input tokens, and Anthropic's Haiku 5.5 has a higher rate above 100,000. Long contexts hold large KV caches, which crowd out other requests.

Reasoning models add a further twist. Their hidden reasoning is billed as output tokens, so the cost of an answer depends on how much the model thinks, not only on what the reader sees (see [Reasoning models and test-time compute](../../theory/04-generation/reasoning-models-and-test-time-compute.md)).

## Lever 3: utilisation

### The idle tax

Hardware cost accrues every hour. Tokens are produced only when requests arrive. If a GPU is busy 40% of the time, each token carries 2.5 times the cost.

Real traffic is uneven: daily cycles, weekday peaks, bursts. And as [Scheduling and service levels](scheduling-and-service-levels.md) shows, a queue needs spare capacity to keep waiting times short. So an interactive service cannot run near 100%.

[Patil (2026)](https://arxiv.org/pdf/2606.11690), a single-author preprint, measures the effect on H100s running vLLM:

- The same model on the same GPU cost \$15.25 per million tokens at 1 request per second and \$0.87 at 25 requests per second: a ratio of 17.5.
- Across configurations, the penalty at 1 request per second relative to saturation ranged from 17.5 to 36.3 times.
- The paper's point is that public cost calculators take utilisation as a number the user types in, or assume it is 100%, and so understate cost by exactly $1/U$.

At low load the batch is nearly empty, so this is two effects at once: the GPU is idle part of the time, and when it works it runs small, inefficient batches.

### Raising utilisation

| Method | How it helps |
|---|---|
| Pool many customers | Independent peaks partly cancel; larger pools can run hotter (the queueing result) |
| Sell off-peak capacity cheaply | Batch and flexible tiers fill the troughs |
| [Multi-tenant serving](multi-tenant-serving.md) | Many models or adapters share one fleet |
| Autoscaling | Removes replicas when quiet, at the cost of cold starts |
| Use idle inference capacity for other work | Evaluation, synthetic data, fine-tuning |

This is the main structural advantage of large providers. A provider with thousands of customers sees a smoother total load than any one customer would.

### Batch versus interactive

A batch job has no reader waiting. That changes the economics in three ways:

- It can run at maximum batch size, at the cheapest point on the throughput curve.
- It can wait for a quiet hour and fill capacity that would otherwise idle.
- It needs no headroom for queueing delay.

Providers pass some of this on. [OpenAI's Batch API](https://developers.openai.com/api/docs/guides/batch) offers a 50% discount in exchange for a 24-hour completion window. Anthropic's pricing page lists the same 50% for its batch interface. OpenAI's [flex processing](https://developers.openai.com/api/docs/guides/flex-processing) charges batch rates for ordinary calls that accept slower responses and occasional "resource unavailable" errors. As of December 2026 it is being wound down and is not offered on the newest models.

For the customer the rule is simple: anything that does not need an answer in seconds (evaluations, classification of archives, data generation) should not pay interactive prices.

## Rent or pay per token

The comparison is between a fixed cost (a GPU by the hour) and a variable one (a price per token).

- Below some volume, the rented GPU sits idle and per-token pricing wins.
- Above it, the GPU is busy enough that its cost per token undercuts the API.

![Diagram: a plot of cost per day against millions of output tokens per day. A rented GPU is a flat line at \$62.88 that ends at 564 million tokens. API lines rise from zero: at \$0.50 per million the line crosses the GPU's at 126 million tokens, at \$0.20 at 314 million, and at \$0.10 at 629 million, which is past the GPU's limit.](../../visuals/diagrams/hardware-engineering/05-serving-systems/rent-or-pay.svg)

Diagram: a day of one rented GPU (blue) against three API prices per million output tokens, with the figures from the worked example below. To the right of a break-even point (yellow), the GPU is cheaper. The last point is hollow because the GPU can never get there: at that API price, renting always loses. The limit of 564 million is for an ideal GPU, and a real one makes less. Source: [inference_economics_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/inference_economics_diagrams.py).

Things that the simple comparison misses:

- **Utilisation is not a choice.** It is set by your traffic. Patil's argument is that the break-even is not a point but a surface over load, latency target and hardware.
- **Like for like.** A self-hosted open model is not the same product as a frontier API model. The comparison only makes sense against an API of similar capability.
- **Engineering time.** Running a serving stack reliably costs salaries.
- **Falling prices.** A reserved GPU locks in today's cost. API prices for the same capability have been falling quickly.
- **Other reasons to self-host.** Data control, latency, custom models, and availability can outweigh cost.

## Why prices keep falling

Three independent studies agree on the direction and roughly on the size.

| Study | Finding | Method |
|---|---|---|
| [a16z (2024)](https://a16z.com/llmflation-llm-inference-cost/) | About 10 times cheaper per year at constant capability | Cheapest model reaching a fixed MMLU score; \$60 per million tokens in late 2021 against \$0.06 three years later |
| [Epoch AI (2025)](https://epoch.ai/data-insights/llm-inference-price-trends) | Between 9 and 900 times per year depending on the capability threshold; 40 times per year for GPT-4-level science questions | Price to reach milestones on six benchmarks |
| [Epoch AI (2026)](https://epoch.ai/publications/the-plunging-price-of-thought) | About 47% per quarter, or 13 times per year, since 2023 | Cost to achieve a performance level, counting tokens actually used |

The a16z article lists causes: better hardware cost-performance, quantisation, software optimisation, smaller models that match older large ones, and open models that let competing hosts drive margins down.

Cautions from the authors:

- **Tokens are not tasks.** The 2026 Epoch report measures the cost of reaching a result, because reasoning models use many more tokens per answer. A falling price per token can coexist with a rising cost per task.
- **It follows the cheapest model.** The estimate assumes users keep switching to the most cost-effective option. Those who do not switch see smaller savings.
- **Benchmarks may flatter.** a16z notes that models can be contaminated by, or deliberately trained on, the benchmark.
- **The data are short and noisy.** The 2026 report describes its data as incomplete, covering barely three years.
- **The rate may slow.** a16z expects some causes, such as quantisation, to run out.

Two further cautions of my own:

- **Price is not cost.** These studies track what customers pay. What it costs providers to serve, and their margins, are not public.
- **The decline is at fixed capability.** The flagship rows in the price table above are not cheap. What falls is the price of matching last year's flagship.

## A worked example

The code reuses the lower-bound speed model from [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md) for Llama 3.1 8B on one H100, and turns it into money. Because the speeds are ideal upper bounds, the costs are lower bounds.

```python
# Cost per million tokens for Llama 3.1 8B on one H100, using the same lower-bound
# speed model as the inference-arithmetic note. Prices are assumptions dated December 2026.
PARAMS, LAYERS, KV_HEADS, HEAD_DIM, BYTES = 8.03e9, 32, 8, 128, 2
BANDWIDTH, FLOPS = 3.35e12, 990e12
GPU_PER_HOUR = 2.62                               # H100 rental index, US dollars (assumed)
CONTEXT = 2000

weights = PARAMS * BYTES
kv_per_token = 2 * BYTES * LAYERS * KV_HEADS * HEAD_DIM

def decode_step(batch):
    """Seconds for one decode step that yields one token for each request in the batch."""
    t_memory = (weights + batch * CONTEXT * kv_per_token) / BANDWIDTH
    t_compute = batch * 2 * PARAMS / FLOPS
    return max(t_memory, t_compute)

def dollars_per_million(tokens_per_second, utilisation=1.0):
    return GPU_PER_HOUR / (tokens_per_second * 3600 * utilisation) * 1e6

print("1. Speed for each user against cost (GPU always busy)")
print(f"{'batch':>6}{'tok/s per user':>16}{'tok/s total':>13}{'$ per M output':>16}")
for batch in (1, 8, 32, 64, 128):
    t = decode_step(batch)
    print(f"{batch:>6}{1 / t:>16.0f}{batch / t:>13.0f}{dollars_per_million(batch / t):>16.3f}")

full = 64 / decode_step(64)
print("\n2. The same GPU at batch 64, busy only part of the time")
print(f"{'utilisation':>12}{'$ per M output':>16}{'multiple':>10}")
for u in (1.0, 0.7, 0.4, 0.1):
    print(f"{u:>12.0%}{dollars_per_million(full, u):>16.3f}{1 / u:>9.1f}x")

print("\n3. One request: 2,000 prompt tokens in, 500 tokens out, batch 64")
per_second = GPU_PER_HOUR / 3600
t_in = 2000 * 2 * PARAMS / FLOPS                  # prefill, compute-bound
t_out = 500 * decode_step(64) / 64                # this request's share of 500 decode steps
for label, t in (("prompt (prefill)", t_in), ("output (decode)", t_out)):
    print(f"  {label:<18}{t * 1e3:>7.1f} ms of GPU time   ${t * per_second * 1e6:>6.1f} per million requests")
print(f"  output share of cost: {t_out / (t_in + t_out):.0%}; "
      f"an output token costs {(t_out / 500) / (t_in / 2000):.1f}x an input token")

print("\n4. Renting one GPU against paying per token")
day = GPU_PER_HOUR * 24
capacity = full * 86400 / 1e6                     # million output tokens per day at batch 64
print(f"  GPU: ${day:.2f} per day, up to {capacity:.0f} million output tokens per day")
for api_price in (0.50, 0.20, 0.10):
    need = day / api_price
    print(f"  API at ${api_price:.2f} per M: break-even at {need:>4.0f} million tokens per day "
          f"({need / capacity:.0%} utilisation)")
```

Output:

```text
1. Speed for each user against cost (GPU always busy)
 batch  tok/s per user  tok/s total  $ per M output
     1             205          205           3.546
     8             185         1476           0.493
    32             137         4385           0.166
    64             102         6529           0.111
   128              68         8643           0.084

2. The same GPU at batch 64, busy only part of the time
 utilisation  $ per M output  multiple
        100%           0.111      1.0x
         70%           0.159      1.4x
         40%           0.279      2.5x
         10%           1.115     10.0x

3. One request: 2,000 prompt tokens in, 500 tokens out, batch 64
  prompt (prefill)     32.4 ms of GPU time   $  23.6 per million requests
  output (decode)      76.6 ms of GPU time   $  55.7 per million requests
  output share of cost: 70%; an output token costs 9.4x an input token

4. Renting one GPU against paying per token
  GPU: $62.88 per day, up to 564 million output tokens per day
  API at $0.50 per M: break-even at  126 million tokens per day (22% utilisation)
  API at $0.20 per M: break-even at  314 million tokens per day (56% utilisation)
  API at $0.10 per M: break-even at  629 million tokens per day (111% utilisation)
```

Walking through it:

1. **`decode_step` is the speed model.** One step takes as long as reading the weights plus every request's KV cache at the memory bandwidth, or the arithmetic, whichever is longer.
2. **`dollars_per_million` is the basic equation.** Hourly price divided by tokens per hour, scaled to a million, with utilisation in the denominator.
3. **Table 1 is the interactivity curve.** At batch 1 a user gets 205 tokens per second and the cost is \$3.546 per million. At batch 64 the user gets 102 and the cost is \$0.111. Halving one user's speed cut cost by a factor of 32, because 64 users now share the hardware.
4. **Returns diminish.** Going from batch 64 to 128 cuts cost by a quarter and cuts per-user speed by a third. Each provider picks its own point.
5. **Table 2 is the idle tax.** It is simply $1/U$: at 40% utilisation, cost is 2.5 times higher; at 10%, ten times.
6. **Table 3 prices one request.** 2,000 prompt tokens take 32.4 ms of GPU time in prefill. 500 output tokens take 76.6 ms as this request's share of 500 decode steps. Output is a quarter of the tokens and 70% of the cost.
7. **Output costs 9.4 times input per token here.** That is for this model, chip and batch size. At batch 1 the ratio would be about 300, as the inference-arithmetic note shows.
8. **Table 4 is the rent-or-buy comparison.** One GPU-day costs \$62.88 and could produce at most 564 million output tokens.
9. **Against an API at \$0.50 per million output tokens**, the GPU pays for itself above 126 million tokens a day, which is 22% utilisation. Against \$0.10 it never does: break-even would need 111% utilisation.
10. **What is left out.** Input tokens, real throughput below the bound, engineering cost, and the fact that the API model and the self-hosted model are different models. The example shows the shape of the calculation, not a recommendation.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Larger batches | Lower cost per token | Slower stream for each user |
| Running hot (high utilisation) | Lower cost per token | Longer queues, missed latency targets |
| Reserved hardware | Lowest hourly rate | Paid whether used or not; locked in while prices fall |
| On-demand hardware | Pay only for hours used | Higher rate; availability not guaranteed |
| Pay-per-token API | No idle cost, no operations | Higher marginal price at volume; less control |
| Batch or flexible tier | About half price | Hours of delay, or occasional refusal |
| Smaller model | Large cost reduction | Lower capability on hard tasks |
| Prompt caching | Up to 90% or more off repeated input | Must structure prompts with stable prefixes; cache writes can cost extra |

## Common confusions

**"Cost per token is a property of the model."** It is a property of the model, the hardware, the batch size and the utilisation together. The same model can differ by more than tenfold.

**"A GPU at \$2.62 an hour producing 6,500 tokens a second means \$0.11 per million."** Only if it is fully busy at that batch size all day. Divide by actual utilisation.

**"Prices are falling, so my bill will fall."** Per-token prices at fixed capability fall. Bills depend on tokens used, and newer models and agents use many more.

**"Output is priced higher because providers charge what they can."** Partly policy, but output tokens do use several times more GPU time than input tokens.

**"Self-hosting is cheaper because open models are free."** The weights are free. The hardware, idle time and engineering are not.

**"The fastest chip gives the cheapest tokens."** Cost per token depends on throughput per unit of cost. A slower chip at a much lower price can win.

**"Batch discounts are a marketing device."** They reflect real savings: maximum batch size, no latency headroom, and use of otherwise idle capacity.

## Related concepts

- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): where tokens per second comes from.
- [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md): the mechanism behind the throughput curve.
- [Scheduling and service levels](scheduling-and-service-levels.md): why headroom is needed and what it costs in queues.
- [Multi-tenant serving](multi-tenant-serving.md): raising utilisation by sharing.
- [Prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md): why cached input is cheap.
- [Model routing and cascades](../02-inference-optimisation/model-routing-and-cascades.md): spending on the large model only when needed.
- [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md): the electricity part of the cost, and tokens per watt.
- [Reasoning models and test-time compute](../../theory/04-generation/reasoning-models-and-test-time-compute.md): why cost per task differs from cost per token.
- [Inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md): hardware built to change this equation.
- [On-device inference](on-device-inference.md): moving the cost to the user's own hardware.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): what a newer GPU changes in cost per token.

## Sources

- Ornn Data, [H100 Rental Price Index (OCPI-H100)](https://data.ornn.com/markets/h100-sxm) (read 29 December 2026)
- SemiAnalysis (2025), [InferenceMAX: Open Source Inference Benchmarking](https://newsletter.semianalysis.com/p/inferencemax-open-source-inference)
- Patil (2026), [Beyond Per-Token Pricing: A Concurrency-Aware Methodology for LLM Infrastructure Cost Estimation](https://arxiv.org/pdf/2606.11690)
- OpenAI, [API pricing](https://developers.openai.com/api/docs/pricing.md), [Batch API](https://developers.openai.com/api/docs/guides/batch), [Flex processing](https://developers.openai.com/api/docs/guides/flex-processing) and [Fast mode](https://developers.openai.com/api/docs/guides/priority-processing) (read December 2026)
- Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) (read December 2026)
- Appenzeller, a16z (2024), [Welcome to LLMflation: LLM inference cost is going down fast](https://a16z.com/llmflation-llm-inference-cost/)
- Cottier et al., Epoch AI (2025), [LLM inference prices have fallen rapidly but unequally across tasks](https://epoch.ai/data-insights/llm-inference-price-trends)
- Emberson and Roodman, Epoch AI (2026), [The plunging price of thought](https://epoch.ai/publications/the-plunging-price-of-thought)
