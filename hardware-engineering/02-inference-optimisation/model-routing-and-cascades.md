# Model routing and cascades

## In one sentence

Routing sends each request to the cheapest model likely to handle it, and a cascade tries a cheap model first and escalates only if its answer looks unreliable, so that expensive computation is spent only where it changes the result.

## Why it matters

- Requests vary enormously in difficulty, and model prices vary by more than an order of magnitude. Using the largest model for everything overpays on most requests.
- It is the one optimisation that can cut cost by a large factor without touching the model or the hardware.
- It is easy to get wrong. A 2026 study found commercial routers no better than choosing at random between two good models.
- The same idea applies inside one model: stop computing early when the answer is already clear.

## The two patterns

| | Routing | Cascade |
|---|---|---|
| When the decision is made | Before any model runs | After a cheaper model has answered |
| Evidence used | The request alone | The request and a candidate answer |
| Models run per request | One | One or more |
| Cost of a wrong call | A bad answer, or wasted money | The cheap attempt is wasted |
| Added latency | The router's own time | The cheap attempt, whenever escalation happens |

The distinction, and the names **pre-generation** and **post-generation** for the two decision points, follow the survey by [Moslem and Kelleher (2026)](https://hal.science/hal-05528300/document).

![Diagram: two flows for one hard request. With a router, the request goes to the router, then straight to the large model, then to the answer, and the small model is not used. In a cascade, the small model answers first, a check looks at that answer, and the large model then runs as well.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/router-or-cascade.svg)

Diagram: the same hard request on its way through both designs, with the ways not taken dashed. What differs is where the decision (yellow) sits. The router has to guess from the request. The cascade has a first answer to judge, but for this request that attempt is paid for and thrown away. An easy request would leave the cascade after one small model. Source: [model_routing_and_cascades_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/model_routing_and_cascades_diagrams.py).

## Routing

### What the router is

A router is a small, fast model that reads the request and predicts which candidate will do well enough.

| Kind | How it decides |
|---|---|
| Rules | Hand-written conditions: request length, task type, keywords |
| Classifier | A trained model predicts difficulty, or which model would win |
| Similarity | Embed the request and compare with examples each model is known to handle |
| Learned from feedback | Adjusts as outcomes are observed in deployment |

### The research results

- **RouteLLM** ([Ong et al., 2024](https://arxiv.org/abs/2406.18665)) trains routers on human preference data, comparisons of which of two models gave the better answer. It reports cost reductions of over two times in some cases with no loss of quality, and routers that still worked when the two models were swapped for others.
- **Hybrid LLM** ([Ding et al., 2024](https://arxiv.org/abs/2404.14618)) predicts query difficulty and exposes a quality level that can be tuned at run time. It reports up to 40% fewer calls to the large model with no drop in quality.

### The benchmark view

[RouterBench](https://arxiv.org/abs/2403.12031) (Hu et al., 2024) provides over 405,000 recorded outcomes from many models, so that routers can be compared without re-running the models.

Two reference points frame any result:

- **The oracle.** A router with perfect foresight, which picks the cheapest model that gets each query right. It is the ceiling.
- **Random mixing.** Send a random share of queries to the large model. This traces a straight line between the two models' cost and accuracy. A router is only useful if it beats this line.

## Cascades

### The pattern

1. Send the request to the cheapest model.
2. Score its answer for reliability.
3. If the score clears a threshold, return the answer. Otherwise send the request to the next model up.

### The research results

- **FrugalGPT** ([Chen et al., 2023](https://arxiv.org/abs/2305.05176)) learns which sequence of models to try and when to stop. It reports matching the best single model with up to 98% lower cost on its benchmarks.
- **AutoMix** ([Aggarwal et al., 2023](https://arxiv.org/abs/2310.12963)) has the small model check its own answer with a few-shot prompt, then routes on that noisy signal. It reports over 50% lower cost at comparable performance.

These are the authors' results on their chosen tasks, mostly short question answering and classification.

### The scoring step is the hard part

A cascade is as good as its judgement of the first answer. Options:

- The model's own token probabilities. See [logprobs, calibration and uncertainty](../../theory/04-generation/logprobs-calibration-and-uncertainty.md).
- Self-verification: ask the model whether its answer is supported.
- A separate small scoring model.
- Hard checks where they exist: does the code compile, does the output parse, do the tests pass.

Hard checks are the reliable ones. Models are often confidently wrong, which is the failure a confidence score misses.

### The arithmetic

With a small model costing $c_s$, a large one $c_l$, and a fraction $e$ escalated:

$$\text{cascade cost} = c_s + e \times c_l$$

Routing costs $(1-e)\,c_s + e\,c_l$: slightly less, since nothing is run twice.

- A cascade beats always using the large model when $e < 1 - c_s / c_l$. At a 15 to 1 price ratio, that is any escalation rate under 93%.
- The price is latency. An escalated request waits for both models.

## Inside one model: early exit and layer skipping

The same idea applies to depth. Easy tokens may not need every layer.

### Early exit

Attach the output head part-way up the model. If its prediction is already confident, stop and emit the token.

- **CALM** ([Schuster et al., 2022](https://arxiv.org/abs/2207.07061)) decides per token how many layers to run, with a confidence measure calibrated to keep quality within a set bound. It reports potential speed-ups of up to three times.
- A complication it has to solve: later tokens attend to earlier ones at every layer, and a token that exited early has no upper-layer states to attend to.

### LayerSkip

[Elhoushi et al. (2024)](https://arxiv.org/abs/2404.16710) train the model so that early exits are accurate, by dropping layers at random during training, more often for later layers, and adding a loss on early predictions.

At inference they use the early layers as a draft model and the remaining layers to verify, sharing the computation already done. This is [speculative decoding](speculative-decoding.md) with the model as its own drafter. Reported speed-ups are 1.8 to 2.2 times on their tasks.

### Why this is harder to deploy than it looks

- **Batching.** Sequences in a batch share each layer's kernel. If one exits early, the others still need the layer, so little is saved unless all exit together.
- **Memory-bound decode.** Skipping half the layers saves half the weight reads, which is a real gain, but only for the sequences that skip.
- **Training.** A standard model's intermediate layers are not trained to produce final answers.

![Diagram: a grid of 12 layers by 8 sequences in one batch. Seven sequences are ready to stop after 3 to 7 layers, and one needs all 12. Every cell above the point where a sequence was ready is grey and wasted, because all 12 layers run for the whole batch.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/early-exit-in-a-batch.svg)

Diagram: seven of these eight sequences are ready to stop early (ticks), but one needs every layer (yellow). Each layer runs once for the whole batch, so the grey cells are computed or left idle and nothing finishes sooner. Alone, the average sequence would need 5.5 layers instead of 12. The depths are made up, and that average is my arithmetic from them. Source: [model_routing_and_cascades_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/model_routing_and_cascades_diagrams.py).

Permanent layer removal is covered in [pruning and sparsity](pruning-and-sparsity.md).

## Routing in production

By late 2026 routing is a standard product feature.

- **Microsoft Foundry's model router** is itself a trained model that reads the whole request, including history and tool definitions. Its modes set how far below the best model's predicted quality it may go to save money: a narrow band in "balanced" mode, a wider one in "cost" mode ([Microsoft](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router-how-it-works), read December 2026).
- **OpenRouter's Auto Router** picks both a model and a reasoning effort for each request, using a fast decision model that rates the request on eleven aspects ([OpenRouter](https://openrouter.ai/docs/guides/routing/routers/auto-router), read December 2026).

Choosing the reasoning effort is routing along a second axis: the same model, with more or less thinking. See [reasoning models and test-time compute](../../theory/04-generation/reasoning-models-and-test-time-compute.md).

### Practical complications

Both products' documentation is frank about these.

- **Prompt caching.** A cache belongs to one model. Switching model mid-conversation throws it away and the new model re-reads everything at full price. Both routers therefore prefer to stay with the current model. See [prompt and prefix caching](prompt-and-prefix-caching.md).
- **Context window.** The usable window is that of the smallest model the router might choose.
- **Consistency.** Different models have different styles, tool-calling habits and failure modes. A conversation that changes model can change character.
- **Evaluation.** A routed system is several models and a policy. Regressions are harder to trace.

## The sceptical evidence

[Wang et al. (2026)](https://arxiv.org/html/2610.02762) tested six commercial routers across 14 settings.

- None beat randomly choosing between two well-chosen models at the same cost, apart from one router that had been trained on the study's own data.
- Some were more than 10 percentage points worse.
- The routers' choices tracked difficulty only weakly. Several sent queries needing longer answers to cheaper models, although longer answers went with harder questions.

The lesson is about the baseline. Savings measured against "always use the most expensive model" look large for any router. The fair comparison is the random mix at equal cost.

## A simulation

```python
import numpy as np

rng = np.random.default_rng(0)
n = 20_000
difficulty = rng.uniform(0, 1, n)                        # hidden difficulty of each query
p_small = np.clip(1.05 - 1.10 * difficulty, 0, 1)        # small model: fine on easy queries, poor on hard
p_large = np.clip(1.00 - 0.35 * difficulty, 0, 1)        # large model: degrades slowly
small_ok = rng.uniform(size=n) < p_small
large_ok = rng.uniform(size=n) < p_large
COST_SMALL, COST_LARGE = 1.0, 15.0                       # relative cost per query

acc_small, acc_large = small_ok.mean(), large_ok.mean()

def random_at(cost):
    """Accuracy of sending a random share of queries to the large model, at the same cost."""
    share = (cost - COST_SMALL) / (COST_LARGE - COST_SMALL)
    return acc_small + share * (acc_large - acc_small)

def report(name, use_large, ran_small_first=False):
    correct = np.where(use_large, large_ok, small_ok).mean()
    cost = (use_large * COST_LARGE + (~use_large | ran_small_first) * COST_SMALL).mean()
    print(f"{name:<34} {correct:>8.1%} {cost:>6.2f} {use_large.mean():>9.0%} {correct - random_at(cost):>+10.1%}")

print(f"{'strategy':<34} {'accuracy':>8} {'cost':>6} {'to large':>9} {'vs random':>10}")
report("always small", np.zeros(n, bool))
report("always large", np.ones(n, bool))

# Routing: guess difficulty from the query alone, before any model runs.
for noise, label in ((0.1, "good"), (0.4, "mediocre"), (2.0, "poor")):
    guess = difficulty + rng.normal(0, noise, n)
    report(f"router, {label} difficulty guess", guess > np.quantile(guess, 0.6))

# Cascade: run the small model, score its answer, escalate when the score is low.
for noise, label in ((0.3, "good"), (1.0, "weak")):
    score = small_ok + rng.normal(0, noise, n)           # a noisy check of the small model's answer
    report(f"cascade, {label} answer check", score < np.quantile(score, 0.4), ran_small_first=True)

# Oracle: escalate exactly when the small model is wrong and the large one is right.
report("oracle", ~small_ok & large_ok)
```

Output:

```text
strategy                           accuracy   cost  to large  vs random
always small                          49.9%   1.00        0%      +0.0%
always large                          82.3%  15.00      100%      +0.0%
router, good difficulty guess         71.4%   6.60       40%      +8.5%
router, mediocre difficulty guess     67.8%   6.60       40%      +5.0%
router, poor difficulty guess         63.8%   6.60       40%      +0.9%
cascade, good answer check            80.2%   7.00       40%     +16.5%
cascade, weak answer check            71.0%   7.00       40%      +7.2%
oracle                                88.2%   6.36       38%     +25.9%
```

Walking through it:

1. Each of 20,000 queries gets a hidden difficulty. The small model is right on easy queries and usually wrong on hard ones. The large model degrades slowly.
2. The large model costs 15 times the small one per query.
3. `random_at` gives the accuracy of a random mix of the two models at a given cost. The last column is each strategy's accuracy minus that baseline.
4. The two fixed strategies bracket the range: 50% at cost 1, 82% at cost 15.
5. The routers guess difficulty with more or less noise and send the hardest-looking 40% to the large model. A good guess gains 8.5 points over random. A poor one gains almost nothing, at the same cost.
6. The cascades run the small model first, score the answer, and escalate the lowest-scoring 40%. With a good check the result is within two points of always using the large model, at under half the cost.
7. The cascade does better than the router here because it sees evidence about the answer, not just the question. Its cost is slightly higher: every query pays for the small model.
8. The oracle beats always using the large model. Sometimes the small model is right when the large one is wrong.

![Diagram: a plot of correct answers against cost per request. A straight line joins always small at 50% and always large at 82%. At a cost near 7, the poor router sits almost on the line, the good router 8.5 points above it and the good cascade 16.5 points above it. A perfect choice is 25.9 points above.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/better-than-random.svg)

Diagram: the results of the code, with each strategy placed by what it costs and how often it is right. Sending requests to the two models at random gives any point on the yellow line, so only the height above that line counts (the number at each point, in percentage points). The poor router saves money too, but hardly beats chance. The upright axis starts at 45%. Source: [model_routing_and_cascades_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/model_routing_and_cascades_diagrams.py).

The model curves, noise levels and costs are invented. The cascade's advantage depends entirely on how good the answer check is assumed to be.

## Trade-offs

| Approach | Strength | Weakness |
|---|---|---|
| Always the large model | Simple; best single-model quality | Most expensive |
| Rule-based routing | Transparent; no training | Crude |
| Learned routing | One model call; no added latency beyond the router | Needs training data; must beat random mixing |
| Cascade | Decides with the answer in hand | Extra latency and cost on escalation; needs a trustworthy check |
| Reasoning-effort routing | One model, so the cache and style are kept | Smaller price range |
| Early exit | No second model | Awkward with batching; needs special training |

## Common confusions

- **"A router saves money, so it is working."** Sending random queries to a cheaper model saves money too. The test is accuracy at equal cost.
- **"Routing and cascading are the same."** Routing decides before generation, cascading after.
- **"The small model's confidence tells you when to escalate."** Only if it is calibrated. Confident errors pass straight through.
- **"The router adds no cost."** It adds latency, and a wrong switch discards the prompt cache.
- **"The best possible result is the large model's accuracy."** An oracle over two models can beat both.
- **"Early exit halves the cost."** In a batch, a layer is skipped only if every sequence skips it.
- **"Routing is mixture-of-experts."** Routing chooses between whole models per request. Mixture-of-experts chooses sub-networks per token inside one model. See [mixture of experts](../../theory/02-architecture/mixture-of-experts.md).

## Related concepts

- [Speculative decoding](speculative-decoding.md): a small model drafts, a large one verifies, with identical output.
- [Pruning and sparsity](pruning-and-sparsity.md): removing layers for good.
- [Prompt and prefix caching](prompt-and-prefix-caching.md): why switching models is costly.
- [Inference arithmetic](inference-arithmetic.md): where the cost difference between models comes from.
- [Logprobs, calibration and uncertainty](../../theory/04-generation/logprobs-calibration-and-uncertainty.md): the confidence signals a cascade relies on.
- [Reasoning models and test-time compute](../../theory/04-generation/reasoning-models-and-test-time-compute.md): routing by effort.
- [Distillation and synthetic data](../../theory/03-training/distillation-and-synthetic-data.md): making the small model better instead.
- [Benchmarks and their failure modes](../../theory/07-evaluation/benchmarks-and-their-failure-modes.md): why baselines matter.
- [Inference economics](../05-serving-systems/inference-economics.md): the cost side.
- [Scheduling and service levels](../05-serving-systems/scheduling-and-service-levels.md): routing between replicas of one model.

## Sources

- Chen, Zaharia and Zou (2023), [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176)
- Ong et al. (2024), [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)
- Ding et al. (2024), [Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing](https://arxiv.org/abs/2404.14618)
- Aggarwal et al. (2023), [AutoMix: Automatically Mixing Language Models](https://arxiv.org/abs/2310.12963)
- Hu et al. (2024), [RouterBench: A Benchmark for Multi-LLM Routing System](https://arxiv.org/abs/2403.12031)
- Schuster et al. (2022), [Confident Adaptive Language Modeling](https://arxiv.org/abs/2207.07061)
- Elhoushi et al. (2024), [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/abs/2404.16710)
- Moslem and Kelleher (2026), [Dynamic Model Routing and Cascading for Efficient LLM Inference: A Survey](https://hal.science/hal-05528300/document)
- Wang et al. (2026), [Dynamic LLM Routers are Often Misguided](https://arxiv.org/html/2610.02762)
- Microsoft, [How model router works in Microsoft Foundry](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router-how-it-works) (read December 2026)
- OpenRouter, [Auto Router](https://openrouter.ai/docs/guides/routing/routers/auto-router) (read December 2026)
