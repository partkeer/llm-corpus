# Scaling laws

## In one sentence

Scaling laws are measured rules of thumb that predict how a model's loss falls as you add parameters, data or compute, and so tell you how to split a fixed training budget between a bigger model and more data.

## Why it matters

- Training a frontier model is a one-shot, very expensive experiment. Scaling laws let teams predict the outcome from many small, cheap runs.
- They answer a practical question: for this much compute, how big should the model be and how long should it train?
- Getting the split wrong is costly. A 70-billion-parameter model has beaten a 280-billion-parameter one trained with the same compute.

## Three quantities

| Symbol | Meaning |
|---|---|
| $N$ | Number of model parameters |
| $D$ | Number of training tokens |
| $C$ | Training compute, in floating-point operations (FLOPs) |

They are tied together by a simple approximation from [Hoffmann et al. (2022)](https://arxiv.org/pdf/2203.15556):

$$C \approx 6ND$$

In words: each training token costs about 6 operations per parameter. Fix the compute budget and the trade is direct. Doubling the model halves the number of tokens you can afford.

## What a power law looks like

The basic finding is that loss falls as a **power law** in each quantity:

$$L(N) \propto N^{-\alpha}$$

- On a plot with logarithmic axes this is a straight line.
- Each tenfold increase in $N$ multiplies the loss by the same fixed factor.
- The exponent $\alpha$ is small, so returns diminish: every further gain costs ten times more than the last.

![Diagram: the same falling curve on two pairs of axes, for 1 to 1,000 billion parameters. On ordinary axes it drops steeply and then flattens. On logarithmic axes it is a straight line, with three equal steps that each multiply the parameters by 10 and cut the loss by 16%.](../../visuals/diagrams/theory/03-training/power-law-straight-line.svg)

Diagram: one power law drawn twice, with the exponent 0.076 that the next section gives for parameters. Each step (yellow) is ten times the parameters, and each cuts the loss by the same 16% (my arithmetic, $1 - 10^{-0.076}$). Only logarithmic axes show the steps as equal. The loss is relative to a 1-billion-parameter model, and its axis does not start at zero. Source: [scaling_laws_diagrams.py](../../visuals/src/theory/03-training/scaling_laws_diagrams.py).

## Kaplan et al. (2020): the first laws

[Kaplan et al.](https://arxiv.org/pdf/2001.08361) trained many transformers and fitted these exponents:

| Varying | Law | Exponent |
|---|---|---|
| Parameters (with ample data) | $L \propto N^{-\alpha_N}$ | $\alpha_N \approx 0.076$ |
| Data (with a large model, stopped early) | $L \propto D^{-\alpha_D}$ | $\alpha_D \approx 0.095$ |
| Compute (optimally allocated) | $L \propto C^{-\alpha_C}$ | $\alpha_C \approx 0.050$ |

Other findings from the same paper:

- **Shape barely matters.** At a fixed parameter count, depth, width and number of heads changed the loss by only a few per cent.
- **Larger models are more sample-efficient.** They reach a given loss with fewer tokens.
- **Their recommendation:** put most extra compute into model size. Optimal model size grew as $N \propto C^{0.73}$ while data grew only as $D \propto C^{0.27}$.

This advice shaped the next two years: very large models trained on comparatively little data.

## Chinchilla (2022): the correction

[Hoffmann et al.](https://arxiv.org/pdf/2203.15556) repeated the exercise with over 400 runs and reached a different answer:

> For every doubling of model size the number of training tokens should also be doubled.

They estimated the split three separate ways and got nearly the same result each time: $N_{opt} \propto C^{a}$ and $D_{opt} \propto C^{b}$ with $a \approx 0.5$ and $b \approx 0.5$.

| For 10 times more compute | Model size | Training tokens |
|---|---|---|
| Kaplan et al. | 5.5 times larger | 1.8 times more |
| Hoffmann et al. | About 3.2 times larger | About 3.2 times more |

(The Kaplan row is as reported by Hoffmann et al. The second row is $10^{0.5}$.)

### Why the two disagree

One reason given by Hoffmann et al. concerns the [learning-rate schedule](optimisers-and-schedules.md). They found that the best loss comes from a cosine schedule whose length matches the number of training tokens. Reading losses off partway through a longer schedule makes shorter training look worse than it is, and so undervalues data.

### The test: Chinchilla against Gopher

| | Gopher | Chinchilla |
|---|---|---|
| Parameters | 280 billion | 70 billion |
| Training tokens | 300 billion | 1.4 trillion |
| Compute | Same budget | Same budget |
| MMLU accuracy (5-shot) | 60.0% | 67.6% |

Chinchilla, four times smaller, outperformed Gopher on nearly every task measured. A smaller model is also cheaper to run afterwards.

### The rule of thumb

Chinchilla's ratio is 1.4 trillion tokens for 70 billion parameters: **about 20 training tokens per parameter**.

```python
N = 70e9                     # parameters
D = 20 * N                   # Chinchilla rule of thumb: about 20 training tokens per parameter
C = 6 * N * D                # training compute: about 6 FLOPs per parameter per token
print(f"{D:.1e} tokens, {C:.1e} FLOPs")          # 1.4e+12 tokens, 5.9e+23 FLOPs
```

The paper's own table of compute-optimal sizes (its first estimation method):

| Parameters | Optimal training tokens |
|---|---|
| 1 billion | 20.2 billion |
| 10 billion | 205 billion |
| 67 billion | 1.5 trillion |
| 175 billion | 3.7 trillion |
| 1 trillion | 21.2 trillion |

By this measure GPT-3 (175 billion parameters, 300 billion tokens) was far too large for its training budget.

## The loss formula

Hoffmann et al.'s third method fits one equation to all their runs:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

Each term has a plain meaning:

| Term | Meaning |
|---|---|
| $E$ | The loss no model can beat: the inherent unpredictability of text |
| $A / N^{\alpha}$ | Extra loss from the model being too small |
| $B / D^{\beta}$ | Extra loss from not training on enough data |

The optimal split balances the last two terms. Shrinking one while the other dominates is wasted effort.

### Worked example

[Besiroglu et al. (2024)](https://arxiv.org/pdf/2404.10102) re-fitted the formula to the Chinchilla data and obtained

$$L = 1.8172 + \frac{482.01}{N^{0.3478}} + \frac{2085.43}{D^{0.3658}}$$

Plugging numbers in (my arithmetic):

| Model | $N$ | $D$ | Model-size term | Data term | Predicted loss |
|---|---|---|---|---|---|
| Small | 1 billion | 20 billion | 0.357 | 0.356 | 2.53 |
| Medium | 10 billion | 200 billion | 0.160 | 0.153 | 2.13 |
| Chinchilla | 70 billion | 1.4 trillion | 0.081 | 0.075 | 1.97 |
| Gopher | 280 billion | 300 billion | 0.050 | 0.132 | 2.00 |

Two things to notice:

- At 20 tokens per parameter, the two terms are almost equal. That is what "balanced" means.
- Gopher's data term is more than twice its model-size term. It was starved of data, not parameters.

![Animation: a slider moving from Gopher to Chinchilla while two bars, the model-size term and the data term, become nearly equal and the predicted loss falls](../../visuals/gifs/theory/03-training/chinchilla-budget-split.gif)

Animation: the last two rows of the table as a slider. At Gopher's setting the terms are 0.050 and 0.132 and the predicted loss is 2.00. Trading parameters for tokens shrinks the data term faster than the model-size term grows, until at Chinchilla's setting they are 0.081 and 0.075, the loss is 1.97, and there are 20 tokens per parameter. The points in between are computed from the same formula and are not in the table. Compute is only roughly constant along the way: $6ND$ is $5.0 \times 10^{23}$ for Gopher and $5.9 \times 10^{23}$ for Chinchilla. Source: [scaling_laws.py](../../visuals/src/theory/03-training/scaling_laws.py).

## How solid are these numbers?

The replication by [Besiroglu et al. (2024)](https://arxiv.org/pdf/2404.10102) found problems with the published fit:

- The parameters printed in the Chinchilla paper for the formula above imply about 70 tokens per parameter, which contradicts the paper's other two methods and the 20:1 ratio actually used.
- The reported confidence intervals were implausibly narrow. Achieving them would have needed hundreds of thousands of runs, not a few hundred.
- Their own re-fit implies a ratio of about 20, consistent with the rest of the paper.

So the headline conclusion (scale model and data together) survived. The specific published coefficients did not.

## What practice looks like since

Many later models train well past 20 tokens per parameter. Worked ratios from published figures:

| Model | Parameters | Training tokens | Tokens per parameter |
|---|---|---|---|
| GPT-3 ([Brown et al. (2020)](https://arxiv.org/pdf/2005.14165)) | 175 billion | 300 billion | About 1.7 |
| Chinchilla | 70 billion | 1.4 trillion | 20 |
| LLaMA 65B ([Touvron et al. (2023)](https://arxiv.org/pdf/2302.13971)) | 65.2 billion | 1.4 trillion | About 21 |
| Llama 3 405B ([Meta (2024)](https://arxiv.org/pdf/2407.21783)) | 405 billion | 15.6 trillion | About 39 |

![Diagram: training tokens against parameters on logarithmic axes, with a dashed line at 20 tokens per parameter. GPT-3 lies far below the line at 1.7, Chinchilla lies on it at 20, LLaMA 65B lies just above it at 21, and Llama 3 405B lies clearly above it at 39.](../../visuals/diagrams/theory/03-training/tokens-per-parameter.svg)

Diagram: the four models of the table on one map. The arrows (yellow) show how far a model is from the 20-to-1 line. GPT-3 is about twelve times below it and Llama 3 405B about twice above it (my arithmetic). On these axes equal lengths mean equal ratios, so the two arrows can be compared. The years are those of the papers. Source: [scaling_laws_diagrams.py](../../visuals/src/theory/03-training/scaling_laws_diagrams.py).

Why go beyond the "optimal" ratio? The Chinchilla analysis minimises loss for a fixed **training** budget. It ignores what the model costs to run afterwards. A model that will serve billions of requests is worth over-training, because a smaller model that is trained for longer is cheaper at inference for the same quality.

## Limits

| Limitation | Detail |
|---|---|
| They are fits, not laws of nature | Exponents depend on the data, tokeniser, architecture and training setup used to measure them |
| They predict loss, not usefulness | Pretraining loss and downstream skill usually move together, but the link is not exact |
| They assume fixed data quality | Better [filtering](pretraining-data-pipeline.md) changes the constants |
| They assume enough data exists | At trillions of tokens, the supply of high-quality text becomes a constraint |
| Extrapolation is risky | Fits are made on small models and extended over several orders of magnitude |

## Common confusions

- **"Bigger is always better" is not what the laws say.** They say bigger is better only when data and compute grow with it.
- **The 20:1 ratio is not a constant of nature.** It came from one dataset and setup, and it optimises training cost alone.
- **Compute-optimal is not the same as fully trained.** At the optimum, the model could still improve with more data. It simply would not be the best use of that compute.
- **Parameters and tokens are not interchangeable.** Under $C \approx 6ND$ they cost the same, but they reduce different terms of the loss.

## Related concepts

- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [The pretraining data pipeline](pretraining-data-pipeline.md)
- [Optimisers and schedules](optimisers-and-schedules.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [Transformer overview](../02-architecture/transformer-overview.md)

## Sources

- [Scaling Laws for Neural Language Models](https://arxiv.org/pdf/2001.08361) (Kaplan et al., 2020)
- [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/pdf/2203.15556) (Hoffmann et al., 2022)
- [Chinchilla Scaling: A replication attempt](https://arxiv.org/pdf/2404.10102) (Besiroglu et al., 2024)
- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/pdf/2005.14165) (Brown et al., 2020)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
- [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783) (Meta, 2024)
