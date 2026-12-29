# Initialisation and training stability

## In one sentence

The random numbers a model starts with must be sized so that signals neither die out nor blow up as they pass through many layers, and a handful of known failure modes have to be watched for throughout training.

## Why it matters

- A deep network with badly scaled starting weights does not train at all. This is a matter of arithmetic, not luck.
- Large runs cost millions of pounds in compute. A run that diverges halfway is expensive.
- Several architecture choices covered elsewhere (pre-norm, residual connections, warm-up) exist mainly to keep training stable.

## The core problem: repeated multiplication

A signal passing through $L$ layers is rescaled at each one. [He et al. (2015)](https://arxiv.org/pdf/1502.01852) put it simply: if each layer scales the signal by a factor $\beta$, the result after $L$ layers is scaled by $\beta^L$.

| Per-layer factor $\beta$ | After 50 layers |
|---|---|
| 0.9 | 0.005 (signal has nearly vanished) |
| 1.0 | 1 (preserved) |
| 1.1 | 117 (signal has exploded) |

(Worked values: $0.9^{50}$ and $1.1^{50}$.)

The same applies to gradients flowing backwards. So the target is a per-layer factor of 1, in both directions.

## Choosing the starting scale

Weights are drawn at random with mean zero. The only real decision is their spread (variance).

| Scheme | Rule | Designed for | Source |
|---|---|---|---|
| Xavier (Glorot) | $\text{Var}[W] = \dfrac{2}{n_{in} + n_{out}}$ | Activations that are roughly linear near zero, such as tanh | [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) |
| He (Kaiming) | $\text{std} = \sqrt{2 / n_{in}}$ | ReLU | [He et al. (2015)](https://arxiv.org/pdf/1502.01852) |

Here $n_{in}$ and $n_{out}$ are the number of inputs and outputs of the layer.

The reasoning, step by step:

1. A layer's output is a sum of $n_{in}$ terms, each an input times a random weight.
2. The variance of that sum is $n_{in} \times \text{Var}[W] \times$ (the input's typical squared size).
3. To keep the size unchanged, set $n_{in} \times \text{Var}[W] = 1$. That is the forward half of Xavier.
4. ReLU zeroes out the negative half of its inputs, which halves the signal's squared size. To compensate, He doubles the variance: $n_{in} \times \text{Var}[W] = 2$.

He et al. report that a 30-layer network trained with their rule, while the same network with Xavier initialisation stalled completely.

### Seeing it happen

```python
import numpy as np

def final_scale(std_multiplier, layers=50, width=512, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=width)
    for _ in range(layers):
        W = rng.normal(size=(width, width)) * std_multiplier / np.sqrt(width)
        x = np.maximum(W @ x, 0)                 # linear layer followed by ReLU
    return np.sqrt((x**2).mean())                # typical size of a number after 50 layers

for name, mult in [("too small", 1.0), ("He", np.sqrt(2)), ("too large", 2.0)]:
    print(f"{name:10s} {final_scale(mult):.3g}")
```

Output:

```
too small  2.72e-08
He         0.913
too large  3.07e+07
```

Walking through it:

1. The loop sends a random vector through 50 layers, each a random matrix followed by ReLU.
2. With a multiplier of 1 (the Xavier-style forward rule, which ignores ReLU), the signal shrinks by about $\sqrt{0.5}$ per layer and ends near $10^{-8}$.
3. With $\sqrt{2}$ (He), it stays close to 1.
4. With 2, it grows by about $\sqrt{2}$ per layer and ends above $10^{7}$.

A factor of $\sqrt{2}$ in the starting scale is the difference between a working network and a dead one.

![Animation: the size of a signal after each of 50 layers for three weight scales, on a logarithmic chart](../../animations/gifs/theory/03-training/signal-through-50-layers.gif)

Animation: the code above, recording the signal's size after every layer rather than only at the end. With a multiplier of 1.0 it fades to 2.72e-08, with 2.0 it grows to 3.07e+07, and with $\sqrt{2}$ (He) it stays near 1 and ends at 0.913. Source: [initialisation_and_stability.py](../../animations/src/theory/03-training/initialisation_and_stability.py).

## What transformers do in practice

Transformers lean less on exact initialisation, because normalisation layers rescale the signal at every block.

- [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) notes that, since layer normalisation is used throughout, a simple initialisation from a normal distribution with a spread of 0.02 was enough.
- [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) added one refinement: the weights of layers that write into the residual stream are scaled down by $1/\sqrt{N}$, where $N$ is the number of residual layers.

Why the extra scaling? Every block adds its output to the residual stream. With $N$ additions of similar size, the stream's variance grows roughly $N$-fold. Shrinking each contribution by $1/\sqrt{N}$ keeps the total about constant.

## Where the normalisation goes

| | Post-LN (original transformer) | Pre-LN (GPT-2 onwards) |
|---|---|---|
| Position | After the residual add | Inside the residual branch, before the sublayer |
| Gradients at the start | Large near the output | Similar across layers |
| Needs warm-up? | Yes | Trains without it |

[Xiong et al. (2020)](https://arxiv.org/pdf/2002.04745) measured the difference on a translation task. Post-LN without warm-up reached a BLEU score of 8.45, against about 34 with warm-up. Pre-LN reached about 34 without any warm-up.

More detail is in [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md).

## Known instabilities in large runs

Good initialisation gets training started. Other problems appear later. [Wortsman et al. (2023)](https://arxiv.org/html/2309.14322) showed that two of the instabilities seen in very large models can be reproduced in small ones by raising the learning rate.

### 1. Attention logit growth

- **What happens:** the scores inside attention (query times key) grow very large. After softmax, each token attends to a single other token and nothing else. Learning stalls.
- **Why:** these scores are a product of two learned quantities, so they grow with the square of the weight size.
- **Fix:** apply layer normalisation to queries and keys before multiplying them ("qk-layernorm").

### 2. Output logit divergence

- **What happens:** the final scores over the vocabulary drift to large negative values.
- **Why it is possible:** softmax only cares about differences between scores, so nothing stops them all drifting together.
- **Fix:** weight decay, or a small penalty that keeps the scores' normalising constant near its natural value ("z-loss", with a coefficient of $10^{-4}$).

### 3. Gradients shrinking to Adam's epsilon

- **What happens:** in very large models, gradients become so small that they are comparable to the $\epsilon$ in [Adam's](optimisers-and-schedules.md) denominator ($10^{-8}$ by default). Updates then shrink towards zero.
- **Fix:** lower $\epsilon$. In one 4.8-billion-parameter test, reducing it to $10^{-15}$ improved the loss, while raising it to $10^{-6}$ caused divergence ([Wortsman et al. (2023)](https://arxiv.org/html/2309.14322)).

### 4. Loss spikes

Sudden jumps in the loss, seen across models from 7 billion to 546 billion parameters. [Molybog et al. (2023)](https://arxiv.org/pdf/2304.09871) propose a mechanism rooted in Adam:

1. Some layers, often early ones, settle into a state where gradients are tiny (below $\epsilon$), so their weights barely move.
2. With large batches, successive gradient estimates for those weights become highly correlated.
3. A rare batch pushes the gradients back above $\epsilon$. Adam's normalised updates for that whole group of weights suddenly become large and all point the same way.
4. The loss spikes.

Most spikes recover on their own within about a dozen steps.

| Mitigation | Downside |
|---|---|
| Lower the learning rate | Slower training |
| Smaller batch size | Slower training |
| Lower $\epsilon$ | Can clash with low-precision arithmetic |
| Skip the offending batch | Manual intervention; treats the symptom |

## Summary of tools

| Tool | What it stabilises | Covered in |
|---|---|---|
| Scaled initialisation | Signal size at step 0 | This note |
| Residual connections | Gradient flow through depth | [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md) |
| Pre-LN | Early training; removes dependence on warm-up | [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md) |
| Warm-up | The first few thousand steps | [Optimisers and schedules](optimisers-and-schedules.md) |
| Gradient clipping | Rare huge gradients | [Optimisers and schedules](optimisers-and-schedules.md) |
| Weight decay, z-loss | Output score drift | This note |
| qk-layernorm | Attention collapse | This note |

## Common confusions

- **Initialisation is not about finding a good starting answer.** The starting weights are random noise. Only their scale is chosen.
- **All-zero initialisation does not work.** Every unit in a layer would compute the same thing and receive the same gradient, so they would never differ. Randomness breaks that symmetry.
- **Normalisation does not make initialisation irrelevant.** It reduces sensitivity, but details such as GPT-2's residual scaling still matter at depth.
- **A loss spike is not always fatal.** Many recover unaided. The concern is the ones that do not, and the compute wasted either way.
- **Instability is not only an early-training problem.** Logit growth and Adam-related spikes can appear deep into a run.

## Related concepts

- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md)
- [Backpropagation through a transformer](backpropagation.md)
- [Optimisers and schedules](optimisers-and-schedules.md)
- [Feed-forward networks and activations](../02-architecture/feed-forward-and-activations.md)
- [Self-attention](../02-architecture/self-attention.md)

## Sources

- [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf) (Glorot and Bengio, 2010)
- [Delving Deep into Rectifiers](https://arxiv.org/pdf/1502.01852) (He et al., 2015)
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Radford et al., 2018)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019)
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/pdf/2002.04745) (Xiong et al., 2020)
- [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/html/2309.14322) (Wortsman et al., 2023)
- [A Theory on Adam Instability in Large-Scale Machine Learning](https://arxiv.org/pdf/2304.09871) (Molybog et al., 2023)
