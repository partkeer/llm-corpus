# Optimisers and schedules

## In one sentence

The optimiser is the rule that turns gradients into weight updates; nearly all LLMs use AdamW, with a learning rate that ramps up at the start, decays along a cosine curve, and with gradients clipped to a maximum size.

## Why it matters

- [Backpropagation](backpropagation.md) says which direction reduces the loss. The optimiser decides how far to move, and that choice makes the difference between a model that trains and one that diverges.
- The same handful of settings (learning rate, warm-up, betas, weight decay, clipping) appears in every training recipe. Knowing what each does makes those recipes readable.
- The optimiser's own state takes memory: AdamW keeps two extra numbers per weight.

## Starting point: gradient descent

The simplest rule: move each weight a small step against its gradient.

$$w \leftarrow w - \eta \, g$$

- $g$ is the gradient for that weight.
- $\eta$ is the **learning rate**, the step size.

"Stochastic" gradient descent (SGD) means the gradient comes from a small random batch rather than the whole dataset.

Two problems with the plain rule:

1. **One step size for all weights.** Some weights have gradients thousands of times larger than others. A step that suits one is useless or destructive for another.
2. **Noise.** Each batch gives a slightly different gradient, so the path zigzags.

## Adam, one line at a time

[Adam (Kingma and Ba, 2014)](https://arxiv.org/pdf/1412.6980) fixes both. For each weight it keeps two running averages.

| Step | Formula | Plain meaning |
|---|---|---|
| 1 | $m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t$ | Smoothed gradient: which way have we been heading lately? |
| 2 | $v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$ | Smoothed squared gradient: how big are this weight's gradients typically? |
| 3 | $\hat m_t = m_t/(1-\beta_1^t)$, $\hat v_t = v_t/(1-\beta_2^t)$ | Correct for both averages starting at zero |
| 4 | $w_t = w_{t-1} - \eta\,\hat m_t/(\sqrt{\hat v_t} + \epsilon)$ | Step in the smoothed direction, scaled by the typical gradient size |

What this buys:

- **Step 1 (momentum)** averages out batch-to-batch noise.
- **Step 4's division** gives every weight its own effective step size. A weight with large gradients is divided by a large number; a weight with tiny gradients by a tiny one.
- The paper notes the result: the update does not change if all gradients are rescaled, and each step is roughly bounded by the learning rate.
- $\epsilon$ is a small constant that prevents division by zero.

The paper's suggested defaults are $\eta = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. LLM recipes usually lower $\beta_2$ (see the table further down).

![Animation: two weights with gradients of 100 and 0.001 stepping under plain gradient descent and under Adam](../../visuals/gifs/theory/03-training/adam-per-weight-steps.gif)

Animation: the two-weight example from the code further down, with a learning rate of 0.01. Plain descent moves the first weight by 1.0, far off the chart, and the second by 0.00001. Adam divides each gradient by that weight's own typical gradient size, so both step by exactly 0.01. Source: [optimisers_and_schedules.py](../../visuals/src/theory/03-training/optimisers_and_schedules.py).

## From Adam to AdamW

**Weight decay** shrinks every weight slightly towards zero at each step. It discourages the model from relying on a few very large weights.

The traditional way to add it is to put a penalty on weight size into the loss (L2 regularisation). [Loshchilov and Hutter (2017)](https://arxiv.org/pdf/1711.05101) pointed out that this misbehaves with Adam:

- The penalty's gradient passes through Adam's division step along with everything else.
- So weights with large gradients end up decayed less than weights with small ones.

AdamW applies the shrink directly to the weights, outside the Adam step. This is **decoupled** weight decay. The paper reports it makes the best weight-decay setting and the best learning rate much more independent of each other, which simplifies tuning.

## The learning-rate schedule

The learning rate is not constant. The standard shape has two phases.

![Diagram: learning rate against training step. The rate climbs in a straight line to 3 × 10⁻⁴ at step 2,000, then follows an S-shaped curve down through 1.65 × 10⁻⁴ at step 51,000 to 0.3 × 10⁻⁴ at step 100,000. An inset enlarges the first 4,000 steps.](../../visuals/diagrams/theory/03-training/warmup-and-cosine.svg)

Diagram: the schedule that the code below computes. Warm-up is a straight climb, but it takes only 2% of the run, so the corner shows it enlarged. The decay then starts slowly, speeds up and slows down again. The middle half of it (yellow) makes about 71% of the whole drop, by my arithmetic. It ends at a tenth of the peak, not at zero. Source: [optimisers_and_schedules_diagrams.py](../../visuals/src/theory/03-training/optimisers_and_schedules_diagrams.py).

### Warm-up

For the first few thousand steps the rate climbs linearly from zero to its peak.

Why:

- At step 1 the running averages hold almost no information and the weights are random.
- Large early steps can do permanent damage. Post-LN transformers in particular fail without warm-up ([Xiong et al. (2020)](https://arxiv.org/pdf/2002.04745)); see [Initialisation and training stability](initialisation-and-stability.md).
- Longer warm-up also makes the final result less sensitive to the choice of peak rate ([Wortsman et al. (2023)](https://arxiv.org/html/2309.14322)).

### Decay

After warm-up the rate falls, so that late training makes fine adjustments rather than large jumps.

- The original transformer used an inverse-square-root decay after 4,000 warm-up steps ([Vaswani et al. (2017)](https://arxiv.org/pdf/1706.03762)).
- Most LLMs now use **cosine decay**, from [Loshchilov and Hutter (2016)](https://arxiv.org/pdf/1608.03983):

$$\eta_t = \eta_{min} + \tfrac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\pi \, \tfrac{t}{T}\right)\right)$$

It starts at $\eta_{max}$, falls slowly at first, fastest in the middle, and flattens out at $\eta_{min}$.

## Gradient clipping

Occasionally a batch produces an enormous gradient. One such step can wreck the model.

**Norm clipping** ([Pascanu et al. (2012)](https://arxiv.org/pdf/1211.5063)) caps the gradient's overall length:

- Compute the length (norm) of the whole gradient.
- If it exceeds a threshold, scale the whole gradient down to that threshold.
- The direction is unchanged; only the size is capped.

The paper's picture: the loss surface sometimes has a steep wall. A normal step at the wall launches the weights far away. Clipping keeps the step small so training can continue.

![Diagram: a contour map of a loss surface over two weights, with a wide shallow valley and a steep wall on its right. From a point on the wall, a long red arrow, the raw step, crosses the whole valley. A short yellow arrow, the clipped step, points the same way and ends on a dashed circle around the point.](../../visuals/diagrams/theory/03-training/gradient-clipping.svg)

Diagram: a made-up loss surface seen from above. Each line joins points of equal loss, so crowded lines mean a steep slope. The clipped step (yellow) lies along the raw one and stops at the threshold. The dashed circle shows the longest step allowed from this point. A real model has billions of weights rather than two, but the rule is the same. Source: [optimisers_and_schedules_diagrams.py](../../visuals/src/theory/03-training/optimisers_and_schedules_diagrams.py).

## All three in code

```python
import numpy as np

def lr_at(step, peak=3e-4, warmup=2000, total=100_000, floor=0.1):
    if step < warmup:                                   # linear warm-up from 0 to the peak
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)       # 0 at end of warm-up, 1 at the end
    cosine = 0.5 * (1 + np.cos(np.pi * progress))       # glides from 1 down to 0
    return peak * (floor + (1 - floor) * cosine)        # ends at floor * peak

def clip(grad, max_norm=1.0):
    norm = np.linalg.norm(grad)
    return grad * min(1.0, max_norm / norm)             # shrink only if the gradient is too long

def adamw_step(w, grad, m, v, t, lr, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):
    m = b1 * m + (1 - b1) * grad                        # 1. running average of gradients
    v = b2 * v + (1 - b2) * grad**2                     # 2. running average of squared gradients
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)     # 3. correct the bias from starting at zero
    w = w - lr * m_hat / (np.sqrt(v_hat) + eps)         # 4. Adam step: each weight gets its own scale
    w = w - lr * wd * w                                 # 5. decoupled weight decay: shrink towards zero
    return w, m, v

for s in [0, 1000, 2000, 51_000, 100_000]:
    print(s, f"{lr_at(s):.2e}")

w = np.array([1.0, 1.0]); m = v = np.zeros(2)
grad = np.array([100.0, 0.001])                         # two weights with wildly different gradients
w1, m, v = adamw_step(w, grad, m, v, t=1, lr=0.01, wd=0.0)
print((w - w1).round(4))                                # [0.01 0.01]: same step size for both
print(np.linalg.norm(clip(np.array([30.0, 40.0]))))     # 1.0
```

Output:

```
0 0.00e+00
1000 1.50e-04
2000 3.00e-04
51000 1.65e-04
100000 3.00e-05
[0.01 0.01]
1.0
```

Reading the output:

1. **The schedule.** The rate is zero at step 0, half the peak midway through warm-up, at its peak at step 2,000, and ends at 10% of the peak.
2. **Adam's scaling.** Two weights with gradients of 100 and 0.001 both move by exactly the learning rate, 0.01. The gradient's size has been divided out; only its sign and consistency matter.
3. **Clipping.** A gradient of length 50 is scaled down to length 1.

## What real recipes look like

| Setting | [Original transformer (2017)](https://arxiv.org/pdf/1706.03762) | [LLaMA (2023)](https://arxiv.org/pdf/2302.13971) | [Llama 3 405B (2024)](https://arxiv.org/pdf/2407.21783) |
|---|---|---|---|
| Optimiser | Adam | AdamW | AdamW |
| $\beta_1$, $\beta_2$ | 0.9, 0.98 | 0.9, 0.95 | Not stated |
| Peak learning rate | Set by formula | $3 \times 10^{-4}$ (smaller models), $1.5 \times 10^{-4}$ (larger) | $8 \times 10^{-5}$ |
| Warm-up | 4,000 steps | 2,000 steps | 8,000 steps |
| Decay | Inverse square root | Cosine to 10% of peak | Cosine to $8 \times 10^{-7}$ over 1.2 million steps |
| Weight decay | None listed | 0.1 | Not stated |
| Gradient clipping | None listed | 1.0 | Not stated |
| Batch size | About 25,000 tokens per side | 4 million tokens | 4 million tokens, later raised to 16 million |

Two patterns:

- **Bigger models use smaller learning rates.** GPT-3's rate falls steadily from $6 \times 10^{-4}$ for its 125M model to $0.6 \times 10^{-4}$ for the 175B model ([Brown et al. (2020)](https://arxiv.org/pdf/2005.14165)).
- **Batches are huge.** Millions of tokens per step give a low-noise gradient and keep thousands of GPUs busy.

## Trade-offs

| Setting | Too low | Too high |
|---|---|---|
| Learning rate | Slow training; wasted compute | Loss spikes or divergence |
| Warm-up length | Early instability | Wasted steps at a low rate |
| $\beta_2$ | Noisy scaling | Slow to react when gradient sizes change |
| Weight decay | Weights and output scores can grow unchecked | Model is held back from fitting the data |
| Clipping threshold | Every step is clipped; slow progress | Rare bad batches cause damage |

## Common confusions

- **Adam does not remove the need to tune the learning rate.** It makes steps comparable across weights, but the overall step size still matters.
- **L2 regularisation and weight decay are the same for SGD but not for Adam.** That difference is the whole point of AdamW.
- **Clipping does not change the gradient's direction.** It rescales the whole vector. (Clipping each number separately, "value clipping", would change direction and is less common.)
- **A "step" is one weight update, not one pass through the data.** LLM pretraining usually sees most of its data once.
- **The optimiser has memory cost.** AdamW stores $m$ and $v$ for every weight. Together with the weight itself and its gradient, that is four numbers per weight during training, before counting activations.

## Related concepts

- [Backpropagation through a transformer](backpropagation.md)
- [Initialisation and training stability](initialisation-and-stability.md)
- [Scaling laws](scaling-laws.md)
- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md)

## Sources

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/pdf/1412.6980) (Kingma and Ba, 2014)
- [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/pdf/1711.05101) (Loshchilov and Hutter, 2017)
- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/pdf/1608.03983) (Loshchilov and Hutter, 2016)
- [On the difficulty of training recurrent neural networks](https://arxiv.org/pdf/1211.5063) (Pascanu et al., 2012)
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/pdf/2002.04745) (Xiong et al., 2020)
- [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/html/2309.14322) (Wortsman et al., 2023)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
- [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783) (Meta, 2024)
- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/pdf/2005.14165) (Brown et al., 2020)
