# Probability essentials

## In one sentence

An LLM's output is a probability distribution over the next token, and a handful of ideas (softmax, log-probability, entropy, cross-entropy, KL divergence and likelihood) are enough to read every loss, metric and sampling setting that appears in this corpus.

## Why it matters

- The training loss is a cross-entropy. Perplexity is its exponential.
- Temperature, top-p and other sampling controls all reshape a probability distribution.
- Distillation and preference tuning work by keeping one distribution close to another, which is what KL divergence measures.
- Most numerical bugs in this area come from handling very small probabilities badly.

## The pieces at a glance

| Idea | Question it answers | Formula |
|---|---|---|
| Softmax | How do scores become probabilities? | $p_i = e^{z_i} / \sum_j e^{z_j}$ |
| Surprisal | How surprising was this outcome? | $-\log p(x)$ |
| Entropy | How uncertain is this distribution? | $H(p) = -\sum_x p(x) \log p(x)$ |
| Cross-entropy | How surprised is model $q$ by data from $p$? | $H(p, q) = -\sum_x p(x) \log q(x)$ |
| KL divergence | How much extra surprise comes from using $q$ instead of $p$? | $D_{KL}(p \parallel q) = \sum_x p(x) \log \frac{p(x)}{q(x)}$ |
| Likelihood | How probable is the observed data under the model? | $\prod_t q(x_t \mid x_{<t})$ |

The rest of this note takes them one at a time.

## Step 1: softmax turns scores into probabilities

The model's last step produces one raw score per token, called a logit. See [Embeddings and unembedding](embeddings-and-unembedding.md). Logits can be any real number.

Softmax makes them a valid distribution:

1. Exponentiate each logit. Now everything is positive.
2. Divide by the total. Now everything sums to 1.

Three properties worth knowing:

- **Only differences matter.** Adding the same constant to every logit changes nothing.
- **Gaps are multiplicative.** A logit that is larger by 1 means a probability larger by a factor of $e \approx 2.72$.
- **Temperature.** Dividing the logits by $T$ before the softmax sharpens the distribution when $T < 1$ and flattens it when $T > 1$. [Hinton et al. (2015)](https://arxiv.org/pdf/1503.02531) use a raised temperature to produce softer targets for distillation, and [Decoding and sampling](../04-generation/decoding-and-sampling.md) uses it to control randomness, with an animation of the bars changing shape under [Temperature](../04-generation/decoding-and-sampling.md#temperature).

## Step 2: work in log-probabilities

Probabilities of long texts are tiny. A model that assigns each of 1,000 tokens a probability of 0.1 gives the whole text a probability of $10^{-1000}$, far below what a floating-point number can hold.

Logarithms fix this:

- Products become sums: $\log(ab) = \log a + \log b$.
- The log-probability of that text is simply $1000 \times \log 0.1 \approx -2303$.

So in practice everything is done with log-probabilities. The loss functions take logits directly for the same reason. PyTorch's [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.12/generated/torch.nn.CrossEntropyLoss.html) expects unnormalised logits and is documented as equivalent to a log-softmax followed by a negative log-likelihood loss.

## Step 3: the chain rule makes text a sequence of predictions

The probability of a whole text factorises into next-token predictions. [Bengio et al. (2003)](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) write a statistical language model in exactly this form:

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

This is an identity, not an approximation. It is why "predict the next token" is enough to define a probability for any text. See [The language modelling objective](language-modelling-objective.md).

## Step 4: surprisal and entropy

**Surprisal** is $-\log p(x)$: the less probable an outcome, the more surprising it is. A certain event has zero surprisal, and halving an outcome's probability adds one bit ([Dive into Deep Learning](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html)).

**Entropy** is the average surprisal of a distribution. It measures uncertainty:

- A distribution with all its mass on one token has entropy 0.
- A uniform distribution over $V$ tokens has the maximum, $\log V$.

**Units.** The base of the logarithm sets the unit. [Shannon (1948)](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) notes that base 2 gives bits. Base $e$ gives nats, which is what training losses are reported in. One bit is $\ln 2 \approx 0.693$ nats.

## Step 5: cross-entropy and KL divergence

Now take two distributions: the true one $p$, and the model's $q$.

- **Cross-entropy** $H(p, q)$ is the model's average surprisal when the data really comes from $p$.
- **KL divergence** $D_{KL}(p \| q)$ is the extra surprisal caused by using $q$ rather than the truth.

They are linked by one identity:

$$H(p, q) = H(p) + D_{KL}(p \| q)$$

Dive into Deep Learning reads this as follows:

- $H(p)$ is an irreducible floor. It is fixed by the data, and no model can go below it.
- $D_{KL}$ is never negative, and is zero only when the model matches the truth.

So minimising cross-entropy and minimising KL divergence are the same thing, since they differ by a constant the model cannot change.

**KL is not symmetric.** $D_{KL}(p \| q)$ and $D_{KL}(q \| p)$ are generally different numbers, so the direction must always be stated. The snippet below shows a case.

![Diagram: a bar of 1.190 nats for the cross-entropy of p and q, made of the entropy of p, 0.613, and the KL divergence of p and q in that order, 0.577. Below it, a longer bar of 0.745 for the KL divergence with p and q swapped](../../visuals/diagrams/theory/01-foundations/cross-entropy-split.svg)

Diagram: the case from the snippet, drawn to scale. Training can shrink only the right-hand part of the upper bar (yellow), because the entropy belongs to the data. The violet bar measures the same pair with the roles swapped. It starts from its own zero, at the grey line, and has nothing to do with the entropy beside it. Source: [probability_essentials_diagrams.py](../../visuals/src/theory/01-foundations/probability_essentials_diagrams.py).

## Step 6: likelihood and the training loss

**Likelihood** is the probability the model assigns to the data that was actually observed. Training by maximum likelihood means adjusting the weights to make that probability as high as possible.

In training, the "true distribution" at each position is one-hot: all its mass is on the token that actually came next. The cross-entropy then collapses to a single term:

$$\text{loss} = -\log q(\text{correct token})$$

Averaged over all positions, this is the negative log-likelihood per token. So three phrases describe one quantity:

- minimising cross-entropy,
- minimising negative log-likelihood,
- maximising likelihood.

**Perplexity** is $e^{\text{loss}}$. A loss of $\ln 10 \approx 2.30$ nats is a perplexity of 10: the model is as uncertain as if choosing uniformly among 10 tokens.

## All of it in NumPy

```python
import numpy as np

# 1. Softmax: scores -> probabilities
def softmax_naive(z): e = np.exp(z); return e / e.sum()
def softmax(z):       e = np.exp(z - z.max()); return e / e.sum()      # subtract the largest score first

z = np.array([2.0, 1.0, 0.0, -1.0])
print(softmax(z).round(3), softmax(z + 100).round(3))                  # adding a constant changes nothing
with np.errstate(over="ignore", invalid="ignore"):
    print(softmax_naive(z + 1000), softmax(z + 1000).round(3))         # naive version overflows

# 2. Log-probabilities, computed without ever forming tiny probabilities
def log_softmax(z): m = z.max(); return z - (m + np.log(np.exp(z - m).sum()))
big = np.array([0.0, -800.0])
with np.errstate(divide="ignore"):
    print(np.log(softmax(big)), log_softmax(big))                      # log(0) = -inf versus the right answer

# 3. Entropy, cross-entropy and KL divergence (in nats)
H  = lambda p:    -(p * np.log(p)).sum()
CE = lambda p, q: -(p * np.log(q)).sum()
KL = lambda p, q:  (p * np.log(p / q)).sum()

p = np.array([0.8, 0.15, 0.05])          # "true" distribution
q = np.array([0.3, 0.3, 0.4])            # model's distribution
print(f"H(p)={H(p):.3f}  CE(p,q)={CE(p, q):.3f}  KL(p||q)={KL(p, q):.3f}  KL(q||p)={KL(q, p):.3f}")
print(np.isclose(CE(p, q), H(p) + KL(p, q)))                           # cross-entropy = entropy + KL
print(f"uniform over 4: {H(np.full(4, 0.25)):.3f} = ln 4 = {np.log(4):.3f} nats = {H(np.full(4, 0.25)) / np.log(2):.0f} bits")

# 4. One-hot target: cross-entropy is just minus the log-probability of the right answer
target = 0
print(f"loss={-np.log(q[target]):.3f}  perplexity={np.exp(-np.log(q[target])):.2f}")

# 5. Temperature reshapes the distribution; entropy measures by how much
for T in (0.5, 1.0, 2.0):
    print(T, softmax(z / T).round(3), f"entropy {H(softmax(z / T)):.3f}")
```

Output:

```
[0.644 0.237 0.087 0.032] [0.644 0.237 0.087 0.032]
[nan nan nan nan] [0.644 0.237 0.087 0.032]
[  0. -inf] [   0. -800.]
H(p)=0.613  CE(p,q)=1.190  KL(p||q)=0.577  KL(q||p)=0.745
True
uniform over 4: 1.386 = ln 4 = 1.386 nats = 2 bits
loss=1.204  perplexity=3.33
0.5 [0.865 0.117 0.016 0.002] entropy 0.455
1.0 [0.644 0.237 0.087 0.032] entropy 0.948
2.0 [0.455 0.276 0.167 0.102] entropy 1.245
```

Walking through it:

1. **Softmax.** Adding 100 to every logit leaves the probabilities unchanged. Adding 1,000 breaks the naive version, because $e^{1002}$ overflows, while subtracting the largest logit first gives the right answer.
2. **Log-probabilities.** Taking the log of a softmax fails when a probability rounds to zero: it returns minus infinity. Computing the log-softmax directly gives the true value, $-800$.
3. **Entropy, cross-entropy, KL.** With these two distributions the cross-entropy (1.190) equals the entropy (0.613) plus the KL divergence (0.577). The two directions of KL differ: 0.577 against 0.745.
4. **Uniform case.** Four equally likely outcomes have entropy $\ln 4 = 1.386$ nats, which is exactly 2 bits.
5. **One-hot target.** If the correct token is the first one, the loss is $-\ln 0.3 = 1.204$ and the perplexity is 3.33.
6. **Temperature.** Lower temperature concentrates the mass and lowers the entropy; higher temperature spreads it and raises the entropy.

## Where each idea appears in the corpus

| Idea | Where it is used |
|---|---|
| Softmax | Output probabilities; attention weights in [Self-attention](../02-architecture/self-attention.md) |
| Cross-entropy, perplexity | [The language modelling objective](language-modelling-objective.md) |
| Temperature, top-p | [Decoding and sampling](../04-generation/decoding-and-sampling.md) |
| Soft targets (a full distribution as the target) | [Distillation and synthetic data](../03-training/distillation-and-synthetic-data.md) |
| KL divergence, log-probabilities of whole responses | [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md) |
| Stable softmax in pieces | The online softmax in [FlashAttention](../../hardware-engineering/02-inference-optimisation/flash-attention.md) |

## Are the probabilities trustworthy?

A model is **calibrated** if, among the predictions it makes with 80% confidence, about 80% are right.

[Guo et al. (2017)](https://arxiv.org/pdf/1706.04599) found that modern neural networks of the time were poorly calibrated, and that a very simple fix worked well: temperature scaling, which divides the logits by one learned number. Their study covered image and document classifiers, not LLMs, so treat it as background and not as a statement about current models.

A related training trick is label smoothing, which replaces the one-hot target with a mixture of the true label and a uniform distribution. PyTorch exposes it as the `label_smoothing` argument of `CrossEntropyLoss`.

## Common confusions

- **Logits are not probabilities.** They can be negative and need not sum to anything. Only after softmax are they a distribution.
- **Cross-entropy is not entropy.** Entropy involves one distribution. Cross-entropy involves two, and is always at least as large.
- **A loss of zero is usually impossible.** The floor is the entropy of the data. Real text is genuinely unpredictable.
- **KL divergence is not a distance.** It is not symmetric, so "the KL between $p$ and $q$" is ambiguous.
- **Nats versus bits.** A loss of 2.0 nats and a loss of 2.0 bits are different. Divide nats by 0.693 to get bits.
- **High probability is not the same as correct.** The probability reflects the training text, not the truth of a statement.

## Related concepts

- [Embeddings and unembedding](embeddings-and-unembedding.md): where the logits come from.
- [The language modelling objective](language-modelling-objective.md): cross-entropy and perplexity in training.
- [Decoding and sampling](../04-generation/decoding-and-sampling.md): reshaping the distribution at generation time.
- [Distillation and synthetic data](../03-training/distillation-and-synthetic-data.md): matching a teacher's distribution.
- [Backpropagation through a transformer](../03-training/backpropagation.md): how the loss becomes gradients.

## Sources

- [Entropy, Cross-Entropy, and KL Divergence](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html) (Dive into Deep Learning)
- [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (Shannon, 1948)
- [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (Bengio et al., 2003)
- [torch.nn.CrossEntropyLoss, PyTorch documentation](https://docs.pytorch.org/docs/2.12/generated/torch.nn.CrossEntropyLoss.html)
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/pdf/1503.02531) (Hinton et al., 2015)
- [On Calibration of Modern Neural Networks](https://arxiv.org/pdf/1706.04599) (Guo et al., 2017)
