# Normalisation and residual connections

## In one sentence

Residual connections give information and gradients a direct path through a deep stack of layers, and normalisation keeps the numbers on that path at a stable scale.

## Why it matters

- Without these two ingredients, a network with dozens of layers is very hard to train.
- Where the normalisation sits (before or after each sub-block) decides whether training needs a careful learning-rate warm-up.
- The residual path is also the best mental model for what a transformer is doing. Interpretability research is built on it.

## Residual connections

### The problem

[He et al. (2015)](https://arxiv.org/pdf/1512.03385) observed that making a plain network deeper could make it worse, even on the training data. This is not overfitting. The deeper network simply could not be optimised well.

### The fix

Instead of asking a block to produce its full output, ask it to produce a change to its input:

$$y = x + F(x)$$

- $x$ is the input, passed through untouched on a shortcut.
- $F(x)$ is whatever the block computes.
- If the best thing a block can do is nothing, it only has to learn $F(x) = 0$, which is easy.

The shortcut adds no parameters and almost no compute.

The shortcut also helps training. In the backward pass an add copies the gradient unchanged to both of its inputs, so the gradient reaches $x$ directly, however deep the stack. The animation in [Backpropagation](../03-training/backpropagation.md#the-chain-rule-on-a-graph) shows that rule on a small graph.

### The residual stream view

In a transformer, every attention block and every feed-forward block is wrapped this way. This suggests a useful picture:

1. Each token has a running vector, the **residual stream**, that flows from the embedding to the output.
2. Each block **reads** from the stream, computes something, and **writes** its result back by addition.
3. No block overwrites the stream. Later blocks see the sum of everything written so far.

This is why the tensor shape never changes between layers (see [Transformer overview](transformer-overview.md)).

![Animation: attention and feed-forward blocks reading from one token's residual stream and adding their outputs back](../../visuals/gifs/theory/02-architecture/residual-stream-read-write.gif)

Animation: one token's stream as a track running up from the embedding. Each block reads the track and adds its output back at a plus sign, so the track gains a stripe and nothing is overwritten. On the way back, the gradient runs straight down the track, with a copy turning off into each block. Source: [normalisation_and_residuals.py](../../visuals/src/theory/02-architecture/normalisation_and_residuals.py).

## Normalisation

### The problem

Each block adds to the stream, so the size of the numbers can drift as depth grows. Blocks then receive inputs at unpredictable scales, which destabilises training.

### LayerNorm

[Layer normalisation (Ba et al., 2016)](https://arxiv.org/pdf/1607.06450) rescales each token's vector on its own:

1. Compute the mean $\mu$ of the vector's entries.
2. Compute their standard deviation $\sigma$.
3. Subtract the mean and divide by the standard deviation.
4. Multiply by a learned gain $g$ and add a learned bias $b$.

$$\text{LayerNorm}(a)_i = g_i \cdot \frac{a_i - \mu}{\sigma} + b_i$$

Statistics are computed per example, across the features. Batch normalisation instead computes them per feature, across the batch. LayerNorm therefore does not depend on batch size and behaves identically in training and inference, which suits variable-length text.

![Diagram: the same four-by-four table of numbers twice, examples down the side and features across the top. LayerNorm takes the mean and spread of one row. Batch normalisation takes them of one column.](../../visuals/diagrams/theory/02-architecture/layernorm-vs-batchnorm.svg)

Diagram: one table of numbers, normalised in two ways. Yellow marks the numbers that share one mean and one standard deviation (σ). LayerNorm needs only its own row, so the other examples cannot affect it. Example 2 is the vector from the worked example in the next section. The other rows are made up, and the column's figures are my arithmetic. In a language model, each token's vector counts as an example. Source: [normalisation_and_residuals_diagrams.py](../../visuals/src/theory/02-architecture/normalisation_and_residuals_diagrams.py).

### RMSNorm

[RMSNorm (Zhang and Sennrich, 2019)](https://arxiv.org/pdf/1910.07467) asks whether subtracting the mean is needed at all. Its hypothesis is that the rescaling does the useful work, not the re-centring.

$$\text{RMSNorm}(a)_i = g_i \cdot \frac{a_i}{\text{RMS}(a)}, \qquad \text{RMS}(a) = \sqrt{\frac{1}{n}\sum_{j=1}^{n} a_j^2}$$

- One fewer statistic to compute, and no bias.
- The paper reports speed-ups of 7% to 64% over LayerNorm across models, with comparable quality.
- The [LLaMA paper](https://arxiv.org/pdf/2302.13971) adopts it in place of LayerNorm.

Worked example for the vector $a = [3, -4, 0, 0]$ with gain 1:

| Step | LayerNorm | RMSNorm |
|---|---|---|
| Mean | $-0.25$ | not used |
| Scale | $\sigma \approx 2.49$ | $\text{RMS} = \sqrt{25/4} = 2.5$ |
| Result | $[1.31, -1.51, 0.10, 0.10]$ | $[1.2, -1.6, 0, 0]$ |

The results are close. RMSNorm keeps zeros at zero because it does not shift the vector.

## Where to put the normalisation: pre-norm vs post-norm

| | Post-norm (original, 2017) | Pre-norm (modern) |
|---|---|---|
| Formula | $x \leftarrow \text{Norm}(x + F(x))$ | $x \leftarrow x + F(\text{Norm}(x))$ |
| Is the shortcut path clean? | No, the norm sits on it | Yes |
| Needs learning-rate warm-up? | Yes, and is sensitive to it | Much less |
| Extra step | None | One final norm before the output |

The original transformer used post-norm: $\text{LayerNorm}(x + \text{Sublayer}(x))$ ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).

[Xiong et al. (2020)](https://arxiv.org/pdf/2002.04745) explain the difference:

- With post-norm, gradients near the output are large at the start of training. A normal learning rate then causes instability, so training must begin with a very small learning rate and ramp up.
- With pre-norm, gradients are well behaved across layers from the start. The paper shows warm-up can be removed and training converges faster.

In pre-norm, the stream itself is never normalised between layers. Only each block's private copy of the input is. This is the "clean shortcut" that makes very deep models trainable.

![Diagram: two layers of each design side by side. In post-norm a normalisation box sits on the main line after every addition, four in all. In pre-norm the boxes sit on the side branches, and the main line meets only one, just before the output.](../../visuals/diagrams/theory/02-architecture/pre-norm-vs-post-norm.svg)

Diagram: follow the shortcut (yellow) from input to output. In post-norm it runs into a normalisation after every addition, four times in two layers. In pre-norm nothing but additions touches it until the final normalisation. The attention and feed-forward blocks are the same in both designs. The embedding and unembedding are left out. Source: [normalisation_and_residuals_diagrams.py](../../visuals/src/theory/02-architecture/normalisation_and_residuals_diagrams.py).

## Common confusions

- **Normalisation is not regularisation here.** Its job is numerical stability, not preventing overfitting.
- **Pre-norm needs a final norm.** Because the stream is never normalised on the way, one last normalisation is applied before the unembedding.
- **LayerNorm and BatchNorm are different axes of the same idea.** One averages over features, the other over examples.

## Related concepts

- [Transformer overview](transformer-overview.md)
- [Feed-forward layers and activations](feed-forward-and-activations.md)
- [Self-attention](self-attention.md)
- [Residual stream and circuits](../06-interpretability/residual-stream-and-circuits.md)

## Sources

- [Deep Residual Learning for Image Recognition](https://arxiv.org/pdf/1512.03385) (He et al., 2015)
- [Layer Normalization](https://arxiv.org/pdf/1607.06450) (Ba, Kiros, Hinton, 2016)
- [Root Mean Square Layer Normalization](https://arxiv.org/pdf/1910.07467) (Zhang, Sennrich, 2019)
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/pdf/2002.04745) (Xiong et al., 2020)
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
