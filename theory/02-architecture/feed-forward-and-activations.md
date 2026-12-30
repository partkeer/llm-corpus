# Feed-forward layers and activation functions

## In one sentence

After attention has gathered information from other tokens, the feed-forward layer processes each token's vector on its own through a small two-step neural network.

## Why it matters

- It holds about two thirds of a transformer's parameters (see the count below).
- It is where each token's vector is transformed using what the model has learned, as opposed to mixed with other tokens.
- The activation function inside it is one of the few parts of the 2017 design that modern models have replaced.

## How the classic feed-forward layer works

Also called the MLP (multi-layer perceptron) block. For one token's vector $x$ of width $D$:

1. **Expand.** Multiply by a matrix $W_1$ to go from width $D$ to a wider hidden size, classically $4D$.
2. **Activate.** Apply a non-linear function to every entry.
3. **Contract.** Multiply by a matrix $W_2$ to go back to width $D$.

$$\text{FFN}(x) = W_2 \, f(W_1 x)$$

The 2017 base transformer used $D = 512$ and a hidden size of 2,048, with ReLU as $f$ ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).

The same weights are applied to every token position independently. No information moves between tokens here.

### Why the non-linearity is essential

Two matrix multiplications in a row collapse into one matrix. Without step 2, the whole block would be a single linear map, and stacking layers would add no expressive power.

![Animation: a vector of 4 cells widened to 16, part of it switched off by ReLU and narrowed back to 4; then, with ReLU removed, the two matrices merge into one](../../visuals/gifs/theory/02-architecture/feed-forward-expand-contract.gif)

Animation: the three steps above, then the reason for step 2. $W_1$ widens the vector to four times its width, ReLU sets the negative entries to zero, and $W_2$ narrows it again. With ReLU taken away the output changes, and the two matrices fold into the single matrix $W_2 W_1$, which gives exactly that output. The drawing uses $D = 4$ and a hidden width of 16 where the 2017 transformer used 512 and 2,048. The numbers in $x$, $W_1$ and $W_2$ are illustrative. Source: [feed_forward_and_activations.py](../../visuals/src/theory/02-architecture/feed_forward_and_activations.py).

## Parameter share

With the classic design and $D$ equal to heads × head size:

| Block | Matrices | Parameters |
|---|---|---|
| Attention | Query, key, value, output: four of $D \times D$ | $4D^2$ |
| Feed-forward | $D \times 4D$ and $4D \times D$ | $8D^2$ |

So the feed-forward block is $8/(8+4) = 2/3$ of each layer. General formulas are in [How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/).

## Activation functions

### ReLU

$$\text{ReLU}(x) = \max(0, x)$$

A hard gate: negative inputs become zero, positive inputs pass unchanged.

### GELU

$$\text{GELU}(x) = x \cdot \Phi(x)$$

$\Phi(x)$ is the probability that a standard normal variable is below $x$. From [Hendrycks and Gimpel (2016)](https://arxiv.org/pdf/1606.08415):

- ReLU gates an input by its sign. GELU weights an input by its value.
- Large positive inputs pass almost unchanged. Large negative inputs go to nearly zero. Inputs near zero are partly let through.
- The curve is smooth, with a small dip below zero for slightly negative inputs.

### Swish (SiLU)

$$\text{Swish}(x) = x \cdot \sigma(x)$$

$\sigma$ is the logistic sigmoid. The shape is very close to GELU. The GELU paper itself notes $x \cdot \sigma(1.702x)$ as a fast approximation of GELU.

### Values side by side

| $x$ | ReLU | GELU | Swish |
|---|---|---|---|
| $-3$ | 0 | $-0.004$ | $-0.142$ |
| $-1$ | 0 | $-0.159$ | $-0.269$ |
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0.841 | 0.731 |
| 3 | 3 | 2.996 | 2.858 |

![Diagram: three curves from -3 to 3. ReLU is flat at zero and then turns sharply into a straight line. GELU and Swish bend smoothly and dip below zero for negative inputs. An enlargement shows the dip, where Swish goes deeper than GELU.](../../visuals/diagrams/theory/02-architecture/activation-curves.svg)

Diagram: the table as curves, with its values as dots. The frame (yellow) enlarges the part below zero, stretched upwards about eight times more than sideways. There ReLU is flat, while GELU and Swish dip and come back up. The values written in the enlargement are for $x = -1$. For large positive inputs all three curves almost meet. Source: [feed_forward_and_activations_diagrams.py](../../visuals/src/theory/02-architecture/feed_forward_and_activations_diagrams.py).

## The gated design: SwiGLU

[Shazeer (2020)](https://arxiv.org/pdf/2002.05202) replaced the single expand-then-activate step with two parallel branches that multiply each other:

$$\text{FFN}_{\text{SwiGLU}}(x) = W_2 \,\big(\text{Swish}(W x) \otimes V x\big)$$

Step by step:

1. Compute one branch $Wx$ and pass it through Swish. Think of this as a set of soft gates.
2. Compute a second branch $Vx$ with no activation. Think of this as the content.
3. Multiply the two branches entry by entry. Each gate scales its matching content entry.
4. Contract back to width $D$ with $W_2$.

![Diagram: on the left, the classic layer widens a vector from D to 4D, applies ReLU and narrows it again. On the right, SwiGLU makes two vectors of width 8/3 D, passes one through Swish to act as gates, multiplies the two entry by entry and narrows the result.](../../visuals/diagrams/theory/02-architecture/swiglu-two-branches.svg)

Diagram: the classic layer beside SwiGLU, with all widths to scale and D drawn as three cells. The gates (yellow) decide how much of the content gets through: where a gate is dark, the product is dark too. SwiGLU's hidden vectors are narrower so that three matrices hold as many weights as two, as the next table works out. The shades are made up, and real gates can also be negative or larger than 1. Source: [feed_forward_and_activations_diagrams.py](../../visuals/src/theory/02-architecture/feed_forward_and_activations_diagrams.py).

### Keeping the parameter count fair

The gated design has three matrices in place of two. To keep the count unchanged, the hidden size is cut to two thirds:

| Design | Matrices | Hidden size | Parameters |
|---|---|---|---|
| Classic | 2 | $4D$ | $2 \times D \times 4D = 8D^2$ |
| SwiGLU | 3 | $\tfrac{2}{3} \cdot 4D = \tfrac{8}{3}D$ | $3 \times D \times \tfrac{8}{3}D = 8D^2$ |

The paper reports better perplexity for the gated variants at equal parameter count and compute. The [LLaMA paper](https://arxiv.org/pdf/2302.13971) uses SwiGLU with exactly this $\tfrac{2}{3} \cdot 4D$ hidden size.

## Timeline

| Year | Model family | Activation |
|---|---|---|
| 2017 | Original transformer | ReLU |
| 2020 | Shazeer's GLU study | Proposes GEGLU and SwiGLU |
| 2023 | LLaMA | SwiGLU |

## Common confusions

- **"Feed-forward" does not mean "no attention".** It names the per-token MLP that follows attention inside every layer.
- **The hidden size is not the model width.** A model with $D = 4096$ has a much wider vector inside the feed-forward block.
- **Why gating helps is not fully understood.** The source paper offers no explanation and attributes the result, in its own words, to "divine benevolence".

## Related concepts

- [Transformer overview](transformer-overview.md)
- [Normalisation and residuals](normalisation-and-residuals.md)
- [Self-attention](self-attention.md)
- [Superposition and sparse autoencoders](../06-interpretability/superposition-and-sparse-autoencoders.md)

## Sources

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/pdf/1606.08415) (Hendrycks, Gimpel, 2016)
- [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) (Shazeer, 2020)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
- [All the Transformer Math You Need to Know, How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/)
