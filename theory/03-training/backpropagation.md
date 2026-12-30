# Backpropagation through a transformer

## In one sentence

Backpropagation works out, for every weight in the model, how much the loss would change if that weight were nudged, by running the calculation backwards from the loss and reusing intermediate results at each step.

## Why it matters

- It is the only reason training billions of weights is affordable. One backward pass gives the full set of sensitivities at a cost of a few forward passes.
- It explains why training needs far more memory than inference.
- It explains design choices elsewhere in the model: residual connections, normalisation and careful initialisation all exist to keep the backward signal healthy.

## The problem it solves

Training needs the **gradient**: one number per weight, saying which way and how strongly that weight affects the loss.

The naive way is to nudge one weight, rerun the model and see how the loss changed. For a model with a billion weights that is a billion forward passes for a single training step.

Backpropagation gets all the numbers in one sweep.

## The chain rule on a graph

Any calculation can be drawn as a graph of small operations. [CS231n](https://cs231n.github.io/optimization-2/) describes backpropagation as recursive use of the chain rule on that graph.

Take $f = (x + y) \cdot z$, with $x = -2$, $y = 5$, $z = -4$.

**Forward pass** (compute values):

1. $q = x + y = 3$
2. $f = q \cdot z = -12$

**Backward pass** (compute sensitivities, starting from the end):

1. $\partial f / \partial f = 1$
2. Multiply gate: $\partial f/\partial q = z = -4$ and $\partial f/\partial z = q = 3$
3. Add gate: passes the incoming value on unchanged, so $\partial f/\partial x = -4$ and $\partial f/\partial y = -4$

Each operation only needs to know its own **local** rule. It multiplies the signal arriving from above by its local gradient and passes the result down.

![Animation: values flow forwards through an add gate and a multiply gate, then gradients flow backwards along the same wires](../../visuals/gifs/theory/03-training/backprop-chain-rule-graph.gif)

Animation: the example above. Values move forwards along the wires in blue: $-2$ and $5$ give $q = 3$, then $3$ and $-4$ give $f = -12$. Gradients move backwards in yellow, starting from 1 at the output. The multiply gate sends each input the signal times the other input's value: $-4$ to $q$ and $3$ to $z$. The add gate copies $-4$ unchanged to $x$ and $y$. Source: [backpropagation.py](../../visuals/src/theory/03-training/backpropagation.py).

### Local rules worth remembering

These come from [CS231n](https://cs231n.github.io/optimization-2/):

| Operation | What it does to the backward signal |
|---|---|
| Add | Copies it unchanged to both inputs |
| Multiply | Sends each input the signal times the other input's value |
| Max (and ReLU) | Routes it to the larger input; the other gets zero |
| A value used in several places | The signals arriving from each use are added together |

The first and last rows explain residual connections. A residual connection is an add, so the gradient flows straight through it. The value is also used twice (once by the sublayer, once by the skip path), so the two gradients add. See [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md).

## Forward mode against reverse mode

Backpropagation is a special case of **reverse-mode automatic differentiation** ([Baydin et al. (2015)](https://arxiv.org/pdf/1502.05767)).

| | Forward mode | Reverse mode (backpropagation) |
|---|---|---|
| One pass gives | The effect of one input on all outputs | The effect of all inputs on one output |
| Passes needed for a model | One per weight | One in total |
| Memory | Small | Must store intermediate values from the forward pass |

A neural network has millions of inputs (the weights) and one output (the loss), so reverse mode is the right fit. The same survey notes that the cost of the backward pass is a small constant multiple of the forward pass, typically two to three times.

![Diagram: the same graph twice, with eight weights joined step by step into one loss. On the left, arrows run from a single weight to the loss. On the right, arrows run from the loss back to all eight weights.](../../visuals/diagrams/theory/03-training/forward-and-reverse-mode.svg)

Diagram: the same made-up graph in both modes, with the weights that one sweep covers (yellow). Going forwards, a sweep starts from one weight and follows that weight's effect, so eight weights take eight sweeps. Going backwards, one sweep branches out to all of them. The reverse sweep also needs an ordinary forward pass first, which is not drawn. Source: [backpropagation_diagrams.py](../../visuals/src/theory/03-training/backpropagation_diagrams.py).

The price is memory: storage grows with the number of operations, because the forward-pass values are needed on the way back.

## How frameworks do it

You never write the backward pass by hand. The [PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) describes what happens instead:

1. During the forward pass, the framework records every operation in a graph. The inputs are the leaves; the loss is the root.
2. Calling `.backward()` on the loss walks the graph from root to leaves, applying the chain rule.
3. Each weight's gradient is collected in its `.grad` field.
4. The graph is rebuilt from scratch on the next forward pass.

Weights marked as not requiring gradients are skipped. These are called **frozen** parameters, which is the basis of [parameter-efficient fine-tuning](fine-tuning-and-peft.md).

## The last layer, by hand

The final step of an LLM turns a hidden vector $x$ into scores (logits) with a weight matrix $W$, then into probabilities with softmax, then into a loss (see [The language modelling objective](../01-foundations/language-modelling-objective.md)).

The gradient of this step has a neat form:

- Gradient of the loss with respect to the logits = **predicted probabilities minus the one-hot target**.
- In words: push down every token's score in proportion to the probability it was given, and push up the correct token's score.

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def loss_fn(W, x, target):
    return -np.log(softmax(W @ x)[target])     # forward pass: logits -> probabilities -> loss

rng = np.random.default_rng(0)
W, x, target = rng.normal(size=(5, 3)), rng.normal(size=3), 2

# Backward pass by hand, one local step at a time
p = softmax(W @ x)
dlogits = p.copy(); dlogits[target] -= 1      # d loss / d logits = probabilities - one-hot target
dW = np.outer(dlogits, x)                     # logits = W @ x, so d loss / d W = dlogits (outer) x

# Check one entry against a finite difference
eps = 1e-6
W2 = W.copy(); W2[1, 0] += eps
numeric = (loss_fn(W2, x, target) - loss_fn(W, x, target)) / eps
print(np.isclose(dW[1, 0], numeric, atol=1e-4))   # True
```

Walking through it:

1. `loss_fn` is the forward pass for one position.
2. `dlogits` applies the "probabilities minus one-hot" rule.
3. `dW` applies the multiply rule: the gradient for a weight is the incoming signal times the input that weight was multiplied by.
4. The last block nudges one weight by a tiny amount and checks the loss moves as predicted. This "gradient check" is the standard way to test a hand-written backward pass.

## Through a whole transformer

The backward signal retraces the forward path in reverse:

1. Loss → logits (the rule above).
2. Logits → final normalisation → last block's output.
3. Through each block from last to first. At every residual add, the signal splits: one copy goes straight down the skip path, the other goes through the attention or feed-forward sublayer.
4. Inside attention, it flows back through the softmax into the queries, keys and values, and so into their weight matrices.
5. Finally into the embedding table, where only the rows for tokens that appeared in the batch receive a gradient.

Because every position's loss is computed in one pass, a weight's gradient is the sum of its effect on every prediction in the batch.

## Why training needs so much memory

To run backwards, the forward-pass values must still be available. [CS231n](https://cs231n.github.io/optimization-2/) calls this caching. These stored values are called **activations**.

[Korthikanti et al. (2022)](https://arxiv.org/pdf/2205.05198) count them for one transformer layer:

$$\text{activation memory per layer} = 34\,sbh + 5\,as^2b \ \text{bytes}$$

where $s$ is sequence length, $b$ batch size, $h$ hidden size and $a$ the number of attention heads.

| Part of the layer | Bytes |
|---|---|
| Attention | $11\,sbh + 5\,as^2b$ |
| Feed-forward network | $19\,sbh$ |
| Two layer norms | $4\,sbh$ |

The $s^2$ term is the attention pattern: one number for every pair of positions, per head.

**Worked estimate** (my arithmetic using the formula): with $s = 2{,}048$, $h = 4{,}096$, $a = 32$, $b = 1$:

- One layer: about 0.96 GB.
- 32 layers: about 31 GB, for a single sequence.

![Diagram: one bar for a single layer's 0.96 GB, split into attention pattern 0.67 GB, other attention values 0.09 GB, feed-forward 0.16 GB and layer norms 0.03 GB. Below it, 32 small copies of the same bar make 31 GB.](../../visuals/diagrams/theory/03-training/activation-memory.svg)

Diagram: the estimate above, split between the parts of the layer. The attention pattern (yellow) takes about 70% of the memory. The lower bar is drawn on a scale about 32 times smaller, so the whole upper bar is one of its slices. The split is my arithmetic from the formula, and the rounded parts add up to 0.95 rather than 0.96. Source: [backpropagation_diagrams.py](../../visuals/src/theory/03-training/backpropagation_diagrams.py).

Inference needs none of this, because nothing has to be kept for a backward pass.

### Trading compute for memory

| Technique | Idea | Effect |
|---|---|---|
| Full activation recomputation (gradient checkpointing) | Store only each layer's input; redo the layer's forward pass during the backward pass | Memory falls to about $2\,sbh$ per layer, at the cost of an extra forward pass |
| Selective recomputation | Recompute only the cheap-but-bulky attention parts | Saves 70% of activation memory for a GPT-3-sized model, for 2.7% extra compute |

Both figures are from [Korthikanti et al. (2022)](https://arxiv.org/pdf/2205.05198).

## Vanishing and exploding gradients

The backward signal is multiplied by a local factor at every layer. Over many layers:

- Factors mostly below 1: the signal shrinks towards zero and early layers stop learning (vanishing).
- Factors mostly above 1: the signal blows up and training diverges (exploding).

Transformers manage this with residual connections, normalisation, [careful initialisation](initialisation-and-stability.md) and [gradient clipping](optimisers-and-schedules.md).

An animation of a signal fading, exploding or holding steady across 50 layers is under [Seeing it happen](initialisation-and-stability.md#seeing-it-happen). It shows the forward signal; the gradient going backwards behaves the same way.

## Common confusions

- **Backpropagation does not update weights.** It only computes gradients. The [optimiser](optimisers-and-schedules.md) decides what to do with them.
- **It is exact, not an approximation.** The gradient is exact for the batch it was computed on. The noise in training comes from using a small batch rather than the whole dataset.
- **It is not a separate learning algorithm for transformers.** The same procedure works for any calculation built from differentiable steps.
- **The backward pass is not "the model running in reverse".** It does not regenerate inputs from outputs; it passes sensitivities backwards.

## Related concepts

- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Optimisers and schedules](optimisers-and-schedules.md)
- [Initialisation and training stability](initialisation-and-stability.md)
- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md)
- [Self-attention](../02-architecture/self-attention.md)

## Sources

- [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/) (Stanford)
- [A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) (PyTorch tutorials)
- [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/pdf/1502.05767) (Baydin et al., 2015)
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/pdf/2205.05198) (Korthikanti et al., 2022)
