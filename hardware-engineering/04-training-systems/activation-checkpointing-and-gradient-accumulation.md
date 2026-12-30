# Activation checkpointing and gradient accumulation

## In one sentence

Both techniques make a training step fit in less memory by spending extra time: activation checkpointing throws intermediate results away and recomputes them later, and gradient accumulation processes a large batch as several small ones before updating the weights.

## Why it matters

- Activations are usually the largest and most flexible part of training memory. See [Training memory accounting](training-memory-accounting.md).
- These are the two cheapest fixes for an out-of-memory error. Neither needs more hardware or changes what the model learns.
- They show a pattern that recurs across this corpus: memory and compute can be traded for each other.

## The problem they solve

The backward pass needs the intermediate results (activations) of the forward pass. [Backpropagation](../../theory/03-training/backpropagation.md) explains why. By default every one of them is kept until the backward pass reaches it.

That memory grows in two directions:

- **With depth**: more layers means more activations to hold. Activation checkpointing attacks this.
- **With batch size**: more sequences per step means more activations per layer. Gradient accumulation attacks this.

## Part 1: activation checkpointing

The name is unfortunate. It has nothing to do with saving a training run to disk, which is covered in [Checkpointing and fault tolerance](checkpointing-and-fault-tolerance.md). It is also called gradient checkpointing or activation recomputation.

### The idea

[Chen et al. (2016)](https://arxiv.org/pdf/1604.06174) put it simply: drop some intermediate results during the forward pass, and recover them with an extra forward computation when the backward pass needs them.

### How it works, step by step

1. Split the network's $n$ layers into segments of $k$ layers.
2. **Forward pass.** Run every layer, but keep only the input to each segment. These kept tensors are the checkpoints. Everything else is discarded.
3. **Backward pass**, starting from the last segment:
   - Re-run that segment's forward pass from its checkpoint, this time keeping the activations.
   - Backpropagate through the segment.
   - Free the segment's activations and move to the previous segment.

At any moment, memory holds the checkpoints plus the activations of one segment.

![Animation: tensors held during backpropagation, with and without checkpoints](../../visuals/gifs/hardware-engineering/04-training-systems/activation-checkpointing-sawtooth.gif)

Animation: a 12-layer network trained two ways, with a plot of how many layer inputs are held at each moment. Storing everything peaks at 12. With a checkpoint every fourth layer, only 3 inputs are kept on the way forward. On the way back each segment is rebuilt from its checkpoint, used and freed, so the trace is a sawtooth that peaks at 6: the 3 checkpoints plus 3 rebuilt inputs. The price is 9 extra layer runs. Source: [activation_checkpointing_and_gradient_accumulation.py](../../visuals/src/hardware-engineering/04-training-systems/activation_checkpointing_and_gradient_accumulation.py).

### A runnable check

The sketch below uses a toy 16-layer network. It computes the gradient the ordinary way and with checkpointing, then compares them.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 16                                             # layers
Ws = [rng.normal(size=(8, 8)) / np.sqrt(8) for _ in range(n)]
x0 = rng.normal(size=8)

def layer(W, x):  return np.tanh(W @ x)
def back(W, x, g):                                 # gradient w.r.t. the layer's input
    y = np.tanh(W @ x)
    return W.T @ (g * (1 - y * y))

# A. Ordinary backpropagation: keep every layer's input
xs = [x0]
for W in Ws: xs.append(layer(W, xs[-1]))
g = np.ones(8)
for i in reversed(range(n)): g = back(Ws[i], xs[i], g)
grad_full, stored_full = g, n

# B. Checkpointing: keep only the input of each segment of k layers
k = 4
ckpts, x = {}, x0
for i, W in enumerate(Ws):
    if i % k == 0: ckpts[i] = x                    # save a checkpoint
    x = layer(W, x)                                # everything else is discarded
g, extra_forward = np.ones(8), 0
for start in reversed(range(0, n, k)):
    seg = [ckpts[start]]                           # recompute this segment's activations
    for i in range(start, start + k - 1):
        seg.append(layer(Ws[i], seg[-1])); extra_forward += 1
    for j in reversed(range(k)):
        g = back(Ws[start + j], seg[j], g)
stored_ckpt = len(ckpts) + k - 1                   # checkpoints + one segment being recomputed

print(np.allclose(grad_full, g))                   # True: identical gradient
print(stored_full, stored_ckpt, extra_forward)     # 16 7 12
```

Output:

```
True
16 7 12
```

Walking through it:

1. **Set-up.** `layer` is one forward step. `back` takes a layer's input and the gradient arriving from above, and returns the gradient to pass down. Note that `back` needs the layer's input `x`. That is the activation that must be available.
2. **Block A.** Ordinary backpropagation stores all 16 layer inputs in `xs`.
3. **Block B, forward.** Only every fourth input goes into `ckpts`. The rest are overwritten.
4. **Block B, backward.** For each segment, the inner `for i` loop rebuilds the three missing inputs from the checkpoint. The `for j` loop then backpropagates through the four layers.
5. **Result.** The gradients match exactly. Peak storage falls from 16 tensors to 7 (4 checkpoints plus 3 rebuilt). The price is 12 extra layer evaluations, a little under one extra forward pass.

### How much memory, for how much time

Chen et al. give the general rule. With $n$ layers in $k$ segments, memory is about $k$ checkpoints plus $n/k$ activations for one segment. Choosing $k = \sqrt{n}$ balances the two.

| Scheme | Activation memory | Extra compute | Source |
|---|---|---|---|
| Store everything | $O(n)$ | None | Baseline |
| $\sqrt{n}$ segments | $O(\sqrt{n})$ | One extra forward pass | [Chen et al. (2016)](https://arxiv.org/pdf/1604.06174) |
| Recursive checkpointing | $O(\log n)$ | $O(n \log n)$ forward work | [Chen et al. (2016)](https://arxiv.org/pdf/1604.06174) |
| Reversible layers | $O(1)$ | Roughly 33–50% more | [Gomez et al. (2017)](https://arxiv.org/pdf/1707.04585) |

Measured results:

- Chen et al. cut a 1,000-layer ResNet from 48 GB to 7 GB, for about 30% extra running time.
- An extra forward pass costs less than a doubling because the backward pass is the more expensive half.
- For transformers, [Korthikanti et al. (2022)](https://arxiv.org/pdf/2205.05198) report 30–40% overhead when every layer is recomputed. Memory per layer falls from $34\,sbh + 5\,as^2b$ bytes to $2\,sbh$.

### Selective recomputation

Korthikanti et al. observed that not all activations are equal. Some are large but cheap to recompute.

In a transformer layer these are the attention internals: the query-key product, the softmax, its dropout, and the weighted sum over values. They account for the $5\,as^2b$ term, and they involve no large weight matrices.

Recomputing only those parts:

- Saves 70% of activation memory for a GPT-3-sized model.
- Costs 2.7% extra compute, against 30–40% for full recomputation.
- On a 530-billion-parameter model across 2,240 GPUs, ran 29% faster than full recomputation.

![Diagram: Three schemes compared, with the activations stored for one layer on the left and the extra compute on the right. Keeping everything stores 100% and adds none. Selective recomputation drops the attention internals, stores 30% and adds 2.7%. Full recomputation stores only the layer's input, 2%, and adds 30 to 40%](../../visuals/diagrams/hardware-engineering/04-training-systems/selective-recomputation.svg)

Diagram: the attention internals (yellow) are most of what a layer stores, yet recomputing them is a small part of its work. The shares on the left are my arithmetic, from the formula above and the paper's GPT-3 sizes: 96 heads, 2,048 tokens and hidden size 12,288. The percentages on the right are the paper's, and the paler end of the last bar is its range. Source: [activation_checkpointing_and_gradient_accumulation_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/activation_checkpointing_and_gradient_accumulation_diagrams.py).

### Reversible layers: recomputing backwards

[Gomez et al. (2017)](https://arxiv.org/pdf/1707.04585) designed layers whose inputs can be worked out exactly from their outputs. Split the input into halves $x_1, x_2$ and compute:

$$y_1 = x_1 + F(x_2), \qquad y_2 = x_2 + G(y_1)$$

Running it backwards recovers the inputs: $x_2 = y_2 - G(y_1)$, then $x_1 = y_1 - F(x_2)$.

So no activations need storing at all, however deep the network. This requires changing the architecture, which is why checkpointing is far more common for LLMs.

### In PyTorch

[`torch.utils.checkpoint`](https://docs.pytorch.org/docs/2.16/checkpoint.html) wraps a function so that its internal tensors are not kept. Points from the documentation:

- The function's inputs are kept. Its internals are recomputed during the backward pass.
- Pass `use_reentrant=False`, the recommended variant.
- Random-number state is saved and restored by default, so that dropout produces the same mask on the second run.
- `checkpoint_sequential` splits a sequential model into a chosen number of segments.
- If the function behaves differently on the second run (for example, it reads a global variable that changed), gradients can be silently wrong.

### Is it always needed?

No. [Meta's Llama 3 paper](https://arxiv.org/pdf/2407.21783) reports pretraining on 8,000-token sequences without activation checkpointing, after other memory optimisations such as freeing tensors as soon as they are no longer needed. Recomputation is a cost to avoid when the memory can be found elsewhere.

## Part 2: gradient accumulation

### The idea

Suppose the recipe calls for a batch of 64 sequences but only 8 fit in memory.

Process 8 sequences at a time, eight times, adding up the gradients. Update the weights once at the end. The update is the same as if all 64 had been processed together.

This works because the loss is an average over examples, so the gradient of a big batch is the average of the gradients of its pieces.

### How it works, step by step

1. Split the intended batch into $N$ micro-batches.
2. For each micro-batch: run forward, divide the loss by $N$, run backward. Do not zero the gradients, so each backward pass adds to the running total.
3. After the $N$th micro-batch: take the optimiser step, then zero the gradients.

![Diagram: A timeline of four micro-batches, each a forward and a backward pass, and then one optimiser step. Activation memory rises and falls once per micro-batch and peaks at a quarter of what the whole batch would need. Below it the gradient total fills up a quarter at a time, and goes back to zero after the optimiser step](../../visuals/diagrams/hardware-engineering/04-training-systems/accumulation-timeline.svg)

Diagram: four micro-batches and one update. Activation memory starts again from zero each time, so its peak is that of one micro-batch. The gradient total (yellow) is carried from one to the next. Its memory does not grow: each box is the same size, and the filled part shows how many micro-batches it includes. The lengths of the passes are made up. Source: [activation_checkpointing_and_gradient_accumulation_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/activation_checkpointing_and_gradient_accumulation_diagrams.py).

### A runnable check

```python
import numpy as np

rng = np.random.default_rng(0)
X, y = rng.normal(size=(8, 3)), rng.normal(size=8)
w = rng.normal(size=3)

def grad(Xb, yb):                        # gradient of the mean squared error on a batch
    return 2 * Xb.T @ (Xb @ w - yb) / len(yb)

big = grad(X, y)                         # one batch of 8

acc, steps = np.zeros(3), 4              # four micro-batches of 2
for i in range(steps):
    Xb, yb = X[2*i:2*i+2], y[2*i:2*i+2]
    acc += grad(Xb, yb) / steps          # divide each loss by the number of micro-batches

print(np.allclose(big, acc))             # True
```

Walking through it:

1. **`grad`** returns the gradient of an average loss over whatever batch it is given.
2. **`big`** is the gradient for all 8 examples at once.
3. **The loop** computes four gradients on 2 examples each. Dividing by `steps` turns their sum into an average.
4. **Result.** The two gradients are equal. Peak memory was that of 2 examples, not 8.

### In PyTorch

The [AMP examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html) show the standard loop:

- `loss = loss / iters_to_accumulate` on every iteration.
- Call the optimiser step only when `(i + 1) % iters_to_accumulate == 0`, then zero the gradients.
- The effective batch size is the per-iteration batch times `iters_to_accumulate`, times the number of processes if training is distributed.
- With [mixed precision](mixed-precision-training.md), keep the loss-scale factor fixed within one effective batch and update the scaler only after a real step.

In distributed training there is an extra saving. [Li et al. (2020)](https://arxiv.org/pdf/2006.15704) describe a `no_sync` mode that skips the gradient exchange between GPUs on accumulating iterations, so communication happens once per real step. See [Data parallelism and FSDP](data-parallelism-and-fsdp.md).

### What it does not do

- It does not make training faster. Total compute is the same, in smaller pieces.
- It does not shrink model states (weights, gradients, optimiser statistics). Only activations fall.
- It is not identical for layers that compute statistics across the batch, such as batch normalisation. Transformers use layer normalisation, which works per token, so this rarely matters for LLMs.

## Trade-offs

| Technique | Memory saved | Cost |
|---|---|---|
| Full activation recomputation | Activations fall to one stored tensor per layer | 30–40% more time on transformers |
| Selective recomputation | About 70% of activations | About 3% more compute |
| Reversible layers | Nearly all activations | Different architecture, 33–50% more compute |
| Gradient accumulation | Activations in proportion to micro-batch size | More, smaller forward and backward passes per update |

The two combine freely, and both combine with every other technique in this folder.

## Common confusions

- **"Activation checkpointing saves the model to disk."** It does not. It is about which tensors stay in GPU memory within one training step.
- **"Recomputation changes the gradients."** The result is mathematically identical, as the check above shows. Only the time taken changes.
- **"Gradient accumulation is a bigger batch for free."** Memory is saved, but each update takes $N$ times as long as one micro-batch.
- **"Forgetting to divide the loss is harmless."** Without the division the gradient is $N$ times too large, which acts like multiplying the learning rate by $N$ for a plain gradient step.
- **"Checkpointing halves memory."** The saving depends on the segment size, and model states are untouched.

## Related concepts

- [Training memory accounting](training-memory-accounting.md): where activations sit in the overall budget.
- [Backpropagation](../../theory/03-training/backpropagation.md): why activations are needed.
- [Mixed precision training](mixed-precision-training.md): halving the size of each stored activation.
- [FlashAttention](../02-inference-optimisation/flash-attention.md): another way to avoid storing the attention matrices.
- [Checkpointing and fault tolerance](checkpointing-and-fault-tolerance.md): the other meaning of "checkpoint".
- [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md): micro-batches used for a different purpose.

## Sources

- Chen et al. (2016), [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/pdf/1604.06174)
- Korthikanti et al. (2022), [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/pdf/2205.05198)
- Gomez et al. (2017), [The Reversible Residual Network: Backpropagation Without Storing Activations](https://arxiv.org/pdf/1707.04585)
- PyTorch documentation, [torch.utils.checkpoint](https://docs.pytorch.org/docs/2.16/checkpoint.html)
- PyTorch documentation, [Automatic Mixed Precision examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html)
- Li et al. (2020), [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/pdf/2006.15704)
- Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783)
