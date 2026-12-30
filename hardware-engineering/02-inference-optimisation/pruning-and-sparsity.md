# Pruning and sparsity

## In one sentence

Pruning removes the parts of a trained model that contribute least, individual weights or whole neurons, heads and layers, and it only saves time or memory when the zeros it leaves are arranged in a way the hardware can skip.

## Why it matters

- Large models are over-provisioned. A large share of weights can be removed with little measured loss.
- It is the oldest compression idea in neural networks, and the one whose practical payoff is most often misjudged.
- For LLMs it competes with quantisation, and usually loses. Knowing why saves effort.
- Removing whole layers is simple, works on any hardware, and reveals how models use their depth.

## The words

| Term | Meaning |
|---|---|
| Pruning | Setting weights to zero, or removing structures, after or during training |
| Sparsity | The fraction of weights that are zero. 60% sparse means 40% remain |
| Mask | The pattern of which weights are kept |
| Dense | Not sparse: every weight stored and used |

## What can be removed

| Kind | What goes | Resulting shape | Speed-up on ordinary hardware |
|---|---|---|---|
| Unstructured | Individual weights anywhere | Same-size matrices with scattered zeros | None without special support |
| Semi-structured (N:M) | A fixed number in every small group, such as 2 of every 4 | Same size, regular zeros | With hardware support |
| Structured | Whole neurons, attention heads or channels | Smaller dense matrices | Yes, directly |
| Layer removal | Whole transformer blocks | A shallower model | Yes, directly |

The pattern is the heart of the subject. The more freedom in choosing what to remove, the less accuracy is lost and the harder the result is to exploit.

## Choosing what to remove

### Magnitude

Remove the weights with the smallest absolute value. The reasoning is that a small weight has a small effect.

This was the method of [Han et al. (2015)](https://arxiv.org/abs/1506.02626): train, prune the small weights, then retrain the rest. They cut two image models' parameters by 9 and 13 times with no loss of accuracy.

### Weight times activation (Wanda)

A small weight matters if its input is always large. [Sun et al. (2023)](https://arxiv.org/abs/2306.11695) score each weight by its magnitude multiplied by the typical size of the input it meets, measured on a small sample of text, and compare weights within each output row.

- No retraining and no adjustment of the surviving weights.
- Far better than plain magnitude pruning on LLMs, and competitive with the heavier method below.

### Reconstruction (SparseGPT)

[Frantar and Alistarh (2023)](https://arxiv.org/abs/2301.00774) go a step further: after removing weights from a layer, adjust the survivors so that the layer's output on sample data changes as little as possible.

- One pass, no retraining.
- 50 to 60% unstructured sparsity on models of up to 176 billion parameters with a negligible rise in perplexity.
- The authors report it is compatible with weight quantisation, so the two can be combined. See [quantisation](quantisation.md).

### Gradient-based structured pruning

To remove whole structures, score them by how much the loss would change. [LLM-Pruner](https://arxiv.org/abs/2305.11627) (Ma et al., 2023) removes groups of connected weights this way and then recovers quality with a few hours of LoRA fine-tuning.

## The lottery ticket idea

Why can so much be removed? One influential answer is the **lottery ticket hypothesis** ([Frankle and Carbin, 2019](https://arxiv.org/abs/1803.03635)).

- A large randomly initialised network contains small sub-networks that, trained alone from the same starting values, reach the accuracy of the whole.
- They found such sub-networks at 10 to 20% of the original size or less, on small image tasks.

The suggestion is that size helps training find a good sub-network, and is not all needed afterwards. The experiments were on small networks, and it is a hypothesis about training, not a recipe for compressing LLMs.

## Removing layers

Transformer blocks each add an update to a shared stream, so removing one leaves a model that still runs. See [the residual stream](../../theory/06-interpretability/residual-stream-and-circuits.md).

- [Men et al. (2024)](https://arxiv.org/abs/2403.03853) score each layer by how much it changes its input, and delete the layers that change it least.
- [Gromov et al. (2024)](https://arxiv.org/abs/2403.17887) remove a block of consecutive layers chosen by similarity, then repair with a small amount of fine-tuning. On question-answering benchmarks they report little loss until up to half the layers are gone, for some open models.

Two cautions:

- "Little loss" is on the benchmarks tested. The authors themselves read the result as possibly showing that those tasks do not use the deeper layers.
- Removing half the layers halves the weights. A 4-bit quantised model is a quarter of the size with less damage.

## When sparsity pays off

This is where expectations most often go wrong.

### Zeros are not free

A matrix that is half zeros, stored and multiplied the ordinary way, takes exactly as much memory and time as before. The hardware multiplies by zero as readily as by anything else.

To benefit, something must change.

| What must change | Requirement |
|---|---|
| Storage | A format that omits zeros and records where the survivors are |
| Arithmetic | A kernel that skips zeros |
| Hardware | Units that can do so without losing their regular, parallel rhythm |

### The cost of recording positions

Omitting zeros means storing each surviving weight's position. For small weights the positions cost as much as the values.

The code below works through it. At 50% sparsity with 16-bit weights:

- A list of values and positions is no smaller than the dense matrix.
- A bitmap, one bit per original weight, brings it to 1.125 bytes per weight.
- Dense 4-bit quantisation is 0.5 bytes per weight.

![Diagram: Bars of bytes per original weight at 50, 75 and 90% zeros, each split into values and positions. With a position list the totals are 2.000, 1.000 and 0.400, and half of each is positions. With a bitmap they are 1.125, 0.625 and 0.325. Lines mark a dense 16-bit matrix at 2.0 and a dense 4-bit one at 0.5.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/bytes-per-weight.svg)

Diagram: the figures printed by the code below, drawn to scale. In a list, each kept value brings a position (yellow) of the same size, so half of the bar is bookkeeping. In a bitmap the positions always cost 0.125 bytes, one bit for every original weight, kept or not. Both formats drop below the dense 4-bit line only at 90% zeros, out of the three levels shown. Source: [pruning_and_sparsity_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/pruning_and_sparsity_diagrams.py).

Since generation is limited by bytes read, quantisation wins this comparison easily. Sparsity must reach about 90% before it competes (my arithmetic), and the evidence below is that LLMs degrade long before that.

### The cost of irregularity

GPUs are fast because they do the same thing to long regular runs of numbers. Scattered zeros break the regularity: the kernel must look up positions, and memory access becomes irregular. See [matrix multiplication on accelerators](../01-compute-fundamentals/matrix-multiplication-on-accelerators.md).

### The compromise: 2 of 4

NVIDIA's answer is a pattern regular enough for hardware: in every group of four consecutive weights, two are zero.

- Tensor cores from the Ampere generation on can exploit it, with twice the arithmetic throughput of dense units ([Mishra et al., 2021](https://arxiv.org/abs/2104.08378)).
- The paper's workflow is train, prune to the pattern, retrain.
- Its authors note the difficulty of keeping accuracy universally and of achieving large real speed-ups.

For LLMs the gain is limited for a further reason: the doubling is in arithmetic, and decode is limited by memory.

![Animation: three ways to zero half of a weight matrix, and what is left when the survivors are packed together](../../visuals/gifs/hardware-engineering/02-inference-optimisation/sparsity-patterns.gif)

Animation: three 8 by 8 weight matrices, each with 32 of its 64 weights set to zero. Then the surviving weights are packed to the left. Scattered zeros leave rows of different lengths, so the position of every survivor has to be stored and a GPU gains nothing. Two zeros in every group of four leave every row exactly half as long, the regular pattern that tensor cores can exploit. Removing whole columns leaves a smaller dense matrix, which is faster on any chip. The number of zeros is the same in all three, and only the arrangement differs. Source: [pruning_and_sparsity.py](../../visuals/src/hardware-engineering/02-inference-optimisation/pruning_and_sparsity.py).

### Where it does pay

- **Structured pruning and layer removal.** The result is a smaller dense model. Every kernel and every chip benefits.
- **Very high sparsity** in models that tolerate it, mostly outside LLMs.
- **Storage and download size**, where a compressed file helps regardless of how it runs.

## How well it works on LLMs

Perplexity can hide damage. [Jaiswal et al. (2023)](https://arxiv.org/abs/2310.01382) tested compressed models on knowledge-heavy tasks instead:

- All pruning methods lost significant performance, sometimes at only 25 to 30% sparsity.
- N:M patterns failed on knowledge-intensive tasks.
- Quantisation methods held up better than pruning.
- Pruned models stayed robust when the answer was supplied in the context, as in retrieval and summarisation, even at 50% sparsity or more.

The practical order of preference for LLMs is therefore: quantise first, choose a smaller model second, prune third.

## Pruning one layer in code

```python
import numpy as np

rng = np.random.default_rng(0)
d_in, d_out, n = 64, 32, 2000
scale = np.exp(rng.normal(0, 1.2, d_in))         # some input features are much larger than others
X = rng.normal(size=(n, d_in)) * scale           # calibration inputs to the layer
W = rng.normal(size=(d_out, d_in)) / np.sqrt(d_in)
Y = X @ W.T                                      # the layer's original outputs

def error(W_pruned):
    """Relative change in the layer's output after pruning."""
    return np.linalg.norm(X @ W_pruned.T - Y) / np.linalg.norm(Y)

def prune_rows(score, sparsity):
    """Unstructured: in every output row, zero the lowest-scoring weights."""
    k = int(d_in * sparsity)
    drop = np.argsort(score, axis=1)[:, :k]
    mask = np.ones_like(W, dtype=bool)
    np.put_along_axis(mask, drop, False, axis=1)
    return W * mask

def prune_columns(score, sparsity):
    """Structured: remove whole input columns, so the matrix really gets narrower."""
    k = int(d_in * sparsity)
    drop = np.argsort(score)[:k]
    W_pruned = W.copy()
    W_pruned[:, drop] = 0
    return W_pruned

def prune_2_of_4(score):
    """Semi-structured: in every group of four consecutive weights keep the best two."""
    groups = score.reshape(d_out, d_in // 4, 4)
    drop = np.argsort(groups, axis=2)[:, :, :2]
    mask = np.ones_like(groups, dtype=bool)
    np.put_along_axis(mask, drop, False, axis=2)
    return W * mask.reshape(W.shape)

input_norm = np.linalg.norm(X, axis=0)           # typical size of each input feature
magnitude = np.abs(W)
wanda = np.abs(W) * input_norm                   # weight size times input size

print("Output error after pruning")
print(f"{'sparsity':>9} {'magnitude':>10} {'wanda':>8} {'whole columns':>14}")
for s in (0.25, 0.5, 0.75):
    cols = prune_columns((np.abs(W) * input_norm).sum(axis=0), s)
    print(f"{s:>9.0%} {error(prune_rows(magnitude, s)):>10.3f} {error(prune_rows(wanda, s)):>8.3f} {error(cols):>14.3f}")
print(f"{'2 of 4':>9} {error(prune_2_of_4(magnitude)):>10.3f} {error(prune_2_of_4(wanda)):>8.3f}")

print("\nBytes per original weight")
dense16, dense4 = 2.0, 0.5
for s in (0.5, 0.75, 0.9):
    kept = 1 - s
    index_list = kept * (2 + 2)                  # each kept 16-bit value plus a 16-bit position
    bitmap = kept * 2 + 1 / 8                    # kept values plus one bit per original weight
    print(f"  {s:.0%} sparse, 16-bit: index list {index_list:.3f}, bitmap {bitmap:.3f}   (dense 16-bit {dense16}, dense 4-bit {dense4})")
print(f"  2 of 4, 16-bit: {(2 * 2 + 4 / 8) / 4:.3f}                   (two values and four index bits per group of four)")
```

Output:

```text
Output error after pruning
 sparsity  magnitude    wanda  whole columns
      25%      0.122    0.023          0.056
      50%      0.260    0.078          0.138
      75%      0.513    0.211          0.300
   2 of 4      0.379    0.156

Bytes per original weight
  50% sparse, 16-bit: index list 2.000, bitmap 1.125   (dense 16-bit 2.0, dense 4-bit 0.5)
  75% sparse, 16-bit: index list 1.000, bitmap 0.625   (dense 16-bit 2.0, dense 4-bit 0.5)
  90% sparse, 16-bit: index list 0.400, bitmap 0.325   (dense 16-bit 2.0, dense 4-bit 0.5)
  2 of 4, 16-bit: 1.125                   (two values and four index bits per group of four)
```

Walking through it:

1. `X` is a batch of inputs to one linear layer. Its features have very different sizes, as real activations do. `W` is the layer and `Y` its original output.
2. `error` measures how much the output changes after pruning, relative to its size.
3. `prune_rows` zeroes the lowest-scoring weights in each output row. This is unstructured pruning.
4. `prune_columns` zeroes whole input columns. This is structured: those columns could be deleted and the matrix made narrower.
5. `prune_2_of_4` keeps the best two of every four consecutive weights.
6. Two scores are compared: `magnitude` is the weight's size, and `wanda` multiplies it by the size of the input feature it meets.
7. At 50% sparsity, magnitude pruning changes the output by 26%, and the activation-aware score by 8%. Knowing which inputs are large makes the choice much better.
8. Removing whole columns does worse than the activation-aware score at every level, because it has less freedom. The 2-of-4 pattern costs about twice the error of free choice at the same 50%.
9. The last block counts bytes. A position list at 50% saves nothing. A bitmap or the 2-of-4 format gets to 1.125 bytes per weight. Dense 4-bit storage is 0.5.

This is one random layer with synthetic inputs. It shows the direction of the effects, not their size in a real model.

## Trade-offs

| Approach | Strength | Weakness |
|---|---|---|
| Unstructured | Least accuracy loss per weight removed | No speed-up on GPUs; position overhead |
| 2 of 4 | Hardware support; regular | Fixed at 50%; arithmetic gain only; accuracy loss on knowledge tasks |
| Structured | Real speed-up everywhere | More accuracy loss; usually needs fine-tuning |
| Layer removal | Simplest; real speed-up | Coarse; depends on the task |
| Quantisation instead | Larger memory saving at less loss; runs on dense kernels | Needs low-bit kernel support |
| Smaller model instead | Trained for its size | Needs to exist |

## Common confusions

- **"A 50% sparse model is twice as fast."** Not on ordinary kernels, which multiply by the zeros.
- **"A 50% sparse model is half the size."** Positions must be stored. It is somewhat over half.
- **"Pruning and quantisation are interchangeable."** Quantisation shrinks every weight and keeps the matrix regular. Pruning leaves holes.
- **"Low perplexity after pruning means the model is intact."** Knowledge-heavy tasks degrade earlier.
- **"The lottery ticket hypothesis says LLMs can be pruned by 90%."** It is a claim about training small networks.
- **"Sparse attention and sparse weights are the same thing."** Sparse attention limits which tokens attend to which. See [long-context attention variants](../../theory/02-architecture/long-context-attention-variants.md).
- **"Mixture-of-experts is pruning."** It skips parts of the model per token by design, with all weights kept. See [mixture of experts](../../theory/02-architecture/mixture-of-experts.md).

## Related concepts

- [Quantisation](quantisation.md): the compression method that usually wins.
- [Inference arithmetic](inference-arithmetic.md): why bytes matter more than operations in decode.
- [Model routing and cascades](model-routing-and-cascades.md): skipping layers per input instead of permanently.
- [Matrix multiplication on accelerators](../01-compute-fundamentals/matrix-multiplication-on-accelerators.md): why regularity matters.
- [Fine-tuning and PEFT](../../theory/03-training/fine-tuning-and-peft.md): how pruned models are repaired.
- [Distillation and synthetic data](../../theory/03-training/distillation-and-synthetic-data.md): training a small model instead.
- [Residual stream and circuits](../../theory/06-interpretability/residual-stream-and-circuits.md): why layers can be removed.

## Sources

- Han et al. (2015), [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626)
- Frankle and Carbin (2019), [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](https://arxiv.org/abs/1803.03635)
- Mishra et al. (2021), [Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378)
- Frantar and Alistarh (2023), [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774)
- Sun et al. (2023), [A Simple and Effective Pruning Approach for Large Language Models](https://arxiv.org/abs/2306.11695)
- Ma et al. (2023), [LLM-Pruner: On the Structural Pruning of Large Language Models](https://arxiv.org/abs/2305.11627)
- Jaiswal et al. (2023), [Compressing LLMs: The Truth is Rarely Pure and Never Simple](https://arxiv.org/abs/2310.01382)
- Men et al. (2024), [ShortGPT: Layers in Large Language Models are More Redundant Than You Expect](https://arxiv.org/abs/2403.03853)
- Gromov et al. (2024), [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887)
