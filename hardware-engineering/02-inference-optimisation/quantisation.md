# Quantisation

## In one sentence

Quantisation stores a model's numbers with fewer bits each (for example 4 or 8 instead of 16), making the model smaller and faster at the price of small rounding errors.

## Why it matters

- **It decides what fits.** A model at 4 bits per weight needs about a quarter of the memory it needs at 16 bits.
- **It makes generation faster.** Decoding is limited by how many bytes must be read per step (see [the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)). Fewer bytes per weight means less to read.
- **It is how large models run on laptops and phones.**

## The basic idea

A weight is normally a 16-bit or 32-bit floating-point number. Quantisation replaces it with a small integer plus a shared conversion rule.

The standard rule, from [Jacob et al. (2017)](https://arxiv.org/pdf/1712.05877):

$$r = S\,(q - Z)$$

| Symbol | Meaning |
|---|---|
| $r$ | The real value being represented |
| $q$ | The stored integer |
| $S$ | The scale: the size of one step |
| $Z$ | The zero-point: the integer that stands for exactly 0 |

One $S$ and $Z$ are shared by a whole group of weights, so the storage cost is almost entirely the small integers.

## Worked example

Simplest case: 8-bit, symmetric ($Z = 0$), scale set by the largest weight.

```python
import numpy as np

w = np.array([0.42, -1.27, 0.03, 0.88, -0.51])    # five weights
scale = np.abs(w).max() / 127                     # 1. one step = largest weight / 127
q = np.round(w / scale).astype(np.int8)           # 2. store whole numbers of steps
w_hat = q * scale                                 # 3. multiply back when needed

print(scale.round(4))            # 0.01
print(q)                         # [  42 -127    3   88  -51]
print(np.abs(w - w_hat).max() <= scale / 2)       # True: error is at most half a step
```

Step by step:

1. The largest magnitude is 1.27. Dividing by 127 gives a step of 0.01.
2. Each weight becomes a whole number of steps, stored in one byte.
3. Multiplying back recovers each weight to within half a step.

This simplest method is called **round-to-nearest** (RTN).

## The outlier problem

Add one unusually large value and rerun:

```python
w_out = np.append(w, 20.0)                        # add one outlier
scale_out = np.abs(w_out).max() / 127
print(np.round(w_out / scale_out).astype(np.int8))  # [  3  -8   0   6  -3 127]
```

- The step is now about 0.157, so the original five weights are squeezed into a handful of levels.
- The weight 0.03 has become 0. Its information is gone.

Most of the cleverness in LLM quantisation is about handling outliers and about spending precision where it matters.

![Animation: five weights snapping to a grid of levels, and one outlier stretching that grid](../../visuals/gifs/hardware-engineering/02-inference-optimisation/quantisation-grid-and-outlier.gif)

Animation: the five weights from the worked example snap to a grid of evenly spaced levels. Then the outlier 20.0 arrives and stretches the grid until all five round to 0. The animation uses 4 bits (15 levels, from $-7$ to $7$) instead of the 8 bits in the code, so that the levels are few enough to draw. With 8 bits the five weights keep a handful of levels, as the printout above shows. The last step shows the usual remedy of handling the outlier separately, which is what LLM.int8 below does. Source: [quantisation.py](../../visuals/src/hardware-engineering/02-inference-optimisation/quantisation.py).

## Design choices

| Choice | Options | Trade-off |
|---|---|---|
| Bits per weight | 8, 6, 5, 4, 3, 2 | Fewer bits: smaller and faster, more error |
| Granularity | One scale per tensor, per row/column, or per small group | Finer groups: less error, slightly more overhead |
| What is quantised | Weights only, or weights and activations | Activations are harder because their range depends on the input |
| When | After training (PTQ) or during training (QAT) | QAT is more accurate, but needs training |

![Diagram: The same table of twenty weights rounded three times. With one scale for all, most cells have a large error and the average is 0.33. With one scale per row, only the row holding the weight 8.0 has large errors and the average is 0.08. With one scale per group of two, only one neighbour of 8.0 has a large error and the average is 0.03.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/scale-granularity.svg)

Diagram: granularity, on twenty made-up weights rounded to 4 bits. A white outline goes round the weights that share a scale, and a brighter red means a larger rounding error. The outlier (yellow) keeps its own value and spoils only the weights inside its outline. The averages are calculated the way the worked example rounds. Real groups are larger than two weights, so their scales cost less. Source: [quantisation_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/quantisation_diagrams.py).

**PTQ** (post-training quantisation) takes a finished model and converts it. Some methods use a small **calibration set** of example text to see how the model behaves.

**QAT** (quantisation-aware training) simulates rounding in the forward pass during training so the weights adapt to it ([Jacob et al., 2017](https://arxiv.org/pdf/1712.05877)).

For LLMs, PTQ dominates because retraining is so expensive.

## Main methods for LLMs

![Diagram: The same table of weights and the same row of inputs under three methods; the third input is far larger than the rest. LLM.int8 lifts out that input and its column of weights and keeps them in 16 bits. GPTQ has rounded the first three columns and passes the error of the third on to the columns still to come. AWQ multiplies the third column by 3 and divides its input by 3 before rounding.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/three-ways-to-protect.svg)

Diagram: the first three methods below, on the same made-up layer. Each input multiplies the column of weights under it, and a brighter cell is a larger weight. Yellow marks what each method does to protect the output. LLM.int8 leaves the column that meets the outlier unrounded. GPTQ lets later columns make up for an error. AWQ enlarges the column that matters, so that rounding it does less harm. Source: [quantisation_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/quantisation_diagrams.py).

### LLM.int8: treat outliers separately

[Dettmers et al. (2022)](https://arxiv.org/pdf/2208.07339):

1. Give every row of the input and every column of the weight matrix its own scale.
2. Find the few feature dimensions that contain outlier values (magnitude above 6 in their experiments).
3. Compute those dimensions in 16-bit, and everything else in 8-bit.
4. Add the two results.

Outlier dimensions were about 0.1% of the total. Memory roughly halves, with no measured loss in quality for models up to 175B parameters.

### GPTQ: fix up the rounding errors

[Frantar et al. (2022)](https://arxiv.org/pdf/2210.17323):

1. Work one layer at a time.
2. Aim to keep the layer's **output** the same on calibration data, rather than keeping each weight close: minimise $\lVert WX - W_q X \rVert^2$.
3. Quantise weights one after another. After each, adjust the not-yet-quantised weights to cancel the error just introduced.
4. Which adjustments are best comes from second-order information about the layer's inputs (the Hessian $2XX^\top$).

Result on OPT-175B (perplexity, lower is better):

| Method | Bits | Perplexity |
|---|---|---|
| Original | 16 | 8.34 |
| Round-to-nearest | 4 | 10.54 |
| GPTQ | 4 | 8.37 |
| GPTQ | 3 | 8.68 |

Quantising this model took about four hours on one A100.

### AWQ: protect the weights that matter

[Lin et al. (2023)](https://arxiv.org/pdf/2306.00978):

1. Observation: a small fraction of weights, 0.1% to 1%, matter far more than the rest.
2. The important ones are found by looking at **activations**, not weights. A weight that multiplies a large input has a large effect.
3. Keeping them at 16-bit would work but gives an awkward mixed format.
4. Instead, scale those weight channels up before rounding and scale the matching inputs down by the same factor. The result is unchanged mathematically, but the relative rounding error on the important weights shrinks.

No backpropagation is needed. Evidence for the observation: on OPT-6.7B at 3 bits, keeping just 1% of weights in 16-bit improved perplexity from 23.54 to 11.39.

### QLoRA: fine-tuning on top of a 4-bit model

[Dettmers et al. (2023)](https://arxiv.org/pdf/2305.14314):

- **NF4**: a 4-bit format whose levels are placed to suit bell-shaped weight distributions, rather than being evenly spaced.
- **Double quantisation**: the scales themselves are quantised, cutting their overhead from 0.5 to 0.127 bits per weight.
- The 4-bit base model is frozen. Small trainable **LoRA** adapters are added on top.

Fine-tuning a 65B model dropped from more than 780 GB of GPU memory to under 48 GB.

### GGUF formats (llama.cpp)

The names seen on downloadable models, such as `Q4_K_M`, are llama.cpp quantisation types. Figures for Llama-3.1-8B from the [llama.cpp quantize documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md):

| Type | Bits per weight | File size |
|---|---|---|
| F16 | 16.00 | 14.96 GiB |
| Q8_0 | 8.50 | 7.95 GiB |
| Q5_K_M | 5.70 | 5.33 GiB |
| Q4_K_M | 4.89 | 4.58 GiB |
| Q4_K_S | 4.67 | 4.36 GiB |

Note that bits per weight are not whole numbers: `Q4_K_M` costs 4.89 bits per weight, not 4. One general reason is that the scales have to be stored as well (QLoRA's double quantisation, above, exists to shrink exactly that overhead).

## Summary of methods

| Method | Needs calibration data | Needs training | Typical bits | Key idea |
|---|---|---|---|---|
| Round-to-nearest | No | No | 8 | Just round |
| LLM.int8 | No | No | 8 | Outlier dimensions in 16-bit |
| GPTQ | Yes | No | 3 to 4 | Compensate errors layer by layer |
| AWQ | Yes | No | 3 to 4 | Scale up important channels |
| QLoRA | No | Adapters only | 4 | NF4 base plus LoRA |
| QAT | No | Yes | Any | Train with simulated rounding |

## Does it actually run faster?

Not automatically. Two cases:

| Case | Effect |
|---|---|
| Memory-bound decoding | Faster, because fewer bytes are read per step. [Pope et al. (2022)](https://arxiv.org/pdf/2211.05102) report 28.5 ms per token with 8-bit weights against 36.9 ms at 16-bit for PaLM 540B. |
| Compute-bound work | Only faster if the hardware has fast arithmetic for that format. Otherwise weights are converted back to 16-bit before use, as [QLoRA](https://arxiv.org/pdf/2305.14314) does, which adds work. |

Quantisation applies beyond weights too: the [KV cache](kv-caching.md) can be quantised, and [FlashAttention-3](flash-attention.md) has an 8-bit floating-point mode.

## Common confusions

- **Quantisation is not pruning or distillation.** Pruning removes weights. Distillation trains a smaller model. Quantisation keeps every weight but stores it more coarsely.
- **"4-bit" rarely means exactly 4 bits per weight.** See the GGUF table.
- **Smaller is not always faster.** It depends on whether the workload is memory-bound and on hardware support.
- **Quality loss is not uniform.** A model can look fine on average and still be worse on rare or hard inputs. Test on your own task.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [KV caching](kv-caching.md)
- [FlashAttention](flash-attention.md)
- [Number formats](../01-compute-fundamentals/number-formats.md): what the bits in each format mean.
- [KV cache compression and tiering](kv-cache-compression-and-tiering.md): quantising the cache instead of the weights.
- [Intrinsic metrics](../../theory/07-evaluation/intrinsic-metrics.md): perplexity as the quick check on quantisation damage
- [Memorisation and privacy](../../theory/08-safety/memorisation-and-privacy.md): rounding weights can bring back knowledge that unlearning had hidden
- [Pruning and sparsity](pruning-and-sparsity.md): the other way to shrink a model, and why it usually wins.
- [Model file formats and loading](../05-serving-systems/model-file-formats-and-loading.md): GGUF and the files quantised weights are stored in.
- [On-device inference](../05-serving-systems/on-device-inference.md): where low-bit weights are a necessity.

## Sources

- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/pdf/1712.05877) (Jacob et al., 2017)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/pdf/2208.07339) (Dettmers et al., 2022)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/pdf/2210.17323) (Frantar et al., 2022)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/pdf/2306.00978) (Lin et al., 2023)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/pdf/2305.14314) (Dettmers et al., 2023)
- [llama.cpp quantize tool documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
- [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102) (Pope et al., 2022)
