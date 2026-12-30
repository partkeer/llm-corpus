# Mixed precision training

## In one sentence

Mixed precision training does the heavy arithmetic in a small number format (16 or even 8 bits) for speed and memory, while keeping the few numerically delicate parts in 32 bits so that the model still learns correctly.

## Why it matters

- 16-bit numbers take half the memory of 32-bit ones, for weights in use, gradients and activations alike.
- GPUs multiply low-precision matrices much faster. [NVIDIA's guide](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) quotes up to 3 times overall speed-up on tensor-core GPUs for the most arithmetic-heavy models.
- It is the default for LLM training. The open question today is how far below 16 bits it can go.

## The problem it solves

A 32-bit float (FP32) is the safe default, but it is wasteful. Most of a training step is matrix multiplication, which does not need 32 bits of precision.

Simply switching everything to 16 bits breaks training, though. Three things go wrong, and each has a specific fix. The original recipe is from [Micikevicius et al. (2017)](https://arxiv.org/pdf/1710.03740).

## The number formats

A floating-point number has a sign bit, exponent bits (which set the range) and fraction bits (which set the precision).

| Format | Sign + exponent + fraction bits | Largest value | Smallest positive value | Source |
|---|---|---|---|---|
| FP32 | 1 + 8 + 23 | about $3.4 \times 10^{38}$ | about $1.4 \times 10^{-45}$ | [Kalamkar et al. (2019)](https://arxiv.org/pdf/1905.12322) |
| FP16 | 1 + 5 + 10 | 65,504 | $2^{-24} \approx 6 \times 10^{-8}$ | [NVIDIA](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html) |
| BF16 | 1 + 8 + 7 | about $3.4 \times 10^{38}$ | about $1.2 \times 10^{-38}$ | [Kalamkar et al. (2019)](https://arxiv.org/pdf/1905.12322) |
| FP8 E4M3 | 1 + 4 + 3 | 448 | $2^{-9}$ | [Micikevicius et al. (2022)](https://arxiv.org/pdf/2209.05433) |
| FP8 E5M2 | 1 + 5 + 2 | 57,344 | $2^{-16}$ | [Micikevicius et al. (2022)](https://arxiv.org/pdf/2209.05433) |

The key comparison is FP16 against BF16. Both use 16 bits, but they spend them differently:

- **FP16** has more fraction bits, so it is more precise, but its range is narrow. NVIDIA's guide puts it at 40 powers of two, against 264 for FP32.
- **BF16** ("brain float") keeps FP32's 8 exponent bits, so it has the same range as FP32, and gives up precision instead.

![Diagram: seven number formats, one cell per bit, coloured by sign, exponent and fraction. FP32 has 1 + 8 + 23 bits, BF16 1 + 8 + 7, FP16 1 + 5 + 10, FP8 E4M3 1 + 4 + 3, FP8 E5M2 1 + 5 + 2, FP4 E2M1 1 + 2 + 1, and INT8 has 8 bits for a whole number. Beside each is its largest value and the size of its steps](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/bit-layouts.svg)

Diagram: the table with one cell per bit. Exponent bits (yellow) set the range, and fraction bits (blue) set the precision. BF16 is FP32 with its last 16 bits cut off, so the range stays and the steps get coarser: 0.8% of the number, against 0.1% for FP16. FP4 and INT8 are not in the table; [Number formats](../01-compute-fundamentals/number-formats.md) covers them. Source: [number_formats_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/number_formats_diagrams.py).

## What goes wrong in 16 bits, and the three fixes

### Problem 1: small gradients become zero

Any value smaller than $2^{-24}$ in magnitude becomes zero in FP16. Gradients are often that small. A zero gradient means the weight never updates.

**Fix: loss scaling.**

1. Multiply the loss by a scale factor $S$ before the backward pass.
2. By the chain rule, every gradient is now $S$ times larger, which lifts small ones into the representable range.
3. Divide the gradients by $S$ again before the optimiser uses them, in 32 bits.

Micikevicius et al. used constant factors from 8 to 32,000, and many networks needed none. One object-detection model diverged without scaling and matched the FP32 baseline with a factor of just 8.

In practice the factor is chosen automatically. NVIDIA's guide describes dynamic loss scaling:

- Start with a large $S$.
- If any gradient overflows to infinity or NaN, skip that update and halve $S$.
- After a run of clean steps (2,000 in their example), double $S$.

![Animation: a tiny gradient falling below the smallest 16-bit value, then surviving after loss scaling](../../visuals/gifs/hardware-engineering/04-training-systems/loss-scaling-underflow.gif)

Animation: values laid out by size, each mark 10,000 times the one before. The 32-bit format covers the whole line. The 16-bit format has a red zone at each end: values below about 0.00000006 become 0 and values above 65,504 become infinity. A gradient of 0.00000002 falls in the left red zone and is stored as 0. Multiplying by 1,024 first moves it to 0.00002, which fits. Dividing by 1,024 afterwards, in 32 bits, recovers the original value. Source: [mixed_precision_training.py](../../visuals/src/hardware-engineering/04-training-systems/mixed_precision_training.py).

### Problem 2: small updates vanish when added to a large weight

Even when an update is representable on its own, adding it to a much larger weight can lose it. FP16 carries about 11 bits of precision, so once a weight is more than about $2^{11} = 2{,}048$ times larger than its update, the sum can round back to the old weight.

**Fix: FP32 master weights.**

- Keep a 32-bit copy of every weight. The optimiser updates this copy.
- Before each forward pass, make a 16-bit copy for the arithmetic.

The master copy adds 50% to weight storage compared with plain FP32 training. The paper notes this matters little, because activations dominate memory and those are halved. See [Training memory accounting](training-memory-accounting.md) for the full tally.

### Problem 3: long sums lose accuracy

Adding up many numbers (a softmax, a normalisation statistic) accumulates rounding error and can overflow.

**Fix: do reductions in FP32.** The paper recommends 32-bit arithmetic for large reductions, and 32-bit accumulation inside 16-bit dot products, even though the tensors are stored as FP16.

## Seeing all three in NumPy

NumPy has a real `float16` type, so the failures can be shown directly.

```python
import numpy as np

f16 = np.float16

# 1. Small gradients vanish: the smallest positive float16 is about 6e-8
g = 2e-8
print(f16(g))                                 # 0.0

# 2. Loss scaling: multiply first, do the 16-bit step, divide afterwards in 32 bits
scale = 1024.0
scaled = f16(g * scale)                       # representable now
print(np.float32(scaled) / np.float32(scale)) # ~2e-08

# 3. Large values overflow: the largest float16 is 65,504
print(f16(70000.0))                           # inf

# 4. Small updates to a 16-bit weight are lost, so the master copy stays in 32 bits
print(f16(1.0) + f16(1e-4) == f16(1.0))       # True: the update disappeared
print(np.float32(1.0) + np.float32(1e-4))     # 1.0001

# 5. bfloat16, emulated by keeping only the top 16 bits of a float32 (simple truncation)
def bf16(x):
    bits = np.array(x, dtype=np.float32).view(np.uint32)
    return (bits & np.uint32(0xFFFF0000)).view(np.float32)

print(bf16(2e-8))                             # ~2e-08: same range as float32, no underflow
print(bf16(1.0001))                           # 1.0: but coarser than float16 near 1
```

Output:

```
0.0
2.0023435e-08
inf
True
1.0001
1.990702e-08
1.0
```

Walking through it:

1. **Block 1.** A gradient of $2 \times 10^{-8}$ is below FP16's smallest value, so it is stored as exactly zero.
2. **Block 2.** Scaled by 1,024 it survives the 16-bit step. Dividing by 1,024 in 32 bits recovers it to within rounding error. This is loss scaling.
3. **Block 3.** 70,000 is above 65,504, so it becomes infinity. This is why the scale factor cannot be arbitrarily large, and why dynamic scaling watches for overflow.
4. **Block 4.** In FP16, $1.0 + 0.0001$ equals $1.0$: the update is lost. In FP32 it is kept. This is the case for master weights.
5. **Block 5.** The emulated BF16 stores the tiny gradient without any scaling. The price shows on the last line: near 1, BF16 cannot tell 1.0001 from 1.0.

## How it looks in PyTorch

PyTorch packages the recipe as two tools, described in its [AMP documentation](https://docs.pytorch.org/docs/stable/amp.html) and [AMP examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html).

**`torch.autocast`** chooses a precision for each operation inside its block:

- Linear layers, matrix multiplications and convolutions run in 16 bits.
- Softmax, log-softmax, layer normalisation, cross-entropy, powers and sums run in FP32.
- The default 16-bit type is `float16` on GPUs and `bfloat16` on CPUs.
- It should wrap the forward pass and the loss. The backward pass is called outside the block.

**`torch.amp.GradScaler`** handles loss scaling. The documented loop for each batch is:

1. `optimizer.zero_grad()`.
2. Forward pass and loss inside `autocast`.
3. `scaler.scale(loss).backward()`: scale the loss, then backpropagate.
4. `scaler.step(optimizer)`: unscale the gradients, then step. If any gradient is infinite or NaN, the step is skipped.
5. `scaler.update()`: adjust the scale factor for next time.

![Diagram: One training step as a loop between two bands. In the 32-bit band are the master weights, the softmax, normalisation and loss, a multiplication by S, a division by S, and the optimiser update. In the 16-bit band are the matrix multiplications and the backward pass. Arrows cross between the bands four times, and the update leads back to the master weights](../../visuals/diagrams/hardware-engineering/04-training-systems/precision-through-a-step.svg)

Diagram: one step, starting at the master weights and following the arrows. The heavy arithmetic is in 16 bits. The delicate parts stay in 32 (yellow), including both ends of loss scaling, where S is the scale factor. Two things are simplified. Softmax and normalisation really sit between the matrix multiplications of every layer, and their share of the backward pass also runs in 32 bits. Source: [mixed_precision_training_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/mixed_precision_training_diagrams.py).

One ordering rule causes many bugs. Gradient clipping (see [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md)) must see the true gradients, so call `scaler.unscale_(optimizer)` before clipping.

## BF16: the same idea without loss scaling

[Kalamkar et al. (2019)](https://arxiv.org/pdf/1905.12322) studied BF16 for training. Because its range matches FP32, small gradients are representable without loss scaling.

The other two fixes remain: results are accumulated in FP32, and an FP32 master copy of the weights is kept for the update.

The PyTorch documentation adds a practical warning: many models pretrained in BF16 may overflow if run in FP16, because of FP16's 65,504 ceiling.

## FP8: the current frontier

[Micikevicius et al. (2022)](https://arxiv.org/pdf/2209.05433) proposed two 8-bit formats with different jobs:

- **E4M3** (more precision, less range) for weights and activations.
- **E5M2** (more range, less precision) for gradients.

In their simulated experiments, a 175-billion-parameter GPT reached a perplexity of 6.68 with FP8 against 6.65 for the 16-bit baseline.

Two systems show what it takes in practice.

| System | What runs in 8 bits | What stays higher | Reported result |
|---|---|---|---|
| [FP8-LM](https://arxiv.org/pdf/2310.18313) | Weights in use, gradients, Adam's first moment | Master weights (FP16 with scaling), Adam's second moment (FP16) | GPT-175B: 39% less memory than BF16 |
| [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) | Matrix multiplications in linear layers | Embedding, output head, expert routing, normalisation, attention; FP32 master weights and gradients; BF16 Adam moments | Loss within 0.25% of BF16 training |

Points worth noting:

- 8 bits has so little range that one scale factor per tensor is not enough. DeepSeek-V3 scales activations in groups of 128 values and weights in 128 × 128 blocks. This is the same idea as per-group scales in [Quantisation](../02-inference-optimisation/quantisation.md).
- FP8-LM found that Adam's second moment needs more than 8 bits, because squaring small gradients underflows.
- FP8-LM's headline "75% faster than BF16" compares runs with different micro-batch sizes. At the same micro-batch size its table shows 21%.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| FP32 throughout | Simplest, safest | Twice the memory, slower arithmetic |
| FP16 + loss scaling | More precise than BF16 | Needs a scaler, can overflow at 65,504 |
| BF16 | No loss scaling, FP32's range | Fewer precision bits |
| FP8 | Roughly half of 16-bit again | Needs fine-grained scaling and careful choice of what to exclude |

## Common confusions

- **"Mixed precision means the model is 16-bit."** The optimiser still updates a higher-precision master copy. Only the arithmetic and stored activations are low precision.
- **"BF16 is just a worse FP16."** It is less precise but has far more range, which removes the need for loss scaling.
- **"Loss scaling changes the learning rate."** It does not. Gradients are divided by the same factor before the optimiser sees them.
- **"FP8 training and 8-bit quantisation are the same thing."** Quantisation compresses a finished model for inference. FP8 training uses 8-bit arithmetic while the weights are still changing.
- **"A skipped step means something is broken."** With dynamic loss scaling, an occasional skipped step is how the scaler finds the largest safe factor.

## Related concepts

- [Training memory accounting](training-memory-accounting.md): what the 16-bit and 32-bit copies add up to.
- [Quantisation](../02-inference-optimisation/quantisation.md): low precision for inference.
- [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md): Adam's moments and gradient clipping.
- [Initialisation and stability](../../theory/03-training/initialisation-and-stability.md): other sources of NaNs.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): tensor cores, which do the low-precision arithmetic.
- [Number formats](../01-compute-fundamentals/number-formats.md): how the bits of each format are laid out, and 4-bit block formats.

## Sources

- Micikevicius et al. (2017), [Mixed Precision Training](https://arxiv.org/pdf/1710.03740)
- NVIDIA, [Train With Mixed Precision](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/index.html)
- PyTorch documentation, [Automatic Mixed Precision package](https://docs.pytorch.org/docs/stable/amp.html)
- PyTorch documentation, [Automatic Mixed Precision examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html)
- Kalamkar et al. (2019), [A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/pdf/1905.12322)
- Micikevicius et al. (2022), [FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433)
- Peng et al. (2023), [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/pdf/2310.18313)
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437)
