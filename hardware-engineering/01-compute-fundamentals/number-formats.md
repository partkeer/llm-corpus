# Number formats

## In one sentence

A number format is a rule for turning a fixed number of bits into a number, and each format trades range (how large and small it can go) against precision (how close together its values are).

## Why it matters

- Every weight, activation, gradient and cached key or value is stored in some format. The format sets the memory needed.
- When generation is limited by memory traffic, fewer bits per number means fewer bytes to move, so more speed. See [GPU architecture and roofline](gpu-architecture-and-roofline.md).
- Too few bits in the wrong place causes silent errors, overflow to infinity, or NaNs.

Other notes use these formats:

- [Mixed precision training](../04-training-systems/mixed-precision-training.md): training in 16 and 8 bits, and the table of largest and smallest values per format.
- [Quantisation](../02-inference-optimisation/quantisation.md): compressing a trained model to 8 or 4 bits.

This note explains what the bits themselves mean.

## The core problem

With $n$ bits there are only $2^n$ different patterns. So a format can represent at most $2^n$ different numbers.

| Bits | Patterns |
|---|---|
| 4 | 16 |
| 8 | 256 |
| 16 | 65,536 |
| 32 | about 4.3 billion |

The design question is where on the number line to place those values. There are two basic answers.

| | Integers and fixed point | Floating point |
|---|---|---|
| Spacing of values | Even | Fine near zero, coarse far from it |
| Error | The same absolute size everywhere | Roughly the same percentage everywhere |
| Range | Narrow | Very wide |
| Suits | Values in a known, limited range | Values spanning many orders of magnitude |

Neural networks have both kinds of value. Gradients can be a millionth the size of activations, which favours floating point. A finished weight matrix sits in a known range, which makes integers workable.

## Integers and fixed point

**Unsigned integers.** The bits are a binary number. Eight bits give 0 to 255.

**Signed integers** use two's complement:

- The top bit counts as $-2^{n-1}$ instead of $+2^{n-1}$.
- Eight bits give −128 to 127.
- −1 is stored as all ones.

Integer arithmetic is exact until the result leaves the range. Then it wraps around: 127 + 1 becomes −128 in `int8`. Some hardware saturates instead, meaning it stops at the limit.

**Fixed point** is an integer with an agreed scale. The stored integer $q$ stands for the real number

$$r = S \times (q - Z)$$

- $S$ is the scale, the real-number size of one integer step.
- $Z$ is the zero point, the integer that stands for 0.

This is the scheme in [Jacob et al. (2017)](https://arxiv.org/pdf/1712.05877), which showed how to run a whole network with integer arithmetic only: 8-bit inputs to each multiplication, with sums collected in 32-bit integers so they do not overflow. The [Quantisation](../02-inference-optimisation/quantisation.md) note covers how $S$ and $Z$ are chosen.

## Floating point

Floating point is scientific notation in binary. In decimal, $6.02 \times 10^{23}$ has a sign, some digits and an exponent. A float has the same three parts.

| Field | Meaning |
|---|---|
| Sign | 1 bit. 0 for positive, 1 for negative. |
| Exponent | Which power of two the number lies near. This sets the range. |
| Fraction | The digits after the binary point. This sets the precision. It is also called the mantissa. |

For ordinary ("normal") numbers the value is

$$\text{value} = (-1)^{\text{sign}} \times 1.\text{fraction} \times 2^{\,E - \text{bias}}$$

Two details in that formula:

- **The hidden 1.** In binary scientific notation the leading digit is always 1, so it is not stored. That gains one bit of precision for free.
- **The bias.** The exponent field $E$ is stored as a plain unsigned integer. Subtracting a fixed bias gives negative exponents without a separate sign. For 16-bit floats the bias is 15.

### Worked example: −2.5 in 16 bits

1. Sign: negative, so the sign bit is 1.
2. $2.5 = 1.25 \times 2^1$, so the true exponent is 1.
3. Stored exponent: $1 + 15 = 16$, which is `10000`.
4. Fraction: $0.25$ is `01` in binary, padded to `0100000000`.
5. Result: `1 10000 0100000000`.

### Special cases

Two exponent patterns are reserved.

| Exponent field | Fraction | Meaning |
|---|---|---|
| All zeros | Zero | Zero. There are two, +0 and −0. |
| All zeros | Non-zero | Subnormal number |
| All ones | Zero | Infinity, positive or negative |
| All ones | Non-zero | NaN, "not a number" |

- **Subnormals** drop the hidden 1. They fill the gap between zero and the smallest normal number with evenly spaced values, so results fade towards zero gradually instead of dropping to it. In 16 bits the smallest normal value is about $6.1 \times 10^{-5}$ and the smallest subnormal is about $6 \times 10^{-8}$, per [Wikipedia's half-precision page](https://en.wikipedia.org/wiki/Half-precision_floating-point_format).
- **Infinity** is what overflow produces.
- **NaN** is the result of an undefined operation such as infinity minus infinity or zero divided by zero. Any calculation that uses a NaN gives a NaN, which is why one bad value can spread through a whole network within a step. See [Initialisation and stability](../../theory/03-training/initialisation-and-stability.md).

### Spacing and rounding

Within one power of two, values are evenly spaced. Each time the number doubles, the spacing doubles too.

- With $f$ fraction bits, the gap between neighbouring values near $x$ is about $x \times 2^{-f}$.
- So the relative error is roughly constant, and the absolute error grows with the size of the number.

When a result falls between two representable values, it is rounded to the nearer one. A tie goes to the neighbour whose last bit is 0, called round-to-nearest-even. [Goldberg (1991)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) explains why: always rounding ties upward makes repeated calculations drift, and rounding to even does not.

Consequences that show up in practice:

- **Small additions vanish.** If an update is less than half the gap at a weight's size, the weight does not change at all.
- **Long sums lose accuracy**, because the running total grows while the terms stay small.
- **Subtracting nearly equal numbers** leaves mostly rounding error, which Goldberg calls catastrophic cancellation.

![Animation: the values of a float with two fraction bits between 1 and 16, with gaps that double at every power of two](../../visuals/gifs/hardware-engineering/01-compute-fundamentals/float-spacing.gif)

Animation: a float with 2 fraction bits (the FP8 E5M2 layout) between 1 and 16. Every power-of-two interval holds four values, so the gap doubles each time: 0.25, 0.5, 1, then 2. Integers, on the lower line, keep a gap of 1 everywhere. Rounding shows the consequence: 2.7 becomes 2.5 (off by 0.2), while 10.8, a number four times larger, becomes 10 (off by 0.8). Source: [number_formats.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/number_formats.py).

## The formats used for LLMs

Relative step is $2^{-f}$ and decimal digits are derived from it (my arithmetic). Ranges are in the table in [Mixed precision training](../04-training-systems/mixed-precision-training.md).

| Format | Sign + exponent + fraction | Bias | Relative step | Roughly | Typical use |
|---|---|---|---|---|---|
| FP32 | 1 + 8 + 23 | 127 | $1.2 \times 10^{-7}$ | 7 decimal digits | Master weights, optimiser state, sensitive sums |
| FP16 | 1 + 5 + 10 | 15 | $9.8 \times 10^{-4}$ | 3 digits | Inference weights and activations |
| BF16 | 1 + 8 + 7 | 127 | $7.8 \times 10^{-3}$ | 2 digits | Training arithmetic |
| FP8 E4M3 | 1 + 4 + 3 | 7 | $0.125$ | 1 digit | Weights and activations |
| FP8 E5M2 | 1 + 5 + 2 | 15 | $0.25$ | Under 1 digit | Gradients |
| FP4 E2M1 | 1 + 2 + 1 | 1 | $0.5$ | 8 magnitudes in total | Only with block scaling |
| INT8 | Two's complement | None | Even spacing | 256 levels | Quantised inference |

![Diagram: seven number formats, one cell per bit, coloured by sign, exponent and fraction. FP32 has 1 + 8 + 23 bits, BF16 1 + 8 + 7, FP16 1 + 5 + 10, FP8 E4M3 1 + 4 + 3, FP8 E5M2 1 + 5 + 2, FP4 E2M1 1 + 2 + 1, and INT8 has 8 bits for a whole number. Beside each is its largest value and the size of its steps](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/bit-layouts.svg)

Diagram: exponent bits (yellow) buy range, and fraction bits (blue) buy detail. On the right is what each format gets: the largest value, and the gap to the next value as a share of the number. BF16 is FP32 without its last 16 bits, so it keeps the range but loses detail. FP16 gives more bits to detail and fewer to range. INT8 has no exponent and needs a separate scale. Source: [number_formats_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/number_formats_diagrams.py).

Notes on individual formats:

- **BF16 is FP32 with the last 16 fraction bits removed.** It keeps all 8 exponent bits. [Kalamkar et al. (2019)](https://arxiv.org/pdf/1905.12322) give this as its attraction: the same range as FP32, simple conversion, and no extra tuning. FP16 has a narrower range and needs loss scaling during training.
- **FP8 comes in two layouts.** [Micikevicius et al. (2022)](https://arxiv.org/pdf/2209.05433) recommend E4M3 for weights and activations and E5M2 for gradients, which need more range.
- **E4M3 bends the standard rules.** It has no infinities and only one NaN pattern. That frees seven more bit patterns for real values, raising the largest value from 240 to 448. Converting an infinity to E4M3 gives a NaN.
- **Names follow a pattern.** E4M3 means 4 exponent bits and 3 fraction ("mantissa") bits. The sign bit is implied.

## Block formats: sharing a scale

With 8 bits or fewer, one float cannot cover the range a whole tensor needs. FP4 has only these magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6.

The fix is to split the tensor into small blocks and store one shared scale per block. Each element's value is its small float multiplied by the block's scale.

- The scale carries the range.
- The elements carry the detail within the block.
- A block of small numbers gets a small scale, so it keeps its detail even if another block holds large numbers.

![Diagram: 32 numbers before and after rounding to FP4, in two halves, one twenty times smaller than the other. With one scale for all 32, 12 of the 16 small numbers become 0 and their error is 0.68. With one scale for each half, the small numbers keep their shape and their error is 0.09](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/scale-per-block.svg)

Diagram: with one shared scale, the smallest step is about as big as the largest of the small numbers, so most of them become 0 (yellow). A scale for each half brings the error on those numbers from 0.68 down to 0.09. The large half is the same either way. The numbers come from the example below, which keeps each scale exact. A real format rounds it too. Source: [number_formats_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/number_formats_diagrams.py).

| Family | Block size | Elements | Scale per block | Extra |
|---|---|---|---|---|
| MXFP8, MXFP6, MXFP4, MXINT8 | 32 | 8-bit float, 6-bit float, 4-bit float, 8-bit integer | 8 bits, a power of two | None |
| NVFP4 | 16 | 4-bit float (E2M1) | 8-bit float (E4M3) | One FP32 scale per tensor |

- The MX ("microscaling") formats are defined in [Rouhani et al. (2023)](https://arxiv.org/pdf/2310.10537), written by authors from Microsoft, AMD, Intel, Meta, NVIDIA and Qualcomm. The paper reports that MXINT8 matched FP32 when a trained model was converted directly with no further adjustment.
- NVFP4 is NVIDIA's variant. Smaller blocks and a scale with fraction bits fit each block more closely, according to the [NVFP4 pretraining paper](https://arxiv.org/pdf/2509.25149).
- Storage cost: 4 bits plus 8 bits shared between 16 values gives 4.5 bits per value. [NVIDIA's blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) puts that at about 3.5 times smaller than FP16 and 1.8 times smaller than FP8.
- Training in 4 bits needs more than the format. The NVFP4 paper trained a 12-billion-parameter model on 10 trillion tokens with loss close to an FP8 baseline, using random rounding on gradients, a transform that spreads out outliers, and some layers left at higher precision.

Block scaling is the same idea as per-channel and per-group scales in [quantisation](../02-inference-optimisation/quantisation.md), written into the number format itself so that hardware can compute on it directly.

## A runnable example

```python
import numpy as np

# 1. Look at the raw bits of a 16-bit float: 1 sign bit, 5 exponent bits, 10 fraction bits
def bits16(x):
    b = format(int(np.array(x, dtype=np.float16).view(np.uint16)), "016b")
    return f"{b[0]} {b[1:6]} {b[6:]}"

for x in (1.0, -2.5, 0.1, 65504.0):
    print(f"{x:>8} -> {bits16(x)}   stored as {float(np.float16(x))!r}")

# 2. One rule decodes every small float format: sign, exponent field E, fraction field F
def decode(s, E, F, e_bits, f_bits):
    bias = 2 ** (e_bits - 1) - 1
    frac = F / 2 ** f_bits
    if E == 0:                                   # subnormal: no hidden leading 1
        return (-1) ** s * 2.0 ** (1 - bias) * frac
    return (-1) ** s * 2.0 ** (E - bias) * (1 + frac)

s, E, F = 1, 0b10000, 0b0100000000               # the bits of -2.5 from block 1
print("decode by hand:", decode(s, E, F, 5, 10))

# 3. Every value a 4-bit float (E2M1) can hold, and the positive range of FP8 E4M3
fp4 = sorted({decode(0, E, F, 2, 1) for E in range(4) for F in range(2)})
print("FP4 magnitudes:", fp4)
e4m3 = sorted({decode(0, E, F, 4, 3) for E in range(16) for F in range(8)} - {decode(0, 15, 7, 4, 3)})
print(f"E4M3: {len(e4m3)} magnitudes, smallest non-zero {e4m3[1]}, largest {e4m3[-1]}")

# 4. The gap between neighbouring values grows with the size of the number
for x in (1.0, 1024.0, 32768.0):
    print(f"float16 gap at {x:>7}: {float(np.spacing(np.float16(x)))}")
print("float16: 2048 + 1 =", float(np.float16(2048) + np.float16(1)))
print("float32: 16777216 + 1 =", float(np.float32(16777216) + np.float32(1)))

# 5. Integers: evenly spaced, exact, and they wrap around on overflow
a = np.array([127, -1], dtype=np.int8)
print("int8 bits of 127 and -1:", [format(int(v), "08b") for v in a.view(np.uint8)])
print("127 + 1 in int8:", int((a + np.int8(1))[0]))

# 6. Block scaling: 32 numbers stored on the FP4 grid, with one scale or one scale per block of 16
rng = np.random.default_rng(0)
x = rng.normal(size=32)
x[:16] *= 0.05                                   # the first block holds much smaller numbers
grid = np.array(sorted(set(fp4) | {-v for v in fp4}))

def to_fp4(block):
    scale = np.abs(block).max() / 6.0            # 6 is the largest FP4 value
    nearest = grid[np.abs(block[:, None] / scale - grid).argmin(axis=1)]
    return nearest * scale

one_scale = to_fp4(x)
per_block = np.concatenate([to_fp4(x[:16]), to_fp4(x[16:])])
rel = lambda y, sl: np.linalg.norm(y[sl] - x[sl]) / np.linalg.norm(x[sl])
small = slice(0, 16)
print(f"error on the small block: one scale {rel(one_scale, small):.2f} | per-block scale {rel(per_block, small):.2f}")
print("bits per value with an 8-bit scale per 16 values:", 4 + 8 / 16)
```

Output:

```
     1.0 -> 0 01111 0000000000   stored as 1.0
    -2.5 -> 1 10000 0100000000   stored as -2.5
     0.1 -> 0 01011 1001100110   stored as 0.0999755859375
 65504.0 -> 0 11110 1111111111   stored as 65504.0
decode by hand: -2.5
FP4 magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E4M3: 127 magnitudes, smallest non-zero 0.001953125, largest 448.0
float16 gap at     1.0: 0.0009765625
float16 gap at  1024.0: 1.0
float16 gap at 32768.0: 32.0
float16: 2048 + 1 = 2048.0
float32: 16777216 + 1 = 16777216.0
int8 bits of 127 and -1: ['01111111', '11111111']
127 + 1 in int8: -128
error on the small block: one scale 0.68 | per-block scale 0.09
bits per value with an 8-bit scale per 16 values: 4.5
```

Walking through it:

1. **Block 1.** Reinterprets the 16 bits of a float as an integer and prints them in three groups. The line for −2.5 matches the worked example above. 0.1 has no exact binary form, so the nearest 16-bit value is stored instead, about 0.09998. 65,504 is the largest finite value: the highest exponent that is not reserved, with every fraction bit set.
2. **Block 2.** The decoding rule as a function. The bias is computed from the number of exponent bits. An exponent field of zero takes the subnormal branch, with no hidden 1. Decoding the bits from block 1 gives −2.5 back.
3. **Block 3.** The same function lists every value of two small formats. FP4 gives the eight magnitudes quoted earlier. For E4M3, removing the single NaN pattern leaves 127 magnitudes, from $2^{-9}$ up to 448. These match the published tables.
4. **Block 4.** The gap in 16 bits is about 0.001 near 1, exactly 1 near 1,024 and 32 near 32,768. Near 2,048 the gap is 2, so adding 1 is a tie and rounds back down to the even neighbour. The same thing happens in 32 bits at about 16.8 million, which is $2^{24}$.
5. **Block 5.** 127 is `01111111` and −1 is all ones. Adding 1 to 127 wraps to −128.
6. **Block 6.** Thirty-two numbers, the first sixteen made twenty times smaller. With one scale for all of them, the scale is set by the large numbers, and the small block is rounded mostly to zero or to the smallest step, giving 68% error. With a scale per block, the error falls to 9%. The scale here is an exact float, a simplification. Real formats store it in 8 bits.

## Hardware support

A format only saves time if the chip can multiply in it directly. Otherwise values are converted to a wider format first, which saves memory but adds work.

| Format | NVIDIA GPU generations that compute in it |
|---|---|
| BF16 | Ampere (A100) and later |
| FP8 | Ada and Hopper (H100) and later |
| MXFP8 and NVFP4 | Blackwell data-centre GPUs |

This table follows the [Transformer Engine support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html), which describes what NVIDIA's own library supports. Other points:

- BF16 is also supported on recent Intel, AMD, Arm and Apple processors and on Google's TPUs, according to [Wikipedia's bfloat16 page](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format).
- [PyTorch](https://docs.pytorch.org/docs/2.16/tensor_attributes.html) lists data types for both FP8 layouts and for packed FP4, alongside the usual 16-bit and 32-bit floats and integers.

## What it means for model size

Worked estimate for a model with 7 billion parameters (my arithmetic):

| Format | Bits per parameter | Size |
|---|---|---|
| FP32 | 32 | 28 GB |
| FP16 or BF16 | 16 | 14 GB |
| FP8 or INT8 | 8 | 7 GB |
| NVFP4 | 4.5 | about 3.9 GB |

The same factors apply to activations and to the [KV cache](../02-inference-optimisation/kv-caching.md).

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| More exponent bits | Wider range, fewer overflows and underflows | Fewer bits left for precision |
| More fraction bits | Finer steps | Narrower range, or more bits in total |
| Integers | Simple, exact arithmetic | A scale must be chosen beforehand, and outliers waste levels |
| Block scaling | Usable range at 4 to 8 bits | Extra bits per block, and hardware must understand the layout |
| Fewer bits overall | Less memory and less memory traffic | More rounding error, and more care about which tensors can tolerate it |

## Common confusions

- **Same bit count does not mean same behaviour.** FP16 and BF16 are both 16 bits. One has more precision, the other more range.
- **FP8 is not INT8.** FP8 values are spaced unevenly and need no separate scale to cover a wide range. INT8 values are evenly spaced and always come with a scale.
- **"4-bit" means several things.** The 4-bit formats in the [Quantisation](../02-inference-optimisation/quantisation.md) note, such as NF4, are codes looked up in a table and converted to 16 bits before arithmetic. FP4 with block scaling is a format the hardware multiplies in directly.
- **Precision is relative.** A 16-bit float is accurate to about 0.001 near 1 and only to about 32 near 32,768.
- **Infinity and NaN are different.** Infinity is a number that became too large. NaN is the result of an operation with no defined answer.
- **Storage format and compute format can differ.** Weights may be kept in 4 bits and multiplied in 16.
- **Decimal fractions are usually not exact.** 0.1 cannot be written in a finite number of binary digits, in any float format.

## Related concepts

- [Mixed precision training](../04-training-systems/mixed-precision-training.md): using these formats during training.
- [Quantisation](../02-inference-optimisation/quantisation.md): converting a trained model to fewer bits.
- [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md): fewer bits for cached keys and values.
- [GPU architecture and roofline](gpu-architecture-and-roofline.md): why bytes moved matter.
- [Training memory accounting](../04-training-systems/training-memory-accounting.md): bytes per parameter during training.
- [Initialisation and stability](../../theory/03-training/initialisation-and-stability.md): where infinities and NaNs come from.
- [CPU inference](cpu-inference.md): where low-bit formats matter most.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): which GPU generation added which narrow format.

## Sources

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) (Goldberg, 1991)
- [Half-precision floating-point format](https://en.wikipedia.org/wiki/Half-precision_floating-point_format) (Wikipedia)
- [bfloat16 floating-point format](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format) (Wikipedia)
- [A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/pdf/1905.12322) (Kalamkar et al., 2019)
- [FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433) (Micikevicius et al., 2022)
- [Microscaling Data Formats for Deep Learning](https://arxiv.org/pdf/2310.10537) (Rouhani et al., 2023)
- [Pretraining Large Language Models with NVFP4](https://arxiv.org/pdf/2509.25149) (NVIDIA, 2025)
- [Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) (NVIDIA, 2025)
- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/pdf/1712.05877) (Jacob et al., 2017)
- [Datatype and hardware support matrix, Transformer Engine documentation](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) (NVIDIA)
- [Tensor attributes, PyTorch documentation](https://docs.pytorch.org/docs/2.16/tensor_attributes.html)
