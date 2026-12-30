# CPU inference

## In one sentence

A language model can run on an ordinary processor by using its vector instructions to do many small multiplications at once, but speed is capped by how fast the machine's memory can deliver the weights, which is far slower than on a GPU.

## Why it matters

- Every computer has a CPU. It is the only option on machines without a suitable GPU, and the fallback everywhere else.
- Small and quantised models run acceptably on CPUs, which is what makes local, private and offline use possible.
- The limits are instructive. The same two ceilings, arithmetic and memory bandwidth, apply as on a GPU, with very different numbers.
- Even in GPU serving, the CPU does tokenisation, sampling, scheduling and data movement, so its behaviour affects the whole system.

## What a CPU has to work with

| Resource | Role in inference |
|---|---|
| Cores | Independent processors, typically 8 to 100 or more. Each runs one thread of work |
| Vector instructions (SIMD) | Let one instruction act on many numbers at once |
| Caches | Small fast memories on the chip, in levels 1 to 3 |
| System memory (DDR or LPDDR) | Holds the weights. Much slower to read than a GPU's memory |

Compared with a GPU, a CPU has far fewer arithmetic units and a small fraction of the memory bandwidth. Its advantages are that it is already there, has large and cheap memory, and handles irregular work well.

## Vector instructions

**SIMD** stands for single instruction, multiple data: one instruction performs the same operation on several numbers at the same time ([Wikipedia](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)).

A processor has wide registers that hold several numbers side by side. A 512-bit register holds 16 numbers of 32 bits, or 64 numbers of 8 bits. One add instruction adds all of them at once.

### The main families

| Family | Processors | Register width | Notes |
|---|---|---|---|
| AVX2 | Most x86 chips of the last decade | 256 bits | The common baseline |
| AVX-512 | Intel server chips, AMD from Zen 4 | 512 bits, 32 registers | Double the width of AVX2 |
| AMX | Intel Xeon from 2023 (Sapphire Rapids) | 8 tiles of up to 16 rows of 64 bytes | A small matrix unit, not just wider vectors |
| NEON | All 64-bit Arm chips | 128 bits, 32 registers | Phones, Apple silicon, Arm servers |
| SVE and SVE2 | Newer Arm chips | Chosen by the chip maker, 128 to 2,048 bits | Code adapts to the width |
| SME | Newest Arm chips | Square tiles sized by the vector length | Arm's matrix extension |

Sources: Wikipedia's articles on [AVX-512](https://en.wikipedia.org/wiki/AVX-512), [AMX](https://en.wikipedia.org/wiki/Advanced_Matrix_Extensions) and [AArch64](https://en.wikipedia.org/wiki/AArch64).

### Instructions made for neural networks

Two additions matter most for LLMs.

**Integer dot products (VNNI).** Quantised models store weights as 8-bit integers. AVX-512 VNNI adds an instruction that multiplies groups of four pairs of bytes, sums the four products and adds the result to a running 32-bit total, all in one step. Before it, the same work took several instructions.

**Matrix tiles (AMX).** AMX adds eight two-dimensional registers called tiles. Each holds up to 16 rows of 64 bytes: 64 8-bit integers or 32 16-bit floats per row. One instruction multiplies two tiles and accumulates into a third. It supports 8-bit integers and the bfloat16 format, with 16-bit floats added later. In effect it is a small tensor core inside the CPU.

![Diagram: the multiplications done by one instruction, drawn as areas on one scale. Ordinary code does 1 pair of numbers. VNNI does 64 pairs of bytes and adds them in fours into 16 totals. AMX does 16,384 pairs, arranged as 16 × 16 results of 64 pairs each](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/vector-lanes.svg)

Diagram: the multiplications in one instruction, with areas to scale. VNNI's 64 pairs (yellow) are only one of the 256 squares that AMX fills. The AMX count is my arithmetic for full tiles of 8-bit integers: 16 × 16 results of 64 pairs is 16,384. It is not a comparison of speed, since the largest AMX multiplication takes 16 cycles ([Wikipedia](https://en.wikipedia.org/wiki/Advanced_Matrix_Extensions)). Source: [cpu_inference_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/cpu_inference_diagrams.py).

Arm's equivalents are SME for matrices and libraries such as [KleidiAI](https://github.com/ARM-software/kleidiai), a set of small tuned routines for AI workloads on Arm CPUs covering NEON, SVE and SME.

One historical caveat: on some older Intel chips, using 512-bit instructions made the processor lower its clock speed, which could cancel the gain. Wikipedia's AVX-512 article notes this applied mostly to designs before Ice Lake.

## How the multiplication is organised

The method is the one in [matrix multiplication on accelerators](matrix-multiplication-on-accelerators.md):

1. **Block** the matrices into pieces that fit in cache.
2. **Pack** each piece into a contiguous buffer.
3. Run a **micro-kernel** that keeps partial results in vector registers.

The micro-kernel is where the vector instructions live. Its design goal is reuse: load a vector once, then use it in several multiplications before loading the next.

A well-known example is the 2024 rewrite of the kernels in `llamafile`, later contributed to `llama.cpp` ([Tunney, 2024](https://justine.lol/matmul/)):

- Matrix multiplication was 95% of run time in the author's profile.
- The new kernels unroll the outer loop, so each loaded vector feeds several operations.
- Prompt processing became 30% to 500% faster on some weight formats.
- On one desktop chip the kernel reached 810 billion operations per second on a test multiplication, against 295 billion for a well-known vendor library.

Standard BLAS libraries were not used. The author's reason was threading: the library's threads and the application's threads competed with each other.

## The two ceilings on a CPU

### Arithmetic, for prompt processing

Reading a prompt is matrix-times-matrix work, limited by arithmetic. This is where vector width, core count and kernel quality pay off, and where CPUs trail GPUs by the largest margin.

### Memory bandwidth, for generation

Generating a token requires reading essentially all the weights once. On a CPU the weights are in system memory, and the limit is how fast that memory can be read.

The speed of system memory depends on the number of **memory channels**, the independent paths between memory modules and the processor.

- One DDR5-5600 channel moves about 45 GB/s (my arithmetic: 5,600 million transfers per second of 8 bytes each).
- A desktop has two channels: about 90 GB/s, matching the figure in a [2026 tuning guide](https://www.bigiron.cc/guides/llama-cpp-tuning-for-cpu-only-homelab-inference).
- A server has eight or more per processor.

For comparison, one H100 GPU reads its memory at about 3,350 GB/s. A desktop CPU has under 3% of that.

## In code

```python
import numpy as np
rng = np.random.default_rng(0)

# Part 1: an 8-bit dot product the way a 512-bit vector instruction does it.
# One instruction (VPDPBUSD in AVX-512 VNNI) takes 64 unsigned bytes and 64 signed bytes,
# multiplies them in pairs, adds each group of four products, and accumulates 16 sums.
n = 4096
activations = rng.integers(0, 128, size=n, dtype=np.uint8)      # unsigned 8-bit
weights = rng.integers(-127, 128, size=n, dtype=np.int8)        # signed 8-bit

def dot_scalar(a, w):
    total, steps = 0, 0
    for x, y in zip(a, w):
        total += int(x) * int(y)
        steps += 1                                              # one multiply-add per element
    return total, steps

def dot_vnni(a, w, width=64):
    acc = np.zeros(width // 4, dtype=np.int32)                  # 16 lanes of 32 bits
    steps = 0
    for i in range(0, len(a), width):
        products = a[i:i + width].astype(np.int32) * w[i:i + width].astype(np.int32)
        acc += products.reshape(-1, 4).sum(axis=1)              # sum each group of four
        steps += 1                                              # one vector instruction
    return int(acc.sum()), steps

s, s_steps = dot_scalar(activations, weights)
v, v_steps = dot_vnni(activations, weights)
print(f"scalar: result {s:>9}, {s_steps:>5} multiply-add steps")
print(f"vector: result {v:>9}, {v_steps:>5} instructions  ({s_steps // v_steps}x fewer)")

# Part 2: the memory ceiling. Each DDR channel moves (transfers per second) x 8 bytes.
def channel_gb_per_s(mega_transfers):
    return mega_transfers * 1e6 * 8 / 1e9

machines = [("Laptop / desktop", 2, 5600), ("Workstation", 4, 5600),
            ("1-socket server", 8, 6400), ("2-socket server", 16, 6400)]
models = [("8B at 4.5-bit", 4.5), ("27B at 4.5-bit", 15.2), ("70B at 4.5-bit", 39.4)]
print(f"\n{'machine':<18} {'channels':>8} {'GB/s':>7}" + "".join(f"{m:>16}" for m, _ in models))
for name, channels, speed in machines:
    bandwidth = channels * channel_gb_per_s(speed)
    row = "".join(f"{bandwidth / gb:>12.0f} t/s" for _, gb in models)
    print(f"{name:<18} {channels:>8} {bandwidth:>7.0f}{row}")
```

Output:

```text
scalar: result     68782,  4096 multiply-add steps
vector: result     68782,    64 instructions  (64x fewer)

machine            channels    GB/s   8B at 4.5-bit  27B at 4.5-bit  70B at 4.5-bit
Laptop / desktop          2      90          20 t/s           6 t/s           2 t/s
Workstation               4     179          40 t/s          12 t/s           5 t/s
1-socket server           8     410          91 t/s          27 t/s          10 t/s
2-socket server          16     819         182 t/s          54 t/s          21 t/s
```

Walking through it:

1. Part 1 makes 4,096 unsigned 8-bit activations and 4,096 signed 8-bit weights, the layout the integer dot-product instruction expects.
2. `dot_scalar` is the plain loop: one multiply and add per element, 4,096 steps.
3. `dot_vnni` imitates the vector instruction. Each step takes 64 pairs of bytes, multiplies them, sums the products in groups of four, and adds the 16 sums to 16 running totals.
4. Both give 68,782. The vector version takes 64 instructions instead of 4,096 steps.
5. Real hardware would not be exactly 64 times faster, since loading data also takes time, but this is where the gain comes from.
6. Part 2 computes memory bandwidth from channel count and speed, then divides by model size to get a ceiling in tokens per second.
7. A two-channel desktop tops out near 20 tokens per second on an 8-billion-parameter model at about 4.5 bits per weight, and 2 on a 70-billion one.
8. Servers with many channels do much better on paper: over 400 GB/s for one processor.

### Ceilings against reality

These are ceilings. Measured speeds fall well short.

- The tuning guide estimates 5 to 15 tokens per second for 7 to 8 billion parameter models on AVX2 desktops, and 15 to 25 on recent AVX-512 chips.
- A 2026 [write-up](https://learn.biosrag.com/2026/09/28/llamacpp-vllm) of a two-processor server measured 4.8 tokens per second on a 27-billion-parameter model. The author's theoretical ceiling for that machine was about 25. The observed rate corresponds to roughly 79 GB/s of weight traffic out of 410 GB/s available.

Both are individual reports, not controlled benchmarks. The gap between ceiling and reality comes from the factors in the next section.

## Threading and memory layout

**Threads.** The work is split across cores, one thread each.

- Use one thread per **physical** core. Extra logical threads (hyper-threading) share a core's arithmetic units and add contention without adding capacity, according to the tuning guide.
- Beyond the point where memory bandwidth is saturated, more threads do not help. Generation often stops scaling well before all cores are in use.
- On chips that mix fast and slow cores, the slow ones can hold the fast ones back when threads work in lockstep.

**NUMA.** A server with two processors has two sets of memory, one attached to each. Reaching the other processor's memory is slower. If the weights sit on one side and threads run on the other, effective bandwidth can halve. The fix is to pin threads and spread memory so that each processor reads its own.

**Loading.** Weights are usually **memory-mapped**: the file is mapped into memory and read from storage on first touch. This makes start-up fast and the first response slow, and under memory pressure the operating system can evict pages. Locking the model in memory avoids this at the cost of needing the full amount of RAM free. See [model file formats and loading](../05-serving-systems/model-file-formats-and-loading.md).

## Why quantisation matters even more here

On a CPU, [quantisation](../02-inference-optimisation/quantisation.md) helps three times over:

1. **Fewer bytes to read.** A model at 4.5 bits per weight is under a third the size of the 16-bit version, so the memory ceiling triples.
2. **More numbers per instruction.** A 512-bit register holds 64 8-bit values but only 16 32-bit ones.
3. **It fits.** Consumer machines have limited memory.

This is why CPU inference is almost always done with 4-bit to 8-bit weights.

## Where CPU inference makes sense

| Situation | Reason |
|---|---|
| Small models, up to a few billion parameters | Fast enough for interactive use |
| Privacy or offline requirements | No data leaves the machine |
| Low or bursty volume | No GPU to buy or keep idle |
| Embedding and classification models | Small, and batch well |
| Very large memory needs | A server can hold terabytes of system memory |

Where it does not: high-throughput serving, large models at interactive speed, long prompts. The tuning guide's own summary is that CPU inference is adequate for slow chat and one-off generation, and not for code completion or agent loops.

Apple silicon is a middle case. Its chips pair CPU cores with a GPU and unusually fast unified memory, so its numbers sit between a desktop CPU and a datacentre GPU. See [other accelerators](other-accelerators.md).

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| CPU instead of GPU | No extra hardware; large cheap memory | Far lower speed, especially on long prompts |
| More threads | Faster prompt processing | No gain once memory is saturated; contention |
| Lower-bit quantisation | Higher ceiling; fits in memory | Accuracy loss at very low bit widths |
| Memory mapping | Fast start; shared between processes | Slow first use; pages can be evicted |
| More memory channels | Higher bandwidth | Server-class hardware |
| Wider vector instructions | More arithmetic per instruction | Only helps arithmetic-limited phases |

## Common confusions

- **"More cores means proportionally faster generation."** Generation is limited by memory bandwidth. Cores beyond that point wait.
- **"CPU inference is slow because CPUs are bad at arithmetic."** For generation, the main reason is slow memory.
- **"More RAM makes it faster."** More RAM lets larger models fit. Speed depends on channels and their transfer rate.
- **"Hyper-threading doubles the useful threads."** Logical threads share the same arithmetic units.
- **"AVX-512 makes everything faster."** It helps arithmetic-limited work such as prompt processing. It does not raise memory bandwidth.
- **"A two-processor server is twice as fast."** Only if memory and threads are placed so each processor reads its own memory.

## Related concepts

- [Matrix multiplication on accelerators](matrix-multiplication-on-accelerators.md): blocking, packing and micro-kernels.
- [Memory technology](memory-technology.md): why system memory is slower than HBM.
- [GPU architecture and the roofline model](gpu-architecture-and-roofline.md): the two ceilings in general.
- [Number formats](number-formats.md): the integer and float formats the instructions operate on.
- [Other accelerators](other-accelerators.md): Apple silicon and NPUs.
- [Quantisation](../02-inference-optimisation/quantisation.md): the technique that makes CPU inference practical.
- [Serving engines compared](../05-serving-systems/serving-engines-compared.md): `llama.cpp` among the engines.
- [On-device inference](../05-serving-systems/on-device-inference.md): phones and laptops.

## Sources

- Wikipedia, [Single instruction, multiple data](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data), [AVX-512](https://en.wikipedia.org/wiki/AVX-512), [Advanced Matrix Extensions](https://en.wikipedia.org/wiki/Advanced_Matrix_Extensions) and [AArch64](https://en.wikipedia.org/wiki/AArch64)
- Arm, [KleidiAI](https://github.com/ARM-software/kleidiai)
- Goto and van de Geijn (2008), [Anatomy of High-Performance Matrix Multiplication](https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf)
- Tunney (2024), [LLaMA Now Goes Faster on CPUs](https://justine.lol/matmul/)
- Big Iron (2026), [llama.cpp tuning for CPU-only homelab inference](https://www.bigiron.cc/guides/llama-cpp-tuning-for-cpu-only-homelab-inference)
- Learning (2026), [Why a 27B Model Runs at 5 tok/s on CPU: llama.cpp, vLLM, and GPUs](https://learn.biosrag.com/2026/09/28/llamacpp-vllm)
