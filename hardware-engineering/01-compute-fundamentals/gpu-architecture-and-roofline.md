# GPU architecture and the roofline model

## In one sentence

A GPU can do arithmetic far faster than it can fetch data from its main memory, so the speed of an LLM is often set by how many bytes must be moved, not by how much maths must be done.

## Why it matters

- It explains why generating one token at a time is slow even on a very powerful GPU.
- It is the reason behind most inference optimisations: [KV caching](../02-inference-optimisation/kv-caching.md), [batching](../02-inference-optimisation/batching-and-paged-attention.md), [quantisation](../02-inference-optimisation/quantisation.md) and [FlashAttention](../02-inference-optimisation/flash-attention.md).
- It gives a quick way to estimate performance on paper before running anything.

## Part 1: what is inside a GPU

The figures below are from [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/), for the NVIDIA H100.

### Compute units

| Unit | What it is | H100 |
|---|---|---|
| Streaming multiprocessor (SM) | An independent processing unit. The GPU is a grid of these. | 132 |
| CUDA core | A simple general-purpose arithmetic unit | 32 per SM subpartition, 16,896 in total |
| Tensor core | A specialised unit that only does small matrix multiplications, very fast | 4 per SM |
| Warp | A group of 32 threads that run the same instruction together | Up to 64 resident per SM |

Tensor cores do nearly all the work for LLMs. The same source estimates H100 peak throughput at about $990 \times 10^{12}$ operations per second on tensor cores, against $66 \times 10^{12}$ on CUDA cores. Anything that is not a matrix multiplication runs on the slow path.

### Memory hierarchy

Memory comes in levels. The closer to the compute units, the faster and smaller it is.

| Level | H100 size | Speed | Role |
|---|---|---|---|
| Registers | 256 kB per SM | Fastest | Values being computed right now |
| Shared memory (SMEM, L1) | 256 kB per SM | Very fast | Scratch space shared by the threads of one block |
| L2 cache | 50 MB for the whole chip | About 5.5 TB/s | Recently used data, shared by all SMs |
| High-bandwidth memory (HBM) | 80 GB | About 3.35 TB/s | Main GPU memory: weights, activations, KV cache |

The newer B200 has 148 SMs, 126 MB of L2, 192 GB of HBM and about 8 TB/s of HBM bandwidth.

![Diagram: a map of an H100. On the left, one SM enlarged: 4 tensor cores, 128 CUDA cores, 256 kB of registers and 256 kB of shared memory. In the middle, the chip with its grid of 132 SMs, joined to 50 MB of L2 cache at 5.5 TB/s. On the right, outside the chip, 80 GB of HBM, joined to the L2 cache by a narrower path of 3.35 TB/s](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/inside-the-gpu.svg)

Diagram: the memories are blue and the arithmetic units grey. The two solid paths are to scale: each is as thick as it is fast. The path from HBM (yellow) is the narrower one, and all the weights come through it. The boxes are not to scale: HBM holds 1,600 times as much as the L2 cache (my arithmetic). One step breaks the pattern: registers and shared memory are the same size. Source: [gpu_architecture_and_roofline_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/gpu_architecture_and_roofline_diagrams.py).

Key point: weights and caches live in HBM. To use them, bytes must travel from HBM to the compute units. That trip has a speed limit, the **memory bandwidth**.

## Part 2: the roofline model

The roofline model, as laid out in [All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/), compares two times for any operation:

$$T_{\text{math}} = \frac{\text{operations needed}}{\text{operations per second}}, \qquad T_{\text{comms}} = \frac{\text{bytes moved}}{\text{bytes per second}}$$

- If $T_{\text{math}}$ is larger, the operation is **compute-bound**. The arithmetic units are busy. This is the good case.
- If $T_{\text{comms}}$ is larger, the operation is **memory-bound** (bandwidth-bound). The arithmetic units sit idle waiting for data.

The actual time is at least the larger of the two.

### Arithmetic intensity

One number captures which regime an operation falls in:

$$\text{arithmetic intensity} = \frac{\text{operations}}{\text{bytes moved}}$$

Each chip has a critical value: peak operations per second divided by memory bandwidth. Above it, the chip is compute-bound. Below it, memory-bound.

| Chip | Peak ops/s | Memory bandwidth | Critical intensity |
|---|---|---|---|
| NVIDIA A100 | $312 \times 10^{12}$ | 1.5 TB/s | 208 ops per byte |
| NVIDIA H100 | $989 \times 10^{12}$ | 3.35 TB/s | about 295 ops per byte |

The A100 row is from [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/). The H100 figures are from [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/), and the same book's [inference chapter](https://jax-ml.github.io/scaling-book/inference/) quotes the resulting crossover as about 295 tokens.

### Two examples

**Dot product of two long vectors.** Every number is loaded, used once and discarded. Intensity is about 0.5 operations per byte. Hopelessly memory-bound.

**Matrix multiplication.** Multiply a batch of $B$ token vectors by a weight matrix. Each weight is loaded once but used $B$ times, once per token in the batch. Intensity is roughly $B$.

This is the central result. For the weight matrices in an LLM:

- **Small batch** (few tokens processed at once): memory-bound. Time is set by how fast the weights can be read.
- **Large batch** (hundreds of tokens at once): compute-bound. The hardware is fully used.

The crossover is a batch of a few hundred tokens: about 208 on an A100 by the figures above.

![Animation: a roofline plot for one H100, with a dot for a decode step climbing the memory slope to the knee as the batch size grows](../../visuals/gifs/hardware-engineering/01-compute-fundamentals/roofline-sliding-dot.gif)

Animation: the roofline of one H100, using the figures in the table above. Both axes are logarithmic. The sloped line is the limit set by memory bandwidth and the flat line is the limit set by peak arithmetic. They meet at the critical intensity, about 295 operations per byte. A decode step at batch 1 sits at the bottom of the slope and uses about 0.3% of the arithmetic. As the batch grows, each loaded weight is reused more and the dot climbs to the knee at a batch of 295. A 1,000-token prefill sits on the flat roof from the start. The picture takes intensity as equal to the batch size, which is the rough rule above. Source: [gpu_architecture_and_roofline.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/gpu_architecture_and_roofline.py).

## Part 3: what this means for LLMs

### Prompt processing is efficient, generation is not

| Phase | Tokens per forward pass | Regime |
|---|---|---|
| Prefill (reading the prompt) | The whole prompt at once | Compute-bound, once the prompt is a few hundred tokens |
| Decode (generating) | One per sequence | Memory-bound at small batch |

[Pope et al. (2022)](https://arxiv.org/pdf/2211.05102) describe the same split. In decode, each step must stream all the weights, plus the KV cache, from HBM to produce a single token per sequence.

### A back-of-envelope speed limit

How fast can one H100 generate with a 6.7-billion-parameter model at 16 bits per weight, for a single user?

1. Weight size: $6.7 \times 10^9 \times 2$ bytes $= 13.4$ GB.
2. Every decode step must read all of it once.
3. Time per step: $13.4 \text{ GB} / 3{,}350 \text{ GB/s} \approx 4$ ms.
4. Upper bound: about 250 tokens per second.

Note what did not appear in this estimate: the GPU's arithmetic speed. It is irrelevant here. This follows the method in [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/), and it ignores the KV cache and all overheads, so real figures are lower.

### How each optimisation attacks the limit

| Optimisation | What it changes |
|---|---|
| [Batching](../02-inference-optimisation/batching-and-paged-attention.md) | Reuses each loaded weight for many users, raising intensity |
| [Quantisation](../02-inference-optimisation/quantisation.md) | Fewer bytes per weight, so less to move |
| [Grouped-query attention](../../theory/02-architecture/self-attention.md) | Smaller KV cache, so less to move |
| [FlashAttention](../02-inference-optimisation/flash-attention.md) | Keeps attention intermediates in fast on-chip memory |
| [Swizzling](../03-gpu-kernels/swizzling.md) | Makes better use of shared memory and the L2 cache |

## Beyond one GPU

When a model spans several GPUs, a third limit appears: the links between them.

- Within a node, H100s connect by NVLink: 18 links of 25 GB/s each, so 450 GB/s per GPU in each direction.
- Between nodes, a reference design uses InfiniBand at 400 GB/s per 8-GPU node.

Both figures are from [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/). These links are several times slower than HBM, so communication between chips becomes its own bottleneck. This will be covered under training systems in the [plan](../../PLAN.md).

## Common confusions

- **More FLOPs per second does not automatically mean more tokens per second.** For single-stream decoding, memory bandwidth matters more.
- **GPU memory size and memory bandwidth are different things.** Size decides whether the model fits. Bandwidth decides how fast it runs once it does.
- **"Memory-bound" does not mean "out of memory".** It means waiting on data movement.

## Related concepts

- [KV caching](../02-inference-optimisation/kv-caching.md)
- [Batching and PagedAttention](../02-inference-optimisation/batching-and-paged-attention.md)
- [Quantisation](../02-inference-optimisation/quantisation.md)
- [Swizzling](../03-gpu-kernels/swizzling.md)
- [CUDA execution model](../03-gpu-kernels/cuda-execution-model.md): how a program is mapped onto SMs, warps and threads.
- [Tiling for matrix multiplication](../03-gpu-kernels/tiling-for-matrix-multiplication.md): raising arithmetic intensity inside a kernel.
- [Number formats](number-formats.md): how many bytes each number takes.
- [Speculative decoding](../02-inference-optimisation/speculative-decoding.md): using compute that sits idle when memory-bound.
- [Interconnects](interconnects.md): the links between GPUs and between servers.
- [Cluster networking](../06-hardware-landscape/cluster-networking.md): how those links are arranged across a data centre.
- [Matrix multiplication on accelerators](matrix-multiplication-on-accelerators.md): the operation the hardware is built around.
- [Other accelerators](other-accelerators.md): the same roofline questions asked of other chips.
- [Memory technology](memory-technology.md): what HBM is and what the alternatives are.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): the roofline applied to a whole model.
- [Profiling and utilisation](../03-gpu-kernels/profiling-and-utilisation.md): measuring where a real workload sits.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): how memory, bandwidth and arithmetic changed from the A100 to Rubin.
- [Memory roadmap](../06-hardware-landscape/memory-roadmap.md): how fast memory bandwidth is growing.

## Sources

- [How to Think About GPUs, How to Scale Your Model](https://jax-ml.github.io/scaling-book/gpus/)
- [All About Rooflines, How to Scale Your Model](https://jax-ml.github.io/scaling-book/roofline/)
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) (kipply, 2022)
- [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102) (Pope et al., 2022)
