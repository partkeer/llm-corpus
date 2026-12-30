# Other accelerators

## In one sentence

Beyond NVIDIA GPUs, language models run on cloud providers' own chips, on inference chips that keep weights in on-chip memory, and on the processors in laptops and phones, and each kind makes a different trade between arithmetic, memory capacity, memory speed and software support.

Figures are as published by December 2026. Most are vendors' own.

## Why it matters

- A large and growing share of AI computation runs on chips that are not NVIDIA GPUs. Google's models are trained and served on its own TPUs.
- The fastest text generation available comes from specialised inference chips, not GPUs.
- Comparing chips needs a small set of questions that apply to all of them. Headline numbers mislead.
- Hardware choice constrains software. A kernel or a serving engine written for one chip does not run on another.

## The questions to ask of any chip

| Question | Why it matters |
|---|---|
| How much memory, of what kind? | Decides which models fit. See [memory technology](memory-technology.md) |
| How fast can that memory be read? | Sets generation speed at small batch |
| How much arithmetic, in which number format? | Sets prompt-processing and training speed |
| How do chips connect? | Decides how well many chips act as one. See [interconnects](interconnects.md) |
| What software runs on it? | Decides whether you can use it at all |
| How much power, and at what price? | Decides the cost per token |

The rest of this note applies these to four families.

## Family 1: GPUs from other vendors

A GPU is a general-purpose parallel processor with matrix units added. AMD's Instinct line is the main alternative to NVIDIA's.

- The current MI400 series is sold both as individual GPUs and as a complete rack, Helios, that combines 72 GPUs with AMD's processors and networking ([AMD](https://www.amd.com/en/products/accelerators/instinct.html), read December 2026).
- AMD's pitch is memory: it states 50% more memory capacity than NVIDIA's Vera Rubin GPU.

The design is close enough to NVIDIA's that the same ideas apply: tiled matrix kernels, HBM, rack-scale systems. The difference is software. NVIDIA's CUDA ecosystem is older and deeper, while AMD's equivalent is ROCm.

## Family 2: cloud providers' own chips

An **ASIC** (application-specific integrated circuit) is a chip designed for one job. The large cloud companies each design accelerators for their own datacentres.

| Chip | Company | Memory | Bandwidth | Peak arithmetic | Notes |
|---|---|---|---|---|---|
| TPU 8t | Google | 216 GB HBM | 6.5 TB/s | 12.6 PFLOPS at 4 bits | Training |
| TPU 8i | Google | 288 GB HBM | 8.6 TB/s | 10.1 PFLOPS at 4 bits | Inference |
| Trainium3 | Amazon | 144 GB HBM | 4.9 TB/s | 2.5 PFLOPS at 8 bits | |
| Maia 200 | Microsoft | 216 GB HBM | 7 TB/s | Over 5 PFLOPS at 8 bits | Inference; 750 W |
| MTIA 400 | Meta | 288 GB HBM | 9.2 TB/s (the survey prints "Tbps") | 6 PFLOPS at 8 bits | 1,200 W |

PFLOPS means $10^{15}$ operations per second. Sources: [Google](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive), [Amazon](https://aws.amazon.com/ai/machine-learning/trainium/), [Microsoft](https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/) and, for Meta, a [Tom's Hardware survey](https://www.tomshardware.com/tech-industry/semiconductors/custom-ai-asics-examined-from-broadcom-to-mtia).

### The TPU as the worked example

Google's Tensor Processing Unit is the oldest of these.

- The first TPU went into Google's datacentres in 2015, for inference only. Its core was a matrix unit of 65,536 8-bit multiply-accumulate cells. Google reported it 15 to 30 times faster than the CPUs and GPUs of the time, with far better performance per watt ([Jouppi et al., 2017](https://arxiv.org/abs/1704.04760)).
- The eighth generation, announced in April 2026, comes as two different chips: the 8t for training and the 8i for inference.

The split shows what each job needs.

| | TPU 8t (training) | TPU 8i (inference) |
|---|---|---|
| HBM | 216 GB | 288 GB |
| HBM bandwidth | 6,528 GB/s | 8,601 GB/s |
| On-chip SRAM | 128 MB | 384 MB |
| Peak arithmetic | 12.6 PFLOPS | 10.1 PFLOPS |
| Network layout | 3D torus, 9,600 chips per pod | "Boardfly", up to 1,024 chips, at most seven hops |

The inference chip gives up some arithmetic for more memory, faster memory and three times the on-chip SRAM, which Google says lets more of the KV cache stay on the chip during long-context generation. Its network is laid out for low latency between any two chips. The training chip favours raw arithmetic and scale.

This is the roofline argument made in silicon: training is limited by arithmetic, generation by memory.

### Why companies build their own

- **Cost.** No supplier's margin. Microsoft claims 30% better performance per dollar for Maia 200 than the newest hardware otherwise in its fleet.
- **Supply.** Less dependence on one vendor's allocation.
- **Fit.** The chip, the network and the cooling are designed together for the company's own workloads.

### The costs

- **Software.** Each chip needs its own compilers and kernels. Google's stack compiles through XLA, with JAX as the main front end and native PyTorch support in preview. Kernels written for CUDA do not carry over.
- **Access.** These chips are available only by renting from their owner.
- **Design risk.** A chip takes years to design, and model architectures change in the meantime.

Few of these companies design the chips entirely alone. The Tom's Hardware survey describes Broadcom as the dominant design partner for custom AI chips, with one chip maker, TSMC, manufacturing for all of them.

## Family 3: inference chips with on-chip memory

A GPU keeps weights in HBM, beside the processor. A different approach keeps them in SRAM on the processor itself.

Since generation is limited by how fast weights are read, moving them onto the chip removes the limit. The price is capacity, because SRAM takes far more area per bit.

### Wafer-scale: Cerebras

Chips are normally cut from a silicon wafer by the hundred. Cerebras uses the **whole wafer** as one chip.

- 46,225 mm² and 4 trillion transistors, with 900,000 cores ([Cerebras](https://www.cerebras.ai/chip), read December 2026). Cerebras puts that at 19 times the transistors of NVIDIA's largest GPU.
- 44 GB of on-chip SRAM, with a vendor-reported memory bandwidth of 21 PB/s, thousands of times that of HBM ([Ali et al., 2026](https://ar5iv.labs.arxiv.org/html/2610.07094)).
- Defects are inevitable on an area that size. The design has spare cores and routes around faulty ones.
- Models too large for the on-chip memory stream from a separate external memory unit.

The same survey paper records a vendor-reported 2,100 tokens per second for a 70-billion-parameter model, many times what a GPU delivers to a single user.

### Deterministic scheduling: Groq

Groq's Language Processing Unit takes a second idea further: **no run-time decisions**.

- The compiler works out in advance exactly when every piece of data moves, down to the clock cycle ([Groq, 2025](https://groq.com/blog/the-groq-lpu-explained)).
- The chip does without the caches and prefetchers that make timing on CPUs and GPUs vary, so a program runs the same way every time.
- Weights live in on-chip SRAM: only about 230 MB per chip in the first generation, at over 80 TB/s.
- A large model therefore spans hundreds of chips, which the design links directly.

In late 2025 NVIDIA took a non-exclusive licence to this architecture, and its 2026 platform includes a rack of 256 such processors that works alongside its GPUs ([NVIDIA, 2026](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)).

### Tiered memory: SambaNova

SambaNova's chips use three levels of memory together: SRAM for what is in use, HBM for the running model, and a large pool of ordinary DRAM for capacity ([SambaNova, 2024](https://sambanova.ai/blog/sn40l-chip-best-inference-solution)). The DRAM tier can hold hundreds of models on one machine and switch between them quickly.

### Splitting the work

A 2026 development ties the families together. Prompt processing is arithmetic-heavy and suits GPUs. Generation is memory-bound and suits SRAM chips. Several vendors now run the two phases on different hardware:

- NVIDIA describes its GPUs and LPUs jointly computing each layer for every generated token.
- A [news report](https://news.sulat.com/2026/11/22/inference-chip-wars/) from November 2026 describes Cerebras pairing its wafer systems with GPUs that read the prompt, and similar pairings from SambaNova and d-Matrix. I have not verified its details against the companies' own statements.

This is the hardware version of [disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md). The detailed comparison is in [inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md).

## Family 4: laptops, desktops and phones

### Apple silicon

Apple's chips put CPU cores, a GPU and a neural accelerator on one chip with one pool of **unified memory**.

- The M5 Max offers up to 128 GB at 614 GB/s. The M5 Ultra offers up to 512 GB at 1.2 TB/s ([Apple, 2026](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)).
- Because the memory is shared, the GPU can use nearly all of it. A discrete consumer graphics card has far less.
- Apple's [MLX](https://github.com/ml-explore/mlx) framework is built on this: arrays live in shared memory, so nothing is copied between CPU and GPU.

The profile is large capacity at moderate speed. Very large models load, then generate slowly: the code below puts the ceiling for a 40 GB model at about 15 tokens per second on the M5 Max (my arithmetic).

### NPUs

A **neural processing unit** is a small, low-power accelerator built into a laptop or phone chip.

- Microsoft's requirement for its AI PC features is an NPU capable of at least 40 trillion operations per second ([Microsoft](https://learn.microsoft.com/en-us/windows/ai/npu-devices/), read December 2026).
- Many NPUs support only low-bit integer arithmetic, so models must be quantised to run on them.
- Their strength is efficiency: running small models continuously without draining a battery.

For LLMs their role is limited by memory bandwidth, like everything else on the device. See [on-device inference](../05-serving-systems/on-device-inference.md).

## Comparing them in code

```python
import math
# Published per-chip figures (see the Sources section). Compute is quoted in different
# number formats by different vendors, so compare the columns loosely.
chips = [
    # name, class, memory kind, capacity GB, bandwidth TB/s, peak compute PFLOPS, format
    ("NVIDIA H100",        "GPU",          "HBM",  80,    3.35,    0.99,  "FP16"),
    ("Google TPU 8i",      "Cloud ASIC",   "HBM",  288,   8.601,   10.1,  "FP4"),
    ("AWS Trainium3",      "Cloud ASIC",   "HBM",  144,   4.9,     2.517, "FP8"),
    ("Microsoft Maia 200", "Cloud ASIC",   "HBM",  216,   7.0,     5.0,   "FP8"),
    ("Cerebras WSE-3",     "Wafer-scale",  "SRAM", 44,    21_000,  125,   "FP16 sparse"),
    ("Groq LPU v1",        "SRAM chip",    "SRAM", 0.23,  80,      None,  "-"),
    ("Apple M5 Max",       "Laptop SoC",   "LPDDR", 128,  0.614,   None,  "-"),
]
MODEL_GB = 40                                    # e.g. 70 billion parameters at about 4.5 bits

print(f"{'chip':<20} {'memory':<6} {'GB':>6} {'TB/s':>8} {'ops/byte':>9} "
      f"{'chips to hold 40 GB':>20} {'full read (ms)':>15}")
for name, _, kind, gb, tbs, pflops, fmt in chips:
    ridge = f"{pflops * 1e15 / (tbs * 1e12):,.0f}" if pflops else "n/a"
    n_chips = math.ceil(MODEL_GB / gb)
    read_ms = MODEL_GB / n_chips / (tbs * 1000) * 1000   # each chip reads its share in parallel
    print(f"{name:<20} {kind:<6} {gb:>6} {tbs:>8,} {ridge:>9} {n_chips:>20} {read_ms:>15.3f}")
```

Output:

```text
chip                 memory     GB     TB/s  ops/byte  chips to hold 40 GB  full read (ms)
NVIDIA H100          HBM        80     3.35       296                    1          11.940
Google TPU 8i        HBM       288    8.601     1,174                    1           4.651
AWS Trainium3        HBM       144      4.9       514                    1           8.163
Microsoft Maia 200   HBM       216      7.0       714                    1           5.714
Cerebras WSE-3       SRAM       44   21,000         6                    1           0.002
Groq LPU v1          SRAM     0.23       80       n/a                  174           0.003
Apple M5 Max         LPDDR     128    0.614       n/a                    1          65.147
```

Walking through it:

1. Each row holds published figures for one chip: memory kind, capacity, bandwidth and peak arithmetic.
2. `ops/byte` is peak arithmetic divided by memory bandwidth. It is the batch size, roughly speaking, at which arithmetic becomes the limit instead of memory. See [the roofline model](gpu-architecture-and-roofline.md).
3. The cloud chips sit at 500 to 1,200. They have a great deal of arithmetic per byte of bandwidth, partly because their arithmetic is quoted for small 4-bit and 8-bit formats.
4. The wafer-scale chip is at 6. Its memory is so fast that arithmetic is the limit even for a single sequence. Its arithmetic figure is the survey paper's, quoted for sparse 16-bit work.
5. `chips to hold 40 GB` divides a 40 GB model by per-chip capacity. Every chip holds it alone except the SRAM chip with 0.23 GB, which needs 174.
6. `full read` is the time for those chips to read all the weights once, each reading its share. It is the memory-imposed floor on the time per token for one sequence.
7. On HBM-based chips that floor is 5 to 12 ms. On the laptop chip it is 65 ms. On SRAM chips it is microseconds.

This uses headline figures in mixed formats. It shows the shape of the differences, not a ranking.

![Diagram: seven chips placed by memory per chip and by how fast it can be read, both on logarithmic scales. Four HBM chips sit close together, from 80 to 288 GB and 3 to 9 TB/s. The Cerebras wafer has 44 GB but reads it at 21,000 TB/s. The Groq chip has only 0.23 GB, at 80 TB/s. The Apple laptop chip has 128 GB at 0.6 TB/s. A line at 40 GB separates the Groq chip from the other six](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/capacity-and-bandwidth.svg)

Diagram: the same seven chips by the size and the speed of their memory. The four HBM chips (blue) form one small group, and the other designs lie far from it. A 40 GB model (yellow) fits on any one chip to the right of the line, but has to be spread over 174 of Groq's. One mark up is a factor of 100, one mark across a factor of 10. Source: [other_accelerators_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/other_accelerators_diagrams.py).

## Trade-offs

| Family | Strength | Weakness |
|---|---|---|
| NVIDIA GPUs | Deepest software; runs everything; available everywhere | Price; supply |
| Other GPUs | Similar design; more memory per chip | Less mature software |
| Cloud ASICs | Cost and efficiency for their owner's workloads | Rent-only; own software stack |
| Wafer-scale and SRAM chips | Fastest generation per user | Small on-chip memory; less suited to training and large batches |
| Tiered-memory dataflow chips | Many models on one machine | Niche software |
| Apple silicon | Large memory in a personal machine | Moderate bandwidth and arithmetic |
| NPUs | Very low power | Small models, integer formats |

## Common confusions

- **"A TPU is Google's GPU."** It is a chip designed only for neural-network arithmetic, with its own network layout and software.
- **"More operations per second means faster text generation."** Generation at small batch follows memory bandwidth.
- **"Peak figures are comparable across vendors."** They are quoted in different number formats, 4-bit, 8-bit or 16-bit.
- **"SRAM chips are faster because they compute faster."** They are faster because weights are read from on-chip memory.
- **"Specialised inference chips will replace GPUs."** In 2026 they are being paired with GPUs, each doing the phase it suits.
- **"A laptop with 128 GB of unified memory matches a datacentre GPU."** It holds more than an 80 GB GPU and reads it about five times more slowly.
- **"An NPU makes a laptop run large language models."** It makes small quantised models efficient.

## Related concepts

- [GPU architecture and the roofline model](gpu-architecture-and-roofline.md): the baseline and the framework.
- [Memory technology](memory-technology.md): HBM, SRAM and LPDDR compared.
- [Matrix multiplication on accelerators](matrix-multiplication-on-accelerators.md): the workload all of them target.
- [CPU inference](cpu-inference.md): the fallback.
- [Interconnects](interconnects.md): how many chips become one system.
- [Number formats](number-formats.md): why peak figures are quoted per format.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): splitting phases across hardware.
- [Inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md): the SRAM and wafer-scale designs in detail.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): the incumbent's roadmap.

## Sources

- Jouppi et al. (2017), [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760)
- Gupta and Mugazambi, Google (2026), [Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)
- Amazon Web Services, [AWS Trainium](https://aws.amazon.com/ai/machine-learning/trainium/) (read December 2026)
- Guthrie, Microsoft (2026), [Maia 200: The AI accelerator built for inference](https://blogs.microsoft.com/blog/2026/01/26/maia-200-the-ai-accelerator-built-for-inference/)
- James, Tom's Hardware (2026), [The custom AI ASIC state of play (May 2026)](https://www.tomshardware.com/tech-industry/semiconductors/custom-ai-asics-examined-from-broadcom-to-mtia)
- AMD, [AMD Instinct GPUs and AMD Helios Solutions](https://www.amd.com/en/products/accelerators/instinct.html) (read December 2026)
- Cerebras, [Wafer-Scale AI Chip](https://www.cerebras.ai/chip) (read December 2026)
- Groq (2025), [What is a Language Processing Unit?](https://groq.com/blog/the-groq-lpu-explained)
- NVIDIA (2026), [NVIDIA Vera Rubin Opens Agentic AI Frontier](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)
- Gottscho and Prabhakar, SambaNova (2024), [Why SambaNova's SN40L Chip Is the Best for Inference](https://sambanova.ai/blog/sn40l-chip-best-inference-solution)
- Ali, Siddiqui and Zahid (2026), [Evaluating Inference Compute for Generative AI: A Framework for Enterprise Workloads](https://ar5iv.labs.arxiv.org/html/2610.07094)
- Caparas (2026), [Nvidia, Cerebras, SambaNova and d-Matrix all split inference between two kinds of chip](https://news.sulat.com/2026/11/22/inference-chip-wars/)
- Apple (2026), [Apple introduces new Mac Studio with M5 Max and M5 Ultra](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)
- Apple, [MLX: An array framework for Apple silicon](https://github.com/ml-explore/mlx)
- Microsoft, [Develop AI applications for Copilot+ PCs](https://learn.microsoft.com/en-us/windows/ai/npu-devices/) (read December 2026)
