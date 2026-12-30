# NVIDIA GPU generations

Status: this is a landscape note, written as of December 2026. Figures are NVIDIA's published specifications unless stated otherwise. Roadmap items are plans, not products.

## In one sentence

Each NVIDIA datacentre GPU generation since 2020 (Ampere, Hopper, Blackwell, Rubin) has added more and faster memory, a narrower number format that multiplies arithmetic speed, and a faster link between GPUs, while the unit being designed has grown from a single chip to a liquid-cooled rack.

## Why it matters

- **Most LLMs are trained and served on these chips.** Papers, benchmarks and prices are quoted in terms of "an A100" or "an H100". Knowing what each is makes those numbers readable.
- **Each generation changes what software should do.** New number formats, new kernel instructions and bigger memory all change which optimisations pay off.
- **The spec sheets need care.** Headline figures mix sparse and dense arithmetic, per-GPU and per-rack totals, and measured and projected results.
- **The roadmap shapes planning.** Datacentres are built years ahead around the power and cooling needs of chips that do not yet exist.

## The generations at a glance

| | A100 | H100 | H200 | B200 | B300 | Rubin |
|---|---|---|---|---|---|---|
| Architecture | Ampere | Hopper | Hopper | Blackwell | Blackwell Ultra | Rubin |
| Announced | 2020 | 2022 | 2023 | 2024 | 2025 | 2026 |
| Transistors | | 80 billion | | 208 billion | | 336 billion |
| Memory | 80 GB HBM2e | 80 GB HBM3 | 141 GB HBM3e | 180 to 186 GB HBM3e | Up to 288 GB HBM3e | Up to 288 GB HBM4 |
| Memory bandwidth | 2 TB/s | Over 3 TB/s | 4.8 TB/s | 7.7 to 8 TB/s | | Up to 22 TB/s |
| New tensor-core format | TF32, BF16 | FP8 | | FP4, FP6 | | |
| Peak dense compute | 0.31 PFLOPS (FP16) | 2 PFLOPS (FP8) | Same as H100 | 9 to 10 PFLOPS (FP4) | 1.5 times B200 | 35 PFLOPS (FP4) |
| NVLink per GPU | 600 GB/s | 900 GB/s | 900 GB/s | 1.8 TB/s | 1.8 TB/s | 3.6 TB/s |
| Maximum power | 400 W | 700 W | 700 W | 1,000 to 1,200 W | 1,100 W (HGX) | About 1,800 W |

PFLOPS means $10^{15}$ floating-point operations per second. NVLink figures are bidirectional totals.

Sources for each column are given in the sections that follow. Blank cells are figures I did not find in the documents read.

## Ampere: the A100 (2020)

The chip on which the first wave of large language models was trained.

What it added, from the [A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf):

- **TF32 and BF16 on tensor cores.** Two formats that let 32-bit code and mixed-precision training use the fast matrix hardware (see [Number formats](../01-compute-fundamentals/number-formats.md) and [Mixed-precision training](../04-training-systems/mixed-precision-training.md)).
- **80 GB of HBM2e at 2 TB/s** in its later version, double the original 40 GB.
- **Multi-Instance GPU (MIG).** One GPU can be split into up to seven hardware-isolated slices (see [Multi-tenant serving](../05-serving-systems/multi-tenant-serving.md)).
- **NVLink at 600 GB/s**, twice the previous generation.
- **312 TFLOPS** of 16-bit tensor arithmetic, which NVIDIA put at 20 times the previous Volta generation.

## Hopper: the H100 and H200 (2022 to 2023)

The reference chip throughout this corpus.

What it added, from NVIDIA's [Hopper architecture post](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) (2022):

- **FP8 on tensor cores.** Eight-bit floating point, at twice the rate of 16-bit on the same hardware.
- **A "Transformer Engine".** Software plus hardware support that chooses between 8- and 16-bit arithmetic layer by layer.
- **HBM3**: 80 GB at over 3 TB/s, described as nearly double the previous bandwidth.
- **New kernel-level features.** The Tensor Memory Accelerator (TMA) for bulk data movement, and thread block clusters. These are what [Asynchronous data movement](../03-gpu-kernels/asynchronous-data-movement.md) and [Tensor core instructions](../03-gpu-kernels/tensor-core-instructions.md) describe.
- **NVLink at 900 GB/s**, and an NVLink switch joining up to 256 GPUs.
- **Confidential computing**, and a second-generation MIG.
- 80 billion transistors on a customised TSMC process called 4N, on a die of 814 mm².

NVIDIA's own launch claim was up to 9 times faster training and up to 30 times faster inference on large language models than the A100. Those are preliminary vendor figures for whole clusters, not per-chip ratios.

The **H200** is the same architecture with better memory: 141 GB of HBM3e at 4.8 TB/s ([NVIDIA H200 page](https://www.nvidia.com/en-gb/data-center/h200/), read December 2026). Its arithmetic is unchanged. Because generation is limited by memory bandwidth, that change alone raises the ceiling on decode speed by about 1.4 times (my arithmetic).

## Blackwell: the B200 and B300 (2024 to 2025)

What it added, from the [Blackwell technical brief](https://dam-cdn.nvd.orangelogic.com/AssetLink/gl2l4l4812s5fw0p614s6i8bv6mi3vx5.pdf) and [datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/01dyp27s6aj4e0483cs5goo15354m438.pdf):

- **Two dies in one package.** Each die is as large as manufacturing allows. A 10 TB/s link joins them so that software sees one GPU. Total: 208 billion transistors.
- **FP4 and FP6.** Four-bit floating point on tensor cores, enabled by a second-generation Transformer Engine that scales small blocks of each tensor separately ("micro-tensor scaling").
- **Memory**: 180 to 186 GB of HBM3e at 7.7 to 8 TB/s, depending on the system.
- **NVLink at 1.8 TB/s** per GPU: 900 GB/s in each direction.
- **Power**: up to 1,000 W in HGX B200 servers and 1,200 W in the liquid-cooled GB200 systems.
- **The rack as a product.** The GB200 NVL72 joins 72 GPUs and 36 Grace CPUs in one liquid-cooled rack with 130 TB/s of NVLink bandwidth (see [Cluster networking](cluster-networking.md)).

An independent study, [Jarmusch and Chandrasekaran (2025)](https://arxiv.org/pdf/2512.02189), measured what changed inside:

- **A new tensor-core instruction.** `tcgen05.mma` is issued by a single thread, replacing the instruction that a whole warp had to issue together.
- **Tensor memory (TMEM).** A dedicated 256 KB of on-chip memory in each SM, used for tensor-core operands.
- **Measured against the H200**: 1.55 times the throughput when training a 1.3-billion-parameter GPT model.
- **Measured bandwidth.** A standard memory benchmark reached about 4.14 TB/s, 52% of the 8 TB/s peak. Nominal bandwidth is a ceiling.

**Blackwell Ultra** (the B300, and the GB300 rack) is the mid-cycle update, per NVIDIA's [2025 post](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-for-the-era-of-ai-reasoning/):

- Up to 288 GB of HBM3e per GPU.
- 1.5 times the tensor-core arithmetic of Blackwell.
- New instructions that double the speed of attention-layer computation.

## Rubin (2026)

NVIDIA announced at its 2026 conference that the seven chips of the Vera Rubin platform were in full production, with products from partners due from the second half of 2026 ([NVIDIA, 2026](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)).

What it added, from NVIDIA's [platform post](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/) and [datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/56p68o47y6f1yucpubl0ump1c0aif422.pdf):

- **HBM4.** Up to 288 GB per GPU with aggregate bandwidth of up to 22 TB/s. The datasheet's rack totals (20.7 TB and 1,400 TB/s over 72 GPUs) work out at about 19.4 TB/s each (my arithmetic).
- **336 billion transistors**, still as two compute dies, with 224 SMs.
- **A third-generation Transformer Engine** with hardware "adaptive compression" for 4-bit arithmetic. NVIDIA lists 50 PFLOPS for 4-bit inference with it, and 35 PFLOPS dense (listed for training), against 10 for Blackwell.
- **Faster softmax**, the operation at the heart of attention.
- **NVLink 6 at 3.6 TB/s** per GPU, double the previous generation.
- **A new CPU, Vera**, with 88 NVIDIA-designed cores.
- **Power**: a datasheet footnote assumes 1,800 W per GPU. The 72-GPU rack is listed at 187 to 227 kW depending on configuration (see [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md)).

NVIDIA's headline claims are one-tenth the cost per token and one-quarter the GPUs to train a given model, against Blackwell. The datasheet marks these as projected and subject to change, for specific models and settings.

The platform also pairs GPUs with a different kind of chip for generation: racks of Groq-designed processors that keep weights in on-chip memory. That is covered in [Inference-specialised chips](inference-specialised-chips.md).

## What the pattern shows

![Diagram: five lines on a logarithmic scale from the A100 in 2020 to Rubin in 2026. Compute in the narrowest format ends at 112.2 times, 16-bit compute at 12.8, memory bandwidth at 9.7, power at 4.5 and memory size at 3.6](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/six-years-of-growth.svg)

Diagram: each quantity for one GPU, divided by its value for the A100. Compute in the narrowest format each chip supports (yellow) pulls far ahead of memory, because the format shrank from 16 bits to 8 and then 4. At a fixed 16 bits, compute grew only a little faster than memory bandwidth. All are published peaks, and equal steps up the axis multiply by the same amount. Source: [nvidia_gpu_generations_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/nvidia_gpu_generations_diagrams.py).

### Arithmetic grew through narrower numbers

| Generation | Narrowest tensor-core format | Dense peak in that format |
|---|---|---|
| Ampere | 16-bit | 0.31 PFLOPS |
| Hopper | 8-bit | 2 PFLOPS |
| Blackwell | 4-bit | 10 PFLOPS |
| Rubin | 4-bit | 35 PFLOPS |

From A100 to Rubin, 16-bit arithmetic grew about 13 times. Arithmetic in the narrowest format grew over 100 times. Most of the headline gain came from doing sums on smaller numbers.

This only helps a model that tolerates those formats, which is why [quantisation](../02-inference-optimisation/quantisation.md) research and hardware roadmaps move together.

### Memory bandwidth grew more slowly, then jumped

Bandwidth went from 2 to 8 TB/s over three generations, then to about 20 with HBM4. Since generating a token means reading the weights, this number, not PFLOPS, sets the speed one user sees (see [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md)).

### Power per chip more than quadrupled

400 W to about 1,800 W. The 72-GPU racks are liquid-cooled and draw from about 120 kW (GB200) to over 200 kW (Vera Rubin).

### The product became the rack

| Year | Unit sold | GPUs joined by NVLink |
|---|---|---|
| 2020 to 2023 | Typically a server with 8 GPUs | 8 |
| 2024 | GB200 NVL72 rack | 72 |
| 2026 | Vera Rubin NVL72 rack | 72, at twice the link speed |
| 2027, planned | Kyber NVL144 rack | 144 |

A rack of 72 GPUs on one fast network behaves, for [multi-GPU inference](../05-serving-systems/multi-gpu-inference.md) and [training](../04-training-systems/tensor-pipeline-and-expert-parallelism.md), like one very large machine.

![Diagram: the front of a GB200 NVL72 rack from top to bottom, with 10 compute trays above and 8 below 9 NVLink switch trays, between power shelves. One compute tray is opened to show 4 GPUs, 2 CPUs and 4 network cards, with a link from each GPU to every switch tray](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/rack-scale-unit.svg)

Diagram: the 2024 row of the table, seen from the front. The 72 GPUs (blue) sit in 18 compute trays, one of them opened on the right. Each GPU is joined to all nine switch trays (yellow), so any GPU reaches any other through a single switch. The Vera Rubin rack keeps this layout. [Cluster networking](cluster-networking.md#the-rack-as-the-scale-up-unit) covers both racks and the links between them. Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

### The cadence is now yearly

Reporting on NVIDIA's 2026 roadmap describes a new GPU architecture every year, and now a new generation of its on-chip-memory inference processor each year as well ([Data Center Dynamics, 2026](https://www.datacenterdynamics.com/en/news/nvidia-updates-data-center-product-roadmap-following-lpu-launch-at-gtc-2026/)).

## The roadmap (plans, not products)

As reported by [Data Center Dynamics](https://www.datacenterdynamics.com/en/news/nvidia-updates-data-center-product-roadmap-following-lpu-launch-at-gtc-2026/) and [Tom's Hardware](https://www.tomshardware.com/pc-components/gpus/nvidia-updates-data-center-roadmap-with-rosa-cpu-and-stacked-feynman-gpus-optical-nvlink-groq-lpus-with-nvfp4-and-nvlink-also-on-deck) in 2026:

| When | Name | What is planned |
|---|---|---|
| Second half of 2027 | Rubin Ultra | Four compute chiplets in one package; 1 TB of HBM4E memory |
| 2027 | Kyber NVL144 rack | 144 Rubin Ultra packages on an NVLink 7 switch; at least 4 times the performance of the Blackwell 72-GPU rack |
| 2028 | Feynman | Stacked dies; custom high-bandwidth memory; NVLink switches with optics built into the package; a new CPU called Rosa |

Three things to note:

- **Memory is the headline.** 1 TB per package is over three times Rubin's 288 GB. See [Memory roadmap](memory-roadmap.md) for HBM4E and custom memory.
- **Optics arrive in the scale-up network.** NVLink inside a rack has used copper. Tom's Hardware reports that optical links would let one NVLink domain grow to 576 GPU packages or more.
- **Plans change.** An earlier preview from 2025 gave Rubin about 13 TB/s of memory bandwidth ([Tom's Hardware, 2025](https://www.tomshardware.com/pc-components/gpus/nvidias-vera-rubin-platform-in-depth-inside-nvidias-most-complex-ai-and-hpc-platform-to-date)); the shipping documents say up to 22. Treat roadmap figures as targets.

## Reading a spec sheet

Five checks:

1. **Sparse or dense?** Tensor-core figures are often quoted "with sparsity", which doubles them. The Blackwell datasheet's 20 PFLOPS for FP4 is sparse; dense is 10. Use dense unless the model's weights are actually pruned in the required pattern (see [Pruning and sparsity](../02-inference-optimisation/pruning-and-sparsity.md)).
2. **Which format?** 35 PFLOPS at 4 bits and 4 PFLOPS at 16 bits describe the same Rubin GPU.
3. **Per GPU or per rack?** A rack figure is 72 times a GPU figure.
4. **One direction or both?** NVLink's 1.8 TB/s is 900 GB/s each way.
5. **Measured or projected?** Launch documents are projections. Independent measurements, such as the 52% bandwidth result above, come later and can be lower.

## A worked example

The code takes NVIDIA's published per-GPU figures and derives three things: the ceiling on decode speed for one user, the point where a batch stops being memory-bound, and the growth of each quantity over six years.

```python
# Six years of NVIDIA datacentre GPUs, from the vendor's published per-GPU figures.
# Compute is "dense" peak tensor-core throughput. All inputs are NVIDIA's own numbers.
GENS = [
    # name, year announced, memory GB, bandwidth TB/s, FP16 PFLOPS, narrowest format, its PFLOPS, watts
    ("A100 80GB", 2020, 80, 2.0, 0.312, "FP16", 0.312, 400),
    ("H100", 2022, 80, 3.35, 0.99, "FP8", 1.98, 700),
    ("H200", 2023, 141, 4.8, 0.99, "FP8", 1.98, 700),
    ("B200 (GB200)", 2024, 186, 8.0, 2.5, "FP4", 10.0, 1200),
    ("Rubin", 2026, 288, 19.4, 4.0, "FP4", 35.0, 1800),
]
BYTES = {"FP16": 2, "FP8": 1, "FP4": 0.5}
MODEL = 8.03e9                                   # parameters, Llama 3.1 8B

print("1. What one user gets: decode ceiling for an 8B model in FP16 (weights read once per token)")
print(f"{'GPU':<14}{'year':>5}{'GB':>5}{'TB/s':>6}{'tok/s':>7}{'GB/s per W':>12}")
for name, year, mem, bw, fp16, fmt, best, watts in GENS:
    print(f"{name:<14}{year:>5}{mem:>5}{bw:>6.2f}{bw * 1e12 / (MODEL * 2):>7.0f}{bw * 1e3 / watts:>12.1f}")

print("\n2. Where memory-bound turns compute-bound: tokens in flight per step")
print(f"{'GPU':<14}{'FP16 weights':>13}{'narrowest format':>18}")
for name, year, mem, bw, fp16, fmt, best, watts in GENS:
    # each parameter costs 2 FLOPs per token and BYTES[fmt] bytes to read once per step
    at_fp16 = fp16 * 1e15 / (bw * 1e12) * BYTES["FP16"] / 2
    at_best = best * 1e15 / (bw * 1e12) * BYTES[fmt] / 2
    print(f"{name:<14}{at_fp16:>13.0f}{at_best:>11.0f} ({fmt})")

print("\n3. Growth from A100 to Rubin")
a, r = GENS[0], GENS[-1]
for label, i in (("memory", 2), ("memory bandwidth", 3), ("FP16 compute", 4),
                 ("compute in narrowest format", 6), ("power", 7)):
    print(f"  {label:<28}{r[i] / a[i]:>6.1f}x")
```

Output:

```text
1. What one user gets: decode ceiling for an 8B model in FP16 (weights read once per token)
GPU            year   GB  TB/s  tok/s  GB/s per W
A100 80GB      2020   80  2.00    125         5.0
H100           2022   80  3.35    209         4.8
H200           2023  141  4.80    299         6.9
B200 (GB200)   2024  186  8.00    498         6.7
Rubin          2026  288 19.40   1208        10.8

2. Where memory-bound turns compute-bound: tokens in flight per step
GPU            FP16 weights  narrowest format
A100 80GB               156        156 (FP16)
H100                    296        296 (FP8)
H200                    206        206 (FP8)
B200 (GB200)            312        312 (FP4)
Rubin                   206        451 (FP4)

3. Growth from A100 to Rubin
  memory                         3.6x
  memory bandwidth               9.7x
  FP16 compute                  12.8x
  compute in narrowest format  112.2x
  power                          4.5x
```

Walking through it:

1. **`GENS` holds the published figures.** Dense 16-bit arithmetic, dense arithmetic in the narrowest format, memory, bandwidth and power. The B300 is left out because I did not find its bandwidth in the documents read.
2. **Table 1, tokens per second.** Bandwidth divided by the bytes of an 8-billion-parameter model at 16 bits. From 125 on an A100 to about 1,200 on Rubin. This is the weights-only ceiling for a single stream; real figures are lower.
3. **H100 to H200.** Same arithmetic, 43% more bandwidth, 43% higher ceiling. A memory upgrade is a decode upgrade.
4. **Table 1, bandwidth per watt.** It hovered between 5 and 7 GB/s per watt for four chips, then rose to about 11 with HBM4. Power grew nearly as fast as bandwidth until Rubin.
5. **Table 2 asks when a batch becomes compute-bound.** Each parameter costs 2 operations per token, and its bytes are read once per step. Dividing arithmetic speed by bandwidth, and adjusting for bytes per parameter, gives the number of tokens in flight at which arithmetic becomes the limit.
6. **That balance point barely moved.** Between about 150 and 450 tokens per step in every generation, in either format. Each generation scaled arithmetic and bandwidth roughly together.
7. **Narrow formats do not shift it by themselves.** Moving from 16-bit to 8-bit weights doubles arithmetic speed and halves the bytes to read, so the two columns match for Hopper and Blackwell. Rubin's 4-bit column is higher because its 4-bit arithmetic grew faster than its 16-bit arithmetic.
8. **Table 3 is the summary.** Memory 3.6 times, bandwidth 9.7 times, 16-bit arithmetic 12.8 times, narrowest-format arithmetic 112 times, power 4.5 times.
9. **The caveat.** These are vendor peak figures. Measured throughput depends on software, and the 2025 study above found usable bandwidth at about half the nominal value on one benchmark.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Newest generation | Lowest cost per token at full load, per vendor projections; most memory | Highest price; liquid cooling and high-power racks |
| Older generation (H100, A100) | Cheap to rent; mature software; air-cooled | More GPUs for the same work; missing formats such as FP4 |
| Narrower number formats | Multiplies arithmetic speed and halves memory traffic | Accuracy risk; needs quantisation that the model tolerates |
| Rack-scale systems | 72 or more GPUs behaving as one machine | A rack is the minimum purchase; 120 kW and up; liquid cooling |
| More memory on each GPU | Larger models, longer contexts, more requests in a batch | Dependent on scarce HBM supply |
| Yearly cadence | Rapid improvement | Hardware loses value quickly; software must keep up |

## Common confusions

**"The H200 is a new generation."** It is a Hopper GPU with more and faster memory. Its arithmetic matches the H100.

**"Blackwell is 20 PFLOPS and Hopper is 1, so it is 20 times faster."** That compares sparse 4-bit arithmetic with dense 16-bit. Like for like at 16 bits, the ratio is about 2.5.

**"More PFLOPS means faster generation."** Generation for one user is limited by memory bandwidth. PFLOPS matter for prompt processing, training and large batches.

**"Vendor speed-ups of 10 or 30 times are per-chip figures."** They compare whole systems on chosen workloads, usually including software changes, and at launch they are projections.

**"NVL72 is a bigger server."** It is a rack: 72 GPUs, 36 CPUs, switches, power and liquid cooling designed as one unit and drawing over 100 kW.

**"Roadmap chips have fixed specifications."** They are plans. Rubin's published memory bandwidth changed between preview and launch.

**"Older GPUs are obsolete."** They lack newer formats and are less efficient, but an H100 is still the unit in which much capacity is rented and priced (see [Inference economics](../05-serving-systems/inference-economics.md)).

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): what the parts of a GPU are and why bandwidth and arithmetic both matter.
- [Number formats](../01-compute-fundamentals/number-formats.md): TF32, BF16, FP8 and FP4.
- [Memory technology](../01-compute-fundamentals/memory-technology.md): HBM generations behind each GPU.
- [Memory roadmap](memory-roadmap.md): HBM4E, custom memory and what follows.
- [Interconnects](../01-compute-fundamentals/interconnects.md): NVLink and its alternatives.
- [Cluster networking](cluster-networking.md): how racks are joined into clusters.
- [Tensor core instructions](../03-gpu-kernels/tensor-core-instructions.md): the kernel-level instructions each generation changed.
- [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md): what 200 kW racks require.
- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): the chips competing with these.
- [Inference-specialised chips](inference-specialised-chips.md): hardware built for generation alone.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): the model behind the worked example.

## Sources

- NVIDIA (2021), [A100 Tensor Core GPU datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf)
- Andersch et al., NVIDIA (2022), [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- NVIDIA, [H200 GPU](https://www.nvidia.com/en-gb/data-center/h200/) (read December 2026)
- NVIDIA (2025), [Blackwell Architecture Technical Brief](https://dam-cdn.nvd.orangelogic.com/AssetLink/gl2l4l4812s5fw0p614s6i8bv6mi3vx5.pdf)
- NVIDIA (2025), [Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/01dyp27s6aj4e0483cs5goo15354m438.pdf)
- Jarmusch and Chandrasekaran (2025), [Microbenchmarking NVIDIA's Blackwell Architecture: An in-depth Architectural Analysis](https://arxiv.org/pdf/2512.02189)
- Salvator et al., NVIDIA (2025), [NVIDIA Blackwell Ultra for the Era of AI Reasoning](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-for-the-era-of-ai-reasoning/)
- NVIDIA (2026), [NVIDIA Vera Rubin Opens Agentic AI Frontier](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)
- Aubrey, NVIDIA (2026), [Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)
- NVIDIA (2026), [Vera Rubin datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/56p68o47y6f1yucpubl0ump1c0aif422.pdf)
- Shilov, Tom's Hardware (2025), [Nvidia's Vera Rubin platform in depth](https://www.tomshardware.com/pc-components/gpus/nvidias-vera-rubin-platform-in-depth-inside-nvidias-most-complex-ai-and-hpc-platform-to-date)
- Trueman, Data Center Dynamics (2026), [Nvidia updates data center product roadmap following LPU launch at GTC 2026](https://www.datacenterdynamics.com/en/news/nvidia-updates-data-center-product-roadmap-following-lpu-launch-at-gtc-2026/)
- Shilov, Tom's Hardware (2026), [Nvidia updates data center roadmap with Rosa CPU and stacked Feynman GPUs](https://www.tomshardware.com/pc-components/gpus/nvidia-updates-data-center-roadmap-with-rosa-cpu-and-stacked-feynman-gpus-optical-nvlink-groq-lpus-with-nvfp4-and-nvlink-also-on-deck)
