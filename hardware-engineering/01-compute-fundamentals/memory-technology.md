# Memory technology

## In one sentence

Memory for AI hardware is a ladder of technologies that trade speed against capacity and cost, and because generating text is limited by how fast weights can be read, the choice of memory decides how fast and how large a model a system can run.

## Why it matters

- Generation speed at small batch is set by memory bandwidth, not arithmetic. See [GPU architecture and the roofline model](gpu-architecture-and-roofline.md).
- Capacity decides which models fit at all, and how many conversations' KV caches can be held.
- High-bandwidth memory is a large share of an accelerator's cost and, in 2026, the component in shortest supply.
- New chip designs differ mainly in their memory choices: stacked DRAM, on-chip SRAM, or large pools of slower memory.

## Four numbers describe a memory

| Property | Meaning | Unit |
|---|---|---|
| Capacity | How much it holds | GB |
| Bandwidth | How many bytes per second can be read or written | GB/s |
| Latency | How long one access takes to start returning data | ns or µs |
| Cost | Price per GB, and power per bit moved | |

No technology wins on all four. Fast memory is small and expensive. Large memory is slow.

Bandwidth and latency are different things. A motorway with many lanes carries many cars per hour even if each takes a while to arrive. Reading model weights is a bulk, predictable stream, so bandwidth matters most. Looking up scattered small items depends on latency.

## Three kinds of cell

All the products below are built from three ways of storing a bit.

| Cell | How a bit is stored | Speed | Density | Keeps data without power |
|---|---|---|---|---|
| SRAM | Six transistors holding each other in a stable state | Fastest | Lowest | No |
| DRAM | One transistor and one tiny capacitor holding charge | Fast | High | No |
| NAND flash | Charge trapped in an insulated layer | Slow | Highest | Yes |

- **SRAM** (static RAM) uses six transistors per bit. It is fast and costly in area, so it is used in small amounts close to the logic: registers and caches ([Wikipedia](https://en.wikipedia.org/wiki/Static_random-access_memory)).
- **DRAM** (dynamic RAM) uses one transistor and one capacitor per bit. The charge leaks, so every cell must be refreshed periodically. The cell is much smaller than SRAM's, which is why it is denser and cheaper per bit ([Wikipedia](https://en.wikipedia.org/wiki/Dynamic_random-access_memory)).
- **NAND flash** is the storage in solid-state drives. It is denser and cheaper again, but slow to read by comparison, written a page at a time, and wears out with use.

One comparison gives the scale: DRAM answers an access in about 16 ns, while a fast type of NAND takes about 25 µs to return the first byte of a page, over a thousand times longer ([Eyes on Flash, 2026](https://eyesonflash.com/storage-for-ai/high-bandwidth-flash/)).

![Diagram: three ways to store one bit, each above an equal patch of silicon. SRAM uses six transistors and fits under 6 bits in the patch. DRAM uses one transistor and a capacitor and fits 100 bits. Flash traps charge inside one transistor and fits over 150 bits](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/three-cells.svg)

Diagram: one cell of each kind, enlarged at the top and to scale below (yellow). Fewer parts per bit leave room for more bits, but access is slower. Areas are from [Zahoor et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7176808/), Table 1, measured in the smallest feature a factory can make, so they compare designs and not products. The counts are my arithmetic. The flash is 3D NAND, storing one bit per cell. Source: [memory_technology_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/memory_technology_diagrams.py).

## The DRAM families

The same DRAM cell is packaged in several ways. A [JEDEC presentation](https://www.jedec.org/sites/default/files/Final_Kos_Gitchev_LPDDR_GDDR_HBM_Auto_AI_Applications_v3.pdf) compares them per device:

| Family | Built for | Speed per pin | Bandwidth per device | Packaging |
|---|---|---|---|---|
| LPDDR5X | Phones, laptops, low power | 9.6 Gb/s | 38.4 GB/s | Standard circuit board |
| GDDR6 | Graphics cards | 24 Gb/s | 96 GB/s | Standard circuit board |
| GDDR7 | Graphics cards | 32 Gb/s | 128 GB/s | Standard circuit board |
| HBM3E | AI accelerators | 8.4 Gb/s | 1,080 GB/s | Stacked, mounted beside the processor |

The pattern is worth noticing. HBM has the **slowest** pins of the four. Its bandwidth comes from having a great many of them: 1,024 data pins per stack, against 128 for the GDDR7 example in the same presentation.

There are two ways to get bandwidth: drive a few wires very fast, or use very many wires. GDDR does the first. HBM does the second.

## High-bandwidth memory (HBM)

HBM is what sits next to nearly every datacentre AI chip.

### How it is built

- Several DRAM dies are **stacked** vertically, typically 12 high.
- Vertical connections called **through-silicon vias** (TSVs) pass through the dies, so data travels straight up and down the stack instead of around the edges ([Micron](https://www.micron.com/products/memory/hbm/hbm4)).
- The stack sits right beside the processor on a shared base, which the JEDEC presentation calls 2.5D manufacturing. The short distance is what allows thousands of connections.
- A base die at the bottom of the stack handles the interface. In Samsung's HBM4 it is made on a 4 nm logic process, not a memory process.

![Diagram: a side view. A stack of 12 memory dies on a base die stands beside a processor, both on a shared base and under one cooler. Wires run down through the dies, across the shared base and up into the processor. An ordinary memory module stands further away on the circuit board](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/hbm-cross-section.svg)

Diagram: the yellow line follows one data wire: straight down the stack, a short way across the shared base, and up into the processor. The eight wires drawn stand for 1,024, or 2,048 in HBM4. An ordinary DDR5 module, drawn for contrast, has 64 and sits further away ([Micron](https://assets.micron.com/adobe/assets/urn:aaid:aem:5902f17e-8bde-4246-971c-8d7f274c6b1a/original/as/ddr5-key-module-features-wp-client.pdf)). Solder joints and the outer package are left out. Source: [memory_technology_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/memory_technology_diagrams.py).

The cost is in the manufacturing. Stacking, drilling and bonding are far harder than making ordinary DRAM. JEDEC's summary of HBM is low area and power, at higher cost.

### Generations

| Generation | Data pins | Speed per pin | Bandwidth per stack | Capacity per stack |
|---|---|---|---|---|
| HBM3E | 1,024 | 8.4 to 9.6 Gb/s | About 1.1 to 1.2 TB/s | Up to 36 GB |
| HBM4 | 2,048 | 11 to 11.7 Gb/s, up to 13 | 2.8 to 3.3 TB/s | 24 to 36 GB at 12 layers; 48 GB at 16 planned |

HBM4 figures are from [Micron](https://www.micron.com/products/memory/hbm/hbm4) and [Samsung](https://news.samsung.com/global/samsung-ships-industry-first-commercial-hbm4-with-ultimate-performance-for-ai-computing), both read December 2026. The step from HBM3E to HBM4 is mainly the doubling of pins.

An accelerator carries several stacks. Its total is the sum: Google's TPU 8i, for example, has 288 GB of HBM and 8,601 GB/s of bandwidth ([Google, 2026](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)).

Status in late 2026: Samsung announced mass production of HBM4 in February 2026, and Micron reported volume shipments of 36 GB HBM4 in the first quarter, designed for NVIDIA's Vera Rubin platform ([Micron, 2026](https://investors.micron.com/news/press-release/2026/Micron-in-High-Volume-Production-of-HBM4-Designed-for-NVIDIA-Vera-Rubin-PCIe-Gen6-SSD-and-SOCAMM2-03-16-2026/default.aspx)). See the [memory roadmap](../06-hardware-landscape/memory-roadmap.md) for what follows.

### Supply

HBM is hard to make and demand has outrun it. The International Energy Agency's 2026 update notes that a shortage of high-bandwidth memory developed during the year and is expected to last at least to the end of 2027 ([IEA, 2026](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary)). Memory supply now limits how many accelerators can be built.

## The numbers in code

```python
# Part 1: interface bandwidth is just (data pins) x (bits per second per pin).
print(f"{'device':<22} {'data pins':>9} {'Gb/s per pin':>13} {'GB/s per device':>16}")
for name, pins, rate in [("LPDDR5X", 2 * 16, 9.6), ("GDDR6", 2 * 16, 24), ("GDDR7", 4 * 8, 32),
                         ("HBM3E stack", 1024, 8.4), ("HBM4 stack", 2048, 11.0)]:
    print(f"{name:<22} {pins:>9} {rate:>13} {pins * rate / 8:>16,.1f}")

# Part 2: what a system's memory allows for one sequence of generation.
# Each new token needs every weight read once, so tokens/s <= bandwidth / model size.
systems = [                                  # (name, capacity GB, bandwidth GB/s)
    ("Desktop, 2-channel DDR5", 64, 90),
    ("Apple M5 Max", 128, 614),
    ("NVIDIA H100", 80, 3_350),
    ("NVIDIA B200", 192, 8_000),
    ("Google TPU 8i", 288, 8_601),
    ("Cerebras WSE-3 (SRAM)", 44, 21_000_000),
]
models = [("8B at 16-bit", 16), ("70B at 4.5-bit", 40), ("70B at 16-bit", 140)]

print(f"\n{'ceiling in tokens/s':<26}" + "".join(f"{m:>18}" for m, _ in models))
for name, capacity, bandwidth in systems:
    cells = []
    for _, size in models:
        cells.append(f"{bandwidth / size:>18,.0f}" if size <= capacity else f"{'does not fit':>18}")
    print(f"{name:<26}" + "".join(cells))
```

Output:

```text
device                 data pins  Gb/s per pin  GB/s per device
LPDDR5X                       32           9.6             38.4
GDDR6                         32            24             96.0
GDDR7                         32            32            128.0
HBM3E stack                 1024           8.4          1,075.2
HBM4 stack                  2048          11.0          2,816.0

ceiling in tokens/s             8B at 16-bit    70B at 4.5-bit     70B at 16-bit
Desktop, 2-channel DDR5                    6                 2      does not fit
Apple M5 Max                              38                15      does not fit
NVIDIA H100                              209                84      does not fit
NVIDIA B200                              500               200                57
Google TPU 8i                            538               215                61
Cerebras WSE-3 (SRAM)              1,312,500           525,000      does not fit
```

Walking through it:

1. Part 1 rebuilds the bandwidth column from two inputs: data pins and speed per pin. Dividing by 8 converts bits to bytes.
2. The results match the published figures: 38.4, 96 and 128 GB/s for the board-mounted types, about 1,075 GB/s for HBM3E and 2,816 GB/s for HBM4.
3. GDDR7's pins are nearly four times faster than HBM3E's. HBM3E still wins by a factor of eight, on pin count alone.
4. Part 2 lists systems by total capacity and total bandwidth, using figures quoted in this corpus.
5. For each model size it first checks that the weights fit. A 70-billion-parameter model at 16 bits needs 140 GB and fits only on the two largest.
6. Where it fits, the ceiling is bandwidth divided by model size, because each generated token reads every weight once.
7. The spread is large: 2 tokens per second on a desktop for the mid-sized model, 84 on an H100, about 200 on the newest accelerators.
8. The last row is a different regime. With weights in on-chip SRAM, the memory ceiling is so high that it stops being the limit and arithmetic takes over. Its 21 PB/s figure is the vendor's.

These are ceilings for one sequence, ignoring the KV cache and every overhead. Real speeds are lower, and batching raises total throughput well beyond them. See [inference arithmetic](../02-inference-optimisation/inference-arithmetic.md).

![Animation: three memories reading 16 GB of weights again and again, one token per full read](../../visuals/gifs/hardware-engineering/01-compute-fundamentals/memory-sweep-per-token.gif)

Animation: an 8-billion-parameter model at 16 bits, so 16 GB of weights, in three memories. Each bar fills as the weights are read once, and each full read yields one token. The clock runs to 180 milliseconds of real time, shown 50 times slower. A desktop with DDR5 (90 GB/s) manages 1 token in that time, an Apple M5 Max (614 GB/s) manages 6 and an NVIDIA H100 (3,350 GB/s) manages 37. Dividing bandwidth by model size gives the ceilings of 6, 38 and 209 tokens per second. Source: [memory_technology.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/memory_technology.py).

## SRAM as main memory

A few inference chips skip external memory for weights and keep them in SRAM on the chip itself.

- Bandwidth is enormous, because the memory is spread among the arithmetic units with almost no distance to travel.
- Capacity is tiny by comparison. SRAM's six-transistor cell takes far more area per bit.

The result is very fast generation for models that fit, and awkward workarounds for models that do not. See [other accelerators](other-accelerators.md) and [inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md).

Mainstream chips are moving in the same direction in a small way. Google's inference-focused TPU 8i triples its on-chip SRAM to 384 MB so that more of the KV cache can sit on the chip during long-context generation.

## Unified memory

Laptops and phones take another route: one pool of LPDDR memory shared by the CPU and GPU.

- Capacity is high for the price. Apple's M5 Ultra desktop offers up to 512 GB.
- Bandwidth is moderate: up to 614 GB/s on the M5 Max and 1.2 TB/s on the M5 Ultra ([Apple, 2026](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)).

This is why such machines can load very large models and then run them at modest speed. See [on-device inference](../05-serving-systems/on-device-inference.md).

## Below HBM: the capacity tiers

HBM is fast but there is never enough of it. Three technologies add capacity underneath.

### Host memory and SOCAMM

The server's CPU has its own DRAM, traditionally DDR modules. A newer form, **SOCAMM**, packages low-power LPDDR as a compact replaceable module for servers. Micron's SOCAMM2 modules for NVIDIA's Vera CPU allow up to 2 TB of memory and 1.2 TB/s of bandwidth per CPU.

That is HBM-class capacity many times over at a fraction of HBM's bandwidth per GB. It suits data that is needed soon but not this instant, such as KV caches of conversations waiting for their next turn.

### CXL

**CXL** (Compute Express Link) is an open standard for attaching extra memory to processors, and for **pooling** it so that several machines share one reservoir ([CXL Consortium, 2026](https://computeexpresslink.org/blog/increasing-tokens-per-dollar-with-cxl-fms-2026-recap-4788)).

- It adds DRAM by the terabyte without filling motherboard slots.
- It is somewhat slower to reach: about 170 to 250 ns per access against 80 to 140 ns for local DRAM, according to figures collected in a 2026 paper ([Jang et al.](https://arxiv.org/pdf/2607.18141)).

The use case in LLM serving is the KV cache. Conversations pause between turns, and their caches are large. Keeping them in a CXL tier avoids recomputing them. The paper's design, which pairs a little DRAM with SSD capacity behind a CXL interface, reports three times the throughput of a local-memory cache on the same DRAM budget in one configuration. Those are the authors' results on their own prototype.

See [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md).

### High-bandwidth flash

**High-bandwidth flash** (HBF) applies HBM's packaging to NAND flash: stack the dies, connect them vertically, and give the stack a wide interface.

- A stack of 16 NAND dies holds 512 GB, roughly ten times an HBM stack ([SK hynix, 2026](https://news.skhynix.com/en/hbf-at-fms-2026/)).
- The draft specification lists bandwidth up to about 3 TB/s per stack at its highest grade.
- That bandwidth comes from reading very many pages in parallel, not from making any single read fast. Each read still takes microseconds.
- Writing is the weak point. Flash is written in whole pages, in order, and wears out. Even reading gradually disturbs the cells, which must then be rewritten.

HBF therefore suits data that is written once and read many times in bulk. Model weights fit that description. A KV cache, which is written constantly, fits it badly.

Status in late 2026: SK hynix and Sandisk published the first specification through the Open Compute Project in August 2026. Sandisk has said its first die has been taped out, with product samples expected in 2027. The Eyes on Flash review found no evidence yet of samples reaching customers, so this is a technology to watch, not one in service.

## What lives where

| Data | Access pattern | Natural home |
|---|---|---|
| Values being computed | Constant | Registers and on-chip SRAM |
| Model weights | Every token, read-only | HBM, or on-chip SRAM on specialised chips |
| KV cache of active requests | Every token, read and append | HBM |
| KV cache of paused conversations | Minutes apart | Host DRAM, CXL memory |
| Rarely used caches and weights of idle models | Occasional | Flash storage |
| Checkpoints and datasets | Bulk, infrequent | Flash and disk storage |

![Diagram: memories from closest to the arithmetic to furthest, with the data kept in each. Registers and SRAM hold the values being computed, used constantly. HBM holds model weights and active KV caches, used every token. Host DRAM holds paused KV caches, used minutes apart. Flash and disk hold rarely used caches, idle models, checkpoints and datasets](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/where-data-lives.svg)

Diagram: data that is needed more often is kept closer to the arithmetic. The KV cache (yellow) shows this best, because it can sit in three places. It is in HBM while a conversation is active, moves to host DRAM when the conversation pauses, and ends up in flash if it is rarely used. Not shown: some specialised chips keep the weights in on-chip SRAM. The boxes are not to scale. Source: [memory_technology_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/memory_technology_diagrams.py).

## Trade-offs

| Technology | Strength | Weakness |
|---|---|---|
| On-chip SRAM | Highest bandwidth, lowest latency | Very low capacity per unit area |
| HBM | High bandwidth with tens of GB per stack | Expensive, supply-limited, fixed at manufacture |
| GDDR | Good bandwidth on a standard board | Limited capacity per card |
| LPDDR and SOCAMM | Capacity and low power | Lower bandwidth |
| CXL memory | Terabytes, shareable between machines | Added latency |
| High-bandwidth flash | Very high capacity at high read bandwidth | Slow, wearing writes; not yet shipping |

## Common confusions

- **"HBM is fast because each connection is fast."** Each pin is slower than GDDR's. There are simply thousands of them.
- **"Bandwidth and latency are the same."** Bandwidth is volume per second. Latency is the wait for one access.
- **"More GPU memory makes a model faster."** Capacity decides what fits. Bandwidth decides speed.
- **"SRAM chips are fast because of better arithmetic."** They are fast because weights sit beside the arithmetic units.
- **"Flash can replace DRAM for AI."** It can hold read-mostly data such as weights. It handles frequent writes badly.
- **"GPU memory can be upgraded."** HBM is assembled with the processor. The amount is fixed when the chip is built.
- **"A machine with 512 GB of unified memory matches a datacentre GPU."** It can hold more. It reads it several times more slowly.

## Related concepts

- [GPU architecture and the roofline model](gpu-architecture-and-roofline.md): why bandwidth sets generation speed.
- [Matrix multiplication on accelerators](matrix-multiplication-on-accelerators.md): the operation the memory feeds.
- [Other accelerators](other-accelerators.md): chips defined by their memory choices.
- [CPU inference](cpu-inference.md): running on ordinary system memory.
- [Interconnects](interconnects.md): the links between chips, the next bottleneck out.
- [KV caching](../02-inference-optimisation/kv-caching.md): the data that competes with weights for fast memory.
- [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md): moving caches down the ladder.
- [Quantisation](../02-inference-optimisation/quantisation.md): fewer bytes per weight.
- [Memory roadmap](../06-hardware-landscape/memory-roadmap.md): the generations ahead.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): how much memory each generation carries.

## Sources

- Gitchev, JEDEC (2024), [LPDDR, GDDR, and HBM for Auto AI Applications](https://www.jedec.org/sites/default/files/Final_Kos_Gitchev_LPDDR_GDDR_HBM_Auto_AI_Applications_v3.pdf)
- Micron, [HBM4 product page](https://www.micron.com/products/memory/hbm/hbm4) (read December 2026)
- Samsung (2026), [Samsung Ships Industry-First Commercial HBM4](https://news.samsung.com/global/samsung-ships-industry-first-commercial-hbm4-with-ultimate-performance-for-ai-computing)
- Micron (2026), [Micron in High-Volume Production of HBM4 Designed for NVIDIA Vera Rubin, PCIe Gen6 SSD and SOCAMM2](https://investors.micron.com/news/press-release/2026/Micron-in-High-Volume-Production-of-HBM4-Designed-for-NVIDIA-Vera-Rubin-PCIe-Gen6-SSD-and-SOCAMM2-03-16-2026/default.aspx)
- SK hynix (2026), [SK hynix Unveils First HBF Standard Specifications with Sandisk](https://news.skhynix.com/en/hbf-at-fms-2026/)
- Webster, Eyes on Flash (2026), [Memory and Storage for SI, Part 2: High Bandwidth Flash](https://eyesonflash.com/storage-for-ai/high-bandwidth-flash/)
- CXL Consortium (2026), [Increasing Tokens-per-Dollar with CXL: FMS 2026 Recap](https://computeexpresslink.org/blog/increasing-tokens-per-dollar-with-cxl-fms-2026-recap-4788)
- Jang et al. (2026), [A CXL Memory Rack for Multi-Turn LLM Serving](https://arxiv.org/pdf/2607.18141)
- Gupta and Mugazambi, Google (2026), [Inside the eighth-generation TPU: An architecture deep dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)
- Apple (2026), [Apple introduces new Mac Studio with M5 Max and M5 Ultra](https://www.apple.com/newsroom/2026/08/apple-introduces-new-mac-studio-with-m5-max-and-m5-ultra/)
- IEA (2026), [Key Questions on Energy and AI: Executive summary](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary)
- Wikipedia, [Static random-access memory](https://en.wikipedia.org/wiki/Static_random-access_memory) and [Dynamic random-access memory](https://en.wikipedia.org/wiki/Dynamic_random-access_memory)
