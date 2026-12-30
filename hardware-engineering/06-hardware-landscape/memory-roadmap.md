# Memory roadmap

Status: this is a landscape note, written as of December 2026. Product figures are vendor-reported. Anything dated 2027 or later is a plan, a press report or an academic projection, not a product.

## In one sentence

High-bandwidth memory (HBM) is moving from HBM4 to HBM4E and then to custom designs, gaining speed mainly through more and faster connections, while stack height, heat and factory capacity limit how quickly it can grow, and several cheaper memories fill the gaps around it.

## Why it matters

- **Memory sets the speed of generation.** Producing a token means reading the model's weights once. Faster memory is the most direct route to faster decoding. See [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md).
- **Memory sets what fits.** Model size, context length and the number of users served at once are all bounded by gigabytes.
- **Memory is now the scarce part.** In 2026 the number of accelerators that could be built was limited by HBM supply, and prices of ordinary memory rose with it.
- **The roadmap changes who designs what.** From HBM4E onwards, chip designers start to put their own circuits inside the memory stack.

This note looks forward. For how DRAM, HBM, SRAM and flash work today, read [Memory technology](../01-compute-fundamentals/memory-technology.md) first.

## Three ways to make a stack faster or bigger

An HBM stack is a pile of DRAM dies on top of a **base die**, wired vertically and placed beside the processor. Its two headline numbers come from simple products.

- **Bandwidth** = data pins × speed per pin. Divide by 8 to turn bits into bytes.
- **Capacity** = number of layers × capacity per die.

That leaves three levers.

| Lever | What it raises | What it costs |
|---|---|---|
| More pins | Bandwidth | More vertical wires through every die, which use up area that would have stored data |
| Faster pins | Bandwidth | Harder signalling, more power, more demanding circuits in the base die |
| More layers, or denser dies | Capacity | Thinner dies in a fixed height, worse heat removal, lower yield |

![Diagram: a side view. A stack of 12 memory dies on a base die stands beside a processor, both on a shared base and under one cooler. Wires run down through the dies, across the shared base and up into the processor. An ordinary memory module stands further away on the circuit board](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/hbm-cross-section.svg)

Diagram: where the first and last levers meet their limits. More pins means more vertical wires through every die. More layers means thinner dies, because the stack may be no taller than the processor beside it: one flat cooler has to sit on both ([Tom's Hardware, 2026](https://www.tomshardware.com/tech-industry/semiconductors/sk-hynix-says-hybrid-bonding-wont-be-ready-for-hbm4e-as-ai-memory-runs-into-a-775-micron-ceiling)). The ordinary memory module is drawn for contrast. Source: [memory_technology_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/memory_technology_diagrams.py).

A Samsung engineer quoted at the Hot Chips 2026 conference gave the designers' view: capacity has grown each generation, but the main motivation is still bandwidth, and the two bottlenecks are the vertical wires and the interface circuits in the base die ([Semiconductor Engineering, 2026](https://semiengineering.com/issues-stack-up-with-more-hbm-layers/)).

## The story so far

| Generation | Standard published | Data pins | Top speed per pin | Bandwidth per stack |
|---|---|---|---|---|
| HBM | 2013 | 1,024 | 1 Gb/s | 128 GB/s |
| HBM2 | 2016 | 1,024 | 2.4 Gb/s | 307 GB/s |
| HBM2E | 2019 | 1,024 | 3.6 Gb/s | 461 GB/s |
| HBM3 | 2022 | 1,024 | 6.4 Gb/s | 819 GB/s |
| HBM3E | 2023 | 1,024 | About 9.6 Gb/s | About 1.2 TB/s |
| HBM4 | 2025 | 2,048 | 8 Gb/s in the standard | 2 TB/s in the standard |

Figures are from the generation table in [Wikipedia's HBM article](https://en.wikipedia.org/wiki/High_Bandwidth_Memory), cross-checked against the JEDEC HBM4 announcement. JEDEC is the body that publishes memory standards.

Two things stand out.

- **For a decade the pin count did not change.** Every gain from 2013 to 2023 came from driving the same 1,024 data pins faster, by nearly ten times.
- **HBM4 is the first generation to widen the interface.** It doubles the pins, and the standard's speed per pin is actually lower than the fastest HBM3E.

![Diagram: six rectangles for the HBM generations, each as wide as its data pins and as tall as its speed per pin. The first five have 1,024 pins and grow from 1 to about 9.6 Gb/s. HBM4 is twice as wide, with 2,048 pins at 8 Gb/s](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/pins-times-speed.svg)

Diagram: each stack's bandwidth as an area: data pins across, speed per pin upwards, both to scale. For ten years the rectangles only grew taller. HBM4 (yellow) is the first to grow wider, so it carries about two thirds more than HBM3E at a lower speed per pin (my arithmetic). Speeds are the top figures in the table above. Source: [memory_roadmap_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/memory_roadmap_diagrams.py).

## HBM4: the generation shipping now

The JEDEC standard, JESD270-4, was published in April 2025 ([JEDEC, 2025](https://www.jedec.org/news/pressreleases/jedec%C2%AE-and-industry-leaders-collaborate-release-jesd270-4-hbm4-standard-advancing)).

- **2,048 data pins at up to 8 Gb/s**, for up to 2 TB/s per stack.
- **32 independent channels**, up from 16 in HBM3. A channel is a group of pins the processor can address separately, so more channels means more independent ways into the stack.
- **Lower voltages**, with a choice of levels, to save power.
- **Up to 16 layers** of 24 Gb or 32 Gb dies. The largest combination gives 64 GB per stack.
- **Built-in protection against row hammer**, a fault where reading one row of cells repeatedly disturbs its neighbours.
- **Compatible with HBM3 controllers**, so one controller design can drive either.

Products run faster than the standard requires.

- Samsung's HBM4 is rated at 11.7 Gb/s per pin, and up to 13.
- Micron's and Samsung's stacks hold 36 GB at 12 layers.
- At 11.7 Gb/s a stack delivers 3 TB/s (my arithmetic).

NVIDIA's Rubin GPU shows how stacks add up. It carries 288 GB of HBM4 with up to 22 TB/s of bandwidth. That matches eight 36 GB stacks at about 2.75 TB/s each (my arithmetic, checked in the worked example). See [NVIDIA GPU generations](nvidia-gpu-generations.md).

The base die also changed. Up to HBM3E it was made on a memory process. For HBM4, Samsung and SK hynix moved it to a logic process, the kind used for processors, and Micron plans the same for HBM4E ([ChipDecoder, 2026](https://chipdecoder.com/analysis/articles/what-is-custom-hbm)). That is what opens the door to custom designs below.

## HBM4E: faster pins, same width

HBM4E keeps 2,048 pins and raises the speed. The details below are from press reports of vendor announcements, and none comes with independent measurement.

| Maker | Status in December 2026 | Capacity per stack | Speed per pin |
|---|---|---|---|
| Samsung | Mass production reportedly planned for March 2027 | 48 GB at 12 layers | 14 Gb/s, scalable to 16 |
| SK hynix | Announced mass production on 27 December 2026 | 32 GB at 8 layers; 48 GB at 12 layers sampling | Over 16 Gb/s |
| Micron | Ramp planned for 2027 | Not stated | Not stated |

Sources: [Tom's Hardware, 2026](https://www.tomshardware.com/pc-components/dram/samsung-reportedly-fast-tracks-48gb-hbm4e-to-march-2027-second-straight-head-start-over-sk-hynix-despite-nvidias-reported-rubin-ultra-cuts) for Samsung and Micron; a summary of the SK hynix release by [Hostry, 2026](https://hostry.com/blog/sk-hynix-hbm4e-mass-production/).

- At 14 Gb/s, one stack reaches about 3.6 TB/s. At 16 Gb/s it would reach about 4.1 TB/s (my arithmetic).
- SK hynix claims over 20% better power efficiency than HBM4. The summary notes that the release gives no test data.
- The first SK hynix part in production is the smaller 8-layer one. The company says that is where customer demand is moving.

### The Rubin Ultra example

HBM4E's first announced home is NVIDIA's Rubin Ultra, planned for the second half of 2027.

- In March 2026 NVIDIA showed a design with 1 TB of HBM4E across 16 stacks. That implies 64 GB per stack, the largest size the HBM4 standard allows.
- In June 2026 the research firm SemiAnalysis reported that NVIDIA had cut the design to two compute dies and eight stacks. This is reported by Tom's Hardware and not confirmed by NVIDIA.

The lesson is general. A roadmap slide is a statement of intent. The amount of memory on a future chip depends on packaging yield, heat and supply, and it can change before launch.

## Custom HBM: the base die becomes a design surface

In standard HBM, the base die passes signals between the memory dies and the processor, and every customer gets the same part.

Once the base die is made on a logic process, it can hold more.

- **Custom HBM** lets the chip designer put its own circuits in the base die. The largest step is to move the **memory controller**, the circuit that manages reads and writes, out of the processor and into the base die ([ChipDecoder, 2026](https://chipdecoder.com/analysis/articles/what-is-custom-hbm)).
- **The benefit**, as SK hynix described it in 2025: the processor gets back silicon area for compute, and the interface uses less power ([Wccftech, 2025](https://wccftech.com/sk-hynixs-roadmap-hbm5-hbm5e-gddr7-next-ddr6-400-layer-4d-nand-2029-2031)).
- **Who makes it**: TrendForce expects base dies to move to TSMC's advanced logic processes from HBM4E, with a 12 nm class process for standard parts and 3 nm for custom ones ([TrendForce, 2026](https://www.trendforce.com/news/2026/11/13/news-tsmc-pushes-back-on-3d-dram-rumors-three-memory-plays-where-it-still-has-a-say/)). Samsung makes base dies in its own factories.
- **Who wants it**: NVIDIA has said its 2028 Feynman chips will use custom HBM. Reports name Google, Meta and Microsoft as having projects too. NVIDIA's own design is reported under the name NVHBM. These are press reports gathered by ChipDecoder, a secondary source.

The trade-off is about replaceability.

- A standard stack from one maker can be replaced by another maker's. That keeps prices in check and supply flexible.
- A stack designed for one customer is hard to replace with a rival's.
- Value also moves. If the customer designs the base die and a foundry makes it, the memory maker does less of the valuable work.

For someone using the hardware, custom HBM will be invisible. Its effect shows up as more bandwidth per watt, and as memory that is tied more tightly to one accelerator family.

## Why stacks cannot simply grow taller

Adding layers is the obvious way to add capacity. Four limits push back. Unless noted, the points are from the Hot Chips 2026 report in [Semiconductor Engineering](https://semiengineering.com/issues-stack-up-with-more-hbm-layers/).

- **Height is fixed by the standard.** The package limit was 720 µm up to HBM3E and was raised to 775 µm for HBM4. An SK hynix engineer said that even with the extra height, a 16-layer stack needs dies about 10% thinner than a 12-layer one.
- **Thin dies warp and break.** They are harder to handle, align and bond.
- **Vertical wires take area.** More pins need more wires through every die, and that area stores no data. An analyst quoted in the report put HBM's output at about a third as many gigabytes per wafer as ordinary DRAM.
- **Heat has further to travel.** A taller stack has more power in the same footprint and a longer path to the cooler.
- **More layers mean more ways to fail.** One bad joint can spoil a whole stack, so yield falls as height rises.

![Diagram: two memory stacks side by side, 12 layers in 720 micrometres and 16 layers in 775, each on a base die and under a cooler, with vertical wires and an arrow for heat rising to the cooler. An enlarged view shows that the 16-layer die is 10% thinner and has half the gap below it](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/stack-height-limit.svg)

Diagram: two stacks at one vertical scale. The new limit adds 55 µm for four more layers, so each die (yellow) must be about 10% thinner ([Semiconductor Engineering, 2026](https://semiengineering.com/issues-stack-up-with-more-hbm-layers/)) and each gap half as high ([Tom's Hardware, 2026](https://www.tomshardware.com/tech-industry/semiconductors/sk-hynix-says-hybrid-bonding-wont-be-ready-for-hbm4e-as-ai-memory-runs-into-a-775-micron-ceiling)). Heat from the bottom crosses every layer to reach the cooler. The split between die, gap and base die is my estimate, and widths are not to scale. Source: [memory_roadmap_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/memory_roadmap_diagrams.py).

### How the dies are joined

Today the layers are joined with **microbumps**, tiny solder balls, with a filler material between dies. The makers differ in how they apply the filler ([MLQ.ai, 2026](https://mlq.ai/academy/advanced-packaging-and-hbm-memory/hbm-stacking-mr-muf-tc-ncf-and-hybrid-bonding/), a teaching article that collects trade-press reports).

- SK hynix connects the whole stack at once and then fills the gaps with a liquid compound.
- Samsung bonds each die in turn under heat and pressure, with a film between dies.

The planned successor is **hybrid bonding**: polished copper pads are pressed directly together with no solder and no filler.

- It removes the gap between dies, so more layers fit in the same height.
- It allows finer connections, so more pins fit.
- It conducts heat better, because fewer insulating layers sit between dies.
- It is unforgiving. Every surface must be extremely flat and free of particles, and one failed interface can scrap the stack.

![Diagram: two dies joined in two ways. On the left, balls of solder 30 micrometres apart hold the dies apart and filler takes up the gap. On the right, copper pads under 18 micrometres apart touch, with no gap, so the pair is shorter](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/bump-or-bond.svg)

Diagram: the joints between two dies, enlarged. Solder balls (yellow, left) hold the dies apart, and heat has to cross the filler. Copper pressed on copper (yellow, right) leaves no gap, so the pair is shorter and the joints can sit closer. The spacing across is to scale and comes from [Tom's Hardware, 2026](https://www.tomshardware.com/tech-industry/semiconductors/sk-hynix-says-hybrid-bonding-wont-be-ready-for-hbm4e-as-ai-memory-runs-into-a-775-micron-ceiling). Heights and shapes are not to scale. Source: [memory_roadmap_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/memory_roadmap_diagrams.py).

As of the reports collected in the MLQ.ai article, hybrid bonding had not entered mass production for HBM, and was expected at the earliest in part of the 16-layer HBM4E range.

### Stacking memory on top of the processor

The step after that is to put memory above the processor instead of beside it. NVIDIA's roadmap lists stacked dies for Feynman in 2028.

Heat is the obstacle. A 2026 simulation study of memory stacked on a GPU found a peak temperature of 121.7 °C in its baseline case, and found that stack height was the main factor limiting temperature ([Chen et al., 2026](https://arxiv.org/pdf/2609.24343)). This is a modelling result from a preprint, not a measurement of a product.

## Beyond HBM4E

Two kinds of roadmap exist, and they deserve different levels of trust.

**A maker's roadmap.** SK hynix's 2025 roadmap places HBM5, HBM5E and custom versions of both in 2029 to 2031 ([Wccftech, 2025](https://wccftech.com/sk-hynixs-roadmap-hbm5-hbm5e-gddr7-next-ddr6-400-layer-4d-nand-2029-2031)). It gives no specifications.

**An academic projection.** A university group at KAIST in South Korea published a roadmap in 2025 that runs to 2038 ([TechPowerUp, 2025](https://www.techpowerup.com/338048/next-gen-hbm4-to-hbm8-toward-multi-terabyte-memory-on-15-000-w-accelerators)).

| Generation | Year | Data pins | Speed per pin | Bandwidth per stack | Capacity per stack |
|---|---|---|---|---|---|
| HBM5 | 2029 | 4,096 | 8 Gb/s | 4 TB/s | 80 GB |
| HBM6 | 2032 | 4,096 | 16 Gb/s | 8 TB/s | Up to 120 GB |
| HBM7 | 2035 | 8,192 | 24 Gb/s | 24 TB/s | Up to 192 GB |
| HBM8 | 2038 | 16,384 | 32 Gb/s | 64 TB/s | 200 to 240 GB |

Read this as a sketch of direction, not a forecast.

- The gains come mostly from more pins, which doubles and doubles again.
- Power per stack rises too, from 100 W at HBM5 to 180 W at HBM8 in the projection. Immersion cooling becomes standard at HBM6, and cooling built into the stack appears at HBM8.
- The projection already disagrees with products. It gives HBM4 as 8 Gb/s, while shipping HBM4 runs at 11 Gb/s and above.

## The alternatives around HBM

HBM is the only memory today that combines tens of gigabytes with terabytes per second. Each alternative gives up one of those to gain something else.

| Memory | What it offers | What it gives up | Status in December 2026 |
|---|---|---|---|
| On-chip SRAM | Bandwidth hundreds of times higher than HBM | Capacity: megabytes per chip, so models span many chips | In production; see [Inference-specialised chips](inference-specialised-chips.md) |
| GDDR7 | Cheaper, simpler packaging | Bandwidth and density | Planned for NVIDIA's Rubin CPX; that product's future is unclear |
| LPDDR modules (SOCAMM2) | Terabytes at low power | Bandwidth per gigabyte | Shipping as CPU memory in Vera Rubin systems |
| CXL memory | Pooled capacity shared between machines | Latency | Standardised; proposed for KV cache tiers |
| High-bandwidth flash (HBF) | About ten times HBM's capacity per stack | Write speed and endurance | First specification published; samples expected 2027 |
| Processing in memory | Arithmetic done inside the memory | Generality | On SK hynix's 2026 to 2028 roadmap |

Notes on three of these.

- **GDDR7 and Rubin CPX.** In 2025 NVIDIA previewed Rubin CPX, an accelerator with 128 GB of GDDR7 for the prompt-processing phase. Tom's Hardware described GDDR7 there as cheaper and cooler than HBM4, and as needing no advanced packaging ([Tom's Hardware, 2025](https://www.tomshardware.com/pc-components/gpus/nvidias-vera-rubin-platform-in-depth-inside-nvidias-most-complex-ai-and-hpc-platform-to-date)). That phase is limited by arithmetic, not by memory speed, so cheaper memory is enough. Rubin CPX was absent from NVIDIA's March 2026 roadmap, where Groq-designed chips appeared instead. Tom's Hardware reports that it is uncertain whether it will ship ([Tom's Hardware, 2026](https://www.tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed)).
- **The capacity tiers.** SOCAMM, CXL and HBF sit below HBM and hold data that is needed soon but not this instant. They are explained in [Memory technology](../01-compute-fundamentals/memory-technology.md) and [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md).
- **Memory bonded to logic.** Qualcomm has validated chips that bond a memory wafer directly to a logic wafer, a technique it calls High Bandwidth Compute, with sampling reported for the first half of 2027 ([TrendForce, 2026](https://www.trendforce.com/news/2026/11/13/news-tsmc-pushes-back-on-3d-dram-rumors-three-memory-plays-where-it-still-has-a-say/)).

Further out, SK hynix's roadmap lists 3D DRAM, in which the memory cells themselves are stacked within one die, for 2029 to 2031.

## Supply: the roadmap's other axis

A specification matters only if the parts can be bought.

- **HBM uses the same factories as ordinary DRAM.** Every wafer that becomes HBM is a wafer that does not become memory for servers, PCs or phones.
- **HBM uses them inefficiently.** It needs roughly four times the cleanroom capacity per gigabyte of standard DRAM ([CSIS, 2026](https://www.csis.org/analysis/beyond-memory-cycle-ai-hbm-and-new-semiconductor-shortage)). This is sometimes called the **trade ratio**.
- **Three firms make nearly all of it.** SK hynix leads. CSIS puts Samsung at about 17% of HBM sales and Micron at about 21%.
- **New factories are slow.** A memory factory takes two to three years or more to build and bring up.
- **Output is sold ahead.** In October 2026 Micron said 75% of its expected 2027 supply was already sold. SK hynix reported long-term agreements with 14 customers covering half of its 2027 and 2028 capacity, and said HBM demand was double what it could supply ([ITPro, 2026](https://www.itpro.com/hardware/components/the-great-memory-crunch-how-enterprises-can-navigate-the-dram-shortage-in-2027)).

CSIS expects the shortage to last through 2027 and possibly into 2028. The same ITPro article reports SK hynix warning that supply could stay tight until 2030. These are forecasts and they differ.

Custom HBM adds a second dependency. If the base die is made at a foundry on an advanced logic process, a memory stack now needs both memory capacity and leading-edge logic capacity.

## A worked example

This toy calculation turns the figures above into comparable numbers. It is arithmetic on published and projected values, not a simulation.

```python
# Toy model: memory roadmap arithmetic. Figures are published or projected
# values quoted in this note; the calculations are simple ratios.

# 1. Bandwidth of one stack = data pins x speed per pin / 8.
#    (name, year, pins, Gb/s per pin, GB per stack)
stacks = [
    ("HBM2",              2016, 1024,  2.4,   8),
    ("HBM3",              2022, 1024,  6.4,  24),
    ("HBM3E",             2023, 1024,  9.6,  36),
    ("HBM4 (standard)",   2025, 2048,  8.0,  64),
    ("HBM4 (shipping)",   2026, 2048, 11.7,  36),
    ("HBM4E (Samsung)",   2027, 2048, 14.0,  48),
    ("HBM6 (projection)", 2032, 4096, 16.0, 120),
    ("HBM8 (projection)", 2038, 16384, 32.0, 240),
]
print("1. One stack")
print(f"{'generation':<19}{'pins':>6}{'Gb/s':>6}{'TB/s':>7}{'GB':>5}{'sweeps/s':>10}")
for name, year, pins, gbps, gb in stacks:
    tb_s = pins * gbps / 8 / 1000
    sweeps = tb_s * 1000 / gb          # times per second the stack can be read end to end
    print(f"{name:<19}{pins:>6}{gbps:>6.1f}{tb_s:>7.2f}{gb:>5}{sweeps:>10.0f}")

# 2. One accelerator = several stacks.
print("\n2. One accelerator")
rubin_gb, rubin_tb_s, stack_gb = 288, 22.0, 36
n = rubin_gb // stack_gb
per_stack = rubin_tb_s / n
print(f"Rubin: {rubin_gb} GB / {stack_gb} GB = {n} stacks, "
      f"{per_stack:.2f} TB/s each, {per_stack * 8000 / 2048:.1f} Gb/s per pin")
for label, count, gb, gbps in [("Rubin Ultra as shown, 16 stacks", 16, 64, 14.0),
                               ("Rubin Ultra as reported, 8 stacks", 8, 48, 14.0)]:
    total_tb_s = count * 2048 * gbps / 8 / 1000
    print(f"{label}: {count * gb} GB, {total_tb_s:.0f} TB/s at {gbps:.0f} Gb/s per pin")

# 3. Bandwidth-bound decode: one token needs one pass over the weights.
print("\n3. Tokens per second, one stream, 70 GB of weights")
for label, tb_s in [("H100", 3.35), ("Rubin", 22.0),
                    ("8 stacks HBM4E", 28.7), ("16 stacks HBM4E", 57.3)]:
    print(f"{label:<17}{tb_s * 1000 / 70:>6.0f}")

# 4. The capacity tiers below HBM, by the same sweeps-per-second measure.
print("\n4. Other tiers")
for label, gb, tb_s in [("SOCAMM2 (per CPU)", 2000, 1.2), ("HBF stack (draft)", 512, 3.0)]:
    print(f"{label:<19}{gb:>5} GB {tb_s:>4.1f} TB/s {tb_s * 1000 / gb:>5.1f} sweeps/s")

# 5. Wafer trade: HBM yields fewer GB per wafer than ordinary DRAM.
print("\n5. Wafer trade (GB out per 100 wafers, ordinary DRAM = 1 GB unit per wafer)")
for k in (3, 4):                       # GB of ordinary DRAM given up per GB of HBM
    for f in (0.1, 0.3, 0.5):          # share of wafers moved to HBM
        ordinary, hbm = 100 * (1 - f), 100 * f / k
        print(f"ratio {k}, {f:.0%} of wafers to HBM: ordinary {ordinary:.0f}, "
              f"HBM {hbm:.1f}, total {ordinary + hbm:.1f}")
```

Output:

```text
1. One stack
generation           pins  Gb/s   TB/s   GB  sweeps/s
HBM2                 1024   2.4   0.31    8        38
HBM3                 1024   6.4   0.82   24        34
HBM3E                1024   9.6   1.23   36        34
HBM4 (standard)      2048   8.0   2.05   64        32
HBM4 (shipping)      2048  11.7   3.00   36        83
HBM4E (Samsung)      2048  14.0   3.58   48        75
HBM6 (projection)    4096  16.0   8.19  120        68
HBM8 (projection)   16384  32.0  65.54  240       273

2. One accelerator
Rubin: 288 GB / 36 GB = 8 stacks, 2.75 TB/s each, 10.7 Gb/s per pin
Rubin Ultra as shown, 16 stacks: 1024 GB, 57 TB/s at 14 Gb/s per pin
Rubin Ultra as reported, 8 stacks: 384 GB, 29 TB/s at 14 Gb/s per pin

3. Tokens per second, one stream, 70 GB of weights
H100                 48
Rubin               314
8 stacks HBM4E      410
16 stacks HBM4E     819

4. Other tiers
SOCAMM2 (per CPU)   2000 GB  1.2 TB/s   0.6 sweeps/s
HBF stack (draft)    512 GB  3.0 TB/s   5.9 sweeps/s

5. Wafer trade (GB out per 100 wafers, ordinary DRAM = 1 GB unit per wafer)
ratio 3, 10% of wafers to HBM: ordinary 90, HBM 3.3, total 93.3
ratio 3, 30% of wafers to HBM: ordinary 70, HBM 10.0, total 80.0
ratio 3, 50% of wafers to HBM: ordinary 50, HBM 16.7, total 66.7
ratio 4, 10% of wafers to HBM: ordinary 90, HBM 2.5, total 92.5
ratio 4, 30% of wafers to HBM: ordinary 70, HBM 7.5, total 77.5
ratio 4, 50% of wafers to HBM: ordinary 50, HBM 12.5, total 62.5
```

Walking through it:

1. **One stack.** Bandwidth is pins × speed ÷ 8. The last column, sweeps per second, is bandwidth divided by capacity: how many times per second the whole stack can be read. It is a ceiling on tokens per second for a model that fills the stack.
2. **Sweeps barely moved for years.** From HBM2 to the HBM4 standard the figure stays near 32 to 38, because capacity grew as fast as bandwidth. Shipping HBM4 jumps to 83 because pins doubled while stacks stayed at 36 GB.
3. **One accelerator.** Rubin's published totals fit eight 36 GB stacks at 2.75 TB/s each, or about 10.7 Gb/s per pin. That is close to the 11 Gb/s class of shipping HBM4, which suggests the published 22 TB/s is roughly eight stacks at full speed.
4. **Rubin Ultra, two versions.** Sixteen 64 GB stacks give the 1 TB that NVIDIA showed. Eight 48 GB stacks, an assumed size for the reported smaller design, give 384 GB. The bandwidth figures assume Samsung's 14 Gb/s rating.
5. **Tokens per second.** For 70 GB of weights and one stream, the ceiling rises from 48 on an H100 to 314 on Rubin. These are upper bounds. Real engines reach a fraction of them, and batching shares each pass between many streams.
6. **Other tiers.** SOCAMM2 and HBF hold far more but can be swept less than once, or about six times, per second. That is why they hold waiting data and not the weights being read for every token.
7. **Wafer trade.** With a trade ratio of 3 or 4, moving 30% of wafers to HBM removes 30% of ordinary DRAM output and cuts total gigabytes by 20% or more. That is the mechanism by which accelerator demand raised prices for all memory.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| More pins per stack | Bandwidth without faster signalling | Die area lost to vertical wires; fewer gigabytes per wafer |
| Faster pins | Bandwidth without more wires | Power; harder base-die circuits |
| Taller stacks | Capacity per stack | Thinner dies, heat, yield |
| Hybrid bonding | Height, pin density and heat flow | Yield risk and new equipment |
| Custom HBM | More compute area on the processor; lower interface power | Parts no longer interchangeable; added dependence on a foundry |
| Fewer, smaller stacks per chip | Easier packaging and supply | Less memory and bandwidth than the slide promised |
| Cheaper memory (GDDR7, LPDDR) | Cost, power, availability | Too slow for bandwidth-bound decoding |

## Common confusions

**"HBM4's standard says 2 TB/s, so HBM4 stacks deliver 2 TB/s."** The standard sets a floor for interoperability. Shipping stacks run at 11 Gb/s per pin and above, which is about 2.8 to 3.3 TB/s.

**"More layers means more bandwidth."** Layers add capacity. Bandwidth comes from the number and speed of pins on the interface, which is the same whether the stack has 8 layers or 16.

**"A newer generation always means a bigger stack."** SK hynix's first HBM4E part in production holds 32 GB, less than a 36 GB HBM4 stack. Buyers are choosing bandwidth and yield over capacity per stack.

**"The roadmap says 1 TB, so the chip will have 1 TB."** Rubin Ultra was reported to have been cut from 16 stacks to 8 within months of being shown. Treat capacities on future chips as provisional.

**"HBM is just DRAM, so the shortage will ease as fast as any memory cycle."** HBM takes three to four times the wafer capacity per gigabyte, needs advanced packaging on top, and new factories take years.

**"Custom HBM is a new kind of memory cell."** The memory dies are unchanged. What changes is the logic die underneath them and who designs it.

## Related concepts

- [Memory technology](../01-compute-fundamentals/memory-technology.md): how DRAM, HBM, SRAM and flash work, and the capacity tiers.
- [NVIDIA GPU generations](nvidia-gpu-generations.md): how much memory each generation carries.
- [Inference-specialised chips](inference-specialised-chips.md): designs that replace HBM with on-chip SRAM.
- [GPU architecture and the roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): why bandwidth, not arithmetic, limits decoding.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): tokens per second from bandwidth and model size.
- [KV cache compression and tiering](../02-inference-optimisation/kv-cache-compression-and-tiering.md): what the slower tiers are used for.
- [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md): the other supply limit.
- [Inference economics](../05-serving-systems/inference-economics.md): how memory prices feed into cost per token.

## Sources

- JEDEC (2025), [JEDEC and Industry Leaders Collaborate to Release JESD270-4 HBM4 Standard](https://www.jedec.org/news/pressreleases/jedec%C2%AE-and-industry-leaders-collaborate-release-jesd270-4-hbm4-standard-advancing)
- Wikipedia contributors, [High Bandwidth Memory](https://en.wikipedia.org/wiki/High_Bandwidth_Memory), read December 2026
- Sperling, Semiconductor Engineering (2026), [Issues Stack Up With More HBM Layers](https://semiengineering.com/issues-stack-up-with-more-hbm-layers/)
- Downing, Tom's Hardware (2026), [Samsung reportedly fast-tracks 48GB HBM4E to March 2027](https://www.tomshardware.com/pc-components/dram/samsung-reportedly-fast-tracks-48gb-hbm4e-to-march-2027-second-straight-head-start-over-sk-hynix-despite-nvidias-reported-rubin-ultra-cuts)
- Hostry Engineering (2026), [SK hynix HBM4E in mass production, company says; no customer named](https://hostry.com/blog/sk-hynix-hbm4e-mass-production/) (secondary summary of a press release)
- ChipDecoder (2026), [What is custom HBM? Why AI chipmakers want memory built to order](https://chipdecoder.com/analysis/articles/what-is-custom-hbm) (secondary source)
- Wccftech (2025), [SK hynix's Roadmap Positions HBM5/HBM5E, GDDR7-Next, DDR6 and 400+ Layer 4D NAND in 2029-2031](https://wccftech.com/sk-hynixs-roadmap-hbm5-hbm5e-gddr7-next-ddr6-400-layer-4d-nand-2029-2031)
- TrendForce (2026), [TSMC Pushes Back on 3D DRAM Rumors: Three Memory Plays Where It Still Has a Say](https://www.trendforce.com/news/2026/11/13/news-tsmc-pushes-back-on-3d-dram-rumors-three-memory-plays-where-it-still-has-a-say/)
- MLQ.ai Academy (2026), [Stacking HBM: MR-MUF, TC-NCF and hybrid bonding](https://mlq.ai/academy/advanced-packaging-and-hbm-memory/hbm-stacking-mr-muf-tc-ncf-and-hybrid-bonding/) (teaching article)
- Chen, Lofrano, Akhunov et al. (2026), [Beyond HBM-on-GPU: Thermal Design Envelope for 3D Volumetric DRAM-on-GPU Integration](https://arxiv.org/pdf/2609.24343)
- TechPowerUp (2025), [Next-Gen HBM4 to HBM8: Toward Multi-Terabyte Memory on 15,000 W Accelerators](https://www.techpowerup.com/338048/next-gen-hbm4-to-hbm8-toward-multi-terabyte-memory-on-15-000-w-accelerators) (report of an academic roadmap)
- Shilov, Tom's Hardware (2025), [Nvidia's Vera Rubin platform in depth](https://www.tomshardware.com/pc-components/gpus/nvidias-vera-rubin-platform-in-depth-inside-nvidias-most-complex-ai-and-hpc-platform-to-date)
- Shilov, Tom's Hardware (2026), [Nvidia removes Rubin CPX accelerators from its roadmap](https://www.tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed)
- Shivakumar, Wessner and Howell, CSIS (2026), [Beyond the Memory Cycle: AI, HBM, and the New Semiconductor Shortage](https://www.csis.org/analysis/beyond-memory-cycle-ai-hbm-and-new-semiconductor-shortage)
- McEachran, ITPro (2026), [The great memory crunch: how enterprises can navigate the DRAM shortage in 2027](https://www.itpro.com/hardware/components/the-great-memory-crunch-how-enterprises-can-navigate-the-dram-shortage-in-2027)
