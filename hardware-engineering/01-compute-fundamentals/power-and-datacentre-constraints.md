# Power and datacentre constraints

## In one sentence

The limit on how much AI computation can be built is increasingly electricity: how much power a site can get, how densely it can be delivered to racks of chips, and how the resulting heat is removed, which makes tokens per watt as important as tokens per second.

Figures are as published by December 2026.

## Why it matters

- A modern AI rack draws around 200 kW in the floor space of a wardrobe. Most existing datacentres cannot host one.
- New sites wait years for grid connections. Power, not chips, often sets the pace.
- When a site's power is fixed, the only way to produce more tokens is to produce more per watt.
- Energy per query is a public question, and the published answers differ by a factor of ten depending on what is counted.

## The units

| Quantity | Unit | Scale |
|---|---|---|
| Power: the rate of energy use | Watt (W) | A current datacentre GPU: about 2 kW. A rack: 100 to 230 kW. A large site: 100 MW to over 1 GW |
| Energy: power over time | Watt-hour (Wh) | A chat query: under 1 Wh. The world's datacentres: hundreds of TWh per year |

One kilowatt running for one hour is one kilowatt-hour (kWh). Electricity is sold by the kWh.

## Power density: the rack

A **rack** is the cabinet that holds servers. AI racks have grown from tens of kilowatts to hundreds.

| Rack | Power |
|---|---|
| Typical datacentre rack (per Vertiv) | Over 20 kW, heading to 50 kW |
| NVIDIA GB200 NVL72 | About 120 kW |
| NVIDIA GB300 NVL72 | 135 kW, 155 kW peak |
| NVIDIA Vera Rubin NVL72 | 187 kW or 227 kW, depending on setting |
| Planned for 2027 | Up to 1 MW |

The NVIDIA rack figures are from a [secondary summary](https://www.amcompute.com/insights/vera-rubin-power-and-cooling) of NVIDIA's documents, which I have not checked against the originals. The 1 MW figure is [NVIDIA's own](https://developer.nvidia.com/blog/nvidia-800-v-hvdc-architecture-will-power-the-next-generation-of-ai-factories/).

![Diagram: the front of a GB200 NVL72 rack from top to bottom, with 10 compute trays above and 8 below 9 NVLink switch trays, between power shelves. One compute tray is opened to show 4 GPUs, 2 CPUs and 4 network cards, with a link from each GPU to every switch tray](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/rack-scale-unit.svg)

Diagram: what shares the roughly 120 kW of a GB200 NVL72 rack, seen from the front. There are 72 GPUs and 36 CPUs in 18 compute trays, nine switch trays that join the GPUs (yellow), and eight power shelves. One compute tray is opened on the right. [Cluster networking](../06-hardware-landscape/cluster-networking.md#the-rack-as-the-scale-up-unit) explains the links. Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

### Why so dense

Spreading the chips out would be easier to power and cool. Two things push the other way.

- **Chips draw more.** A Rubin GPU is listed at about 2,300 W.
- **Chips must sit close together.** The fastest links between GPUs are copper cables that work over only a metre or two. Packing 72 GPUs into one rack keeps them within reach. See [interconnects](interconnects.md).

### The mismatch with existing buildings

The same summary reports that only 13% of datacentres in a 2026 industry survey had any rack above 50 kW. A rack of nearly 200 kW needs purpose-built power and cooling.

It also changes what a site holds. A fixed 10 MW of IT power takes 83 racks at 120 kW but only 53 at 187 kW. The building is sized by megawatts, not by floor area.

## Delivering the power

Electrical power is voltage times current. For a fixed power, a low voltage means a high current, and high current needs thick copper.

- Racks today distribute power internally at 54 volts.
- At 1 MW, that would need up to 200 kg of copper busbar in a single rack, by NVIDIA's estimate.
- The planned answer is to distribute at 800 volts DC, converting down only next to the chips. NVIDIA states 45% less copper than current distribution and up to 5% better end-to-end efficiency, arriving with its 2027 racks.

The code below shows the currents: 1 MW at 54 V is over 18,000 amps. At 800 V it is 1,250.

![Diagram: the path of electricity from the building's supply to the chips of a 1 MW rack, drawn twice. At 54 volts a thick bar inside the rack carries 18,519 amps between two converters. At 800 volts the first converter stands outside the rack, and a thin line carries 1,250 amps to a second converter beside the chips](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/power-path.svg)

Diagram: both rows deliver the same megawatt. The thickness of the yellow bar is its current, to scale: at 800 volts it is about fifteen times thinner. The first conversion then happens outside the rack, at the edge of the site in NVIDIA's plan. The grey arrows are not to scale. The voltage inside a chip is so low that the last short stretch carries a far larger current in both rows. Source: [power_and_datacentre_constraints_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/power_and_datacentre_constraints_diagrams.py).

## Removing the heat

Every watt that goes into a chip comes out as heat. A 187 kW rack is a 187 kW heater.

### Why air stopped working

Air carries little heat per litre. Cooling 187 kW with air would need about ten cubic metres every second through one rack (my arithmetic, in the code below). Water carries the same heat in under five litres per second.

### The options

| Method | How it works | Notes |
|---|---|---|
| Air | Fans push chilled air through the servers | Fine at low density |
| Rear-door heat exchanger | A liquid-cooled radiator replaces the rack's back door | Works alongside air cooling |
| Direct-to-chip | Cold plates sit on the hot components, with liquid piped through them | Removes about 70 to 75% of the heat. Air handles the rest |
| Immersion | Whole servers sit in a bath of non-conducting liquid | No air cooling needed |

These descriptions follow [Vertiv](https://www.vertiv.com/en-us/solutions/learn-about/liquid-cooling-options-for-data-centers/), a cooling vendor.

Current AI racks use direct-to-chip cooling, and more thoroughly than the general figure above: the secondary summary puts the liquid share for Vera Rubin racks at about 96%.

### Warm water

The coolant does not need to be cold. Chips run hot, so liquid at 45°C still cools them.

This matters because warm coolant can be cooled again by outside air in many climates, without energy-hungry chillers. The summary reports Vera Rubin racks taking coolant at up to 45°C and returning it at about 55°C.

### PUE: the overhead measure

**Power usage effectiveness** is total site energy divided by the energy that reaches the IT equipment.

- A PUE of 1.0 would mean no overhead at all.
- A PUE of 1.5 means half as much again goes on cooling, power conversion and lighting.
- An industry survey put the 2025 average at 1.54. Google reports 1.09 for its own fleet ([Google](https://datacenters.google/efficiency/), read December 2026).
- The industry average has barely moved since about 2020 ([Uptime Institute, 2023](https://journal.uptimeinstitute.com/global-pues-are-they-going-anywhere/)).

PUE says nothing about how efficiently the IT equipment itself is used. A site full of idle GPUs can have an excellent PUE.

## The scale of it

| Measure | Figure | Source |
|---|---|---|
| World datacentre electricity, 2025 | 485 TWh, up 17% in a year | IEA |
| AI-focused datacentres, 2025 | Up 50% in a year | IEA |
| World datacentres, 2030 projection | About 950 TWh, around 3% of world electricity | IEA |
| US datacentres, 2023 | 176 TWh, 4.4% of US electricity | LBNL |
| US datacentres, 2028 projection | 325 to 580 TWh, 6.7 to 12.0% | LBNL |

Sources: [IEA (2026)](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary) and [Shehabi et al. (2024)](https://eta-publications.lbl.gov/sites/default/files/2024-12/lbnl-2024-united-states-data-center-energy-usage-report.pdf).

Three points of interpretation:

- Globally the share is modest. Locally it is not: datacentres cluster, and a region can see a large fraction of its supply taken.
- The IEA expects AI-focused sites to triple their consumption between 2025 and 2030.
- The constraint is speed. The IEA lists tight supply of gas turbines and transformers, slow grid connections, and chip supply as bottlenecks ([IEA, 2026](https://www.iea.org/news/data-centre-electricity-use-surged-in-2025-even-with-tightening-bottlenecks-driving-a-scramble-for-solutions)). Some developers are building their own gas generation on site as a result.

## Energy per query

### What has been measured

| Source | Figure | What is counted |
|---|---|---|
| Google, 2025 | 0.24 Wh for the median text prompt | Accelerators, host machines, idle capacity, site overhead |
| OpenAI, July 2026 | 0.33 Wh median. 2.9 Wh mean. 2.7 Wh at the 90th percentile | Accelerators, CPUs, memory, networking, idle capacity, site overhead |
| Oviedo et al., 2026 | 0.31 Wh median, modelled. 3.91 Wh for long reasoning queries | A modelled H100 deployment of open models |

Sources: [Elsworth et al. (2025)](https://arxiv.org/abs/2508.15734), [OpenAI (2026)](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf) and [Oviedo et al. (2026)](https://www.cell.com/joule/pdfExtended/S2542-4351(26)00114-5). The first two are companies measuring themselves.

For scale, OpenAI compares 0.33 Wh to about 15 seconds of television.

### Why the median misleads

In OpenAI's data the mean is nearly nine times the median. A minority of long, hard requests uses most of the energy.

- A modelling study finds the top 10% of requests account for 57.8% of the electricity, and that multiplying a typical-query figure by the number of visible prompts misses 70 to 93% of the total ([Garland and Heneghan, 2026](https://arxiv.org/html/2611.31960v1)).
- Reasoning models and agents are the cause. One agent task can involve dozens of model calls that no user sees. See [reasoning models](../../theory/04-generation/reasoning-models-and-test-time-compute.md).

The median describes a typical chat message. The mean, times the number of queries, describes the electricity bill.

### Why boundaries matter

Estimates differ by what they include.

- **Accelerator only.** The GPU's draw while serving the request.
- **Whole machine.** Adds the CPU, memory and networking.
- **Idle capacity.** Machines kept ready for peaks. In Google's measurement idle machines account for 10% of the per-prompt figure, as summarised by [Bahi (2026)](https://arxiv.org/html/2610.39846).
- **Site overhead.** Multiply by PUE.

A benchmark on one busy GPU therefore understates production energy.

![Diagram: four nested boxes around one request, each wider than the last. Accelerator only: 58% of the energy, 0.14 Wh. Adding the whole machine, CPU and memory: 24% more, 0.20 Wh. Adding idle capacity, machines kept ready: 10% more, 0.22 Wh. Adding site overhead, cooling and power conversion: 8% more, 0.24 Wh](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/energy-boundaries.svg)

Diagram: the same prompt costs 0.14 or 0.24 Wh, depending on where the line is drawn (yellow). The figures are Google's for its median text prompt, and the shares are from figure 3 of [Elsworth et al. (2025)](https://arxiv.org/abs/2508.15734). The two middle totals are my sums. Google leaves out networking between machines, which it calls negligible. The widths of the boxes are to scale, and their heights are not. Source: [power_and_datacentre_constraints_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/power_and_datacentre_constraints_diagrams.py).

### Which tokens cost energy

Output tokens cost far more than input tokens, and cached input costs least. One analyst's per-token factors, collected in the same database, put the ratio at 50 to 10 to 1.

This follows from how inference works: output tokens are generated one at a time, input tokens are processed in parallel, and cached tokens skip computation. See [inference arithmetic](../02-inference-optimisation/inference-arithmetic.md) and [prompt and prefix caching](../02-inference-optimisation/prompt-and-prefix-caching.md).

### The trend

Per-query energy is falling quickly while total energy rises.

- Google reports a 33-fold reduction for the median prompt over one year.
- OpenAI reports mean energy per query falling 27% between March and July 2026, while tokens per query rose.
- Oviedo et al. estimate a further 8 to 20 times is achievable from better models, serving and hardware.

Usage is growing faster than efficiency.

## Cost per token

Electricity is a small part of what a token costs. With the analyst factors and an assumed price of 8 US cents per kWh, a million output tokens use about 16 cents of electricity (my arithmetic). Hardware dominates the bill.

Power matters anyway, for a different reason: it is the fixed quantity.

- A site has a set number of megawatts. That caps how many chips it can run.
- Revenue is tokens sold. So revenue per site is proportional to **tokens per watt**.
- Vendors now lead with this number. NVIDIA claims up to ten times the inference throughput per watt for Vera Rubin over its predecessor. That is a vendor claim.

Every optimisation elsewhere in this corpus that raises tokens per second on the same hardware, such as batching, quantisation and caching, raises tokens per watt as well. The full cost model is in [inference economics](../05-serving-systems/inference-economics.md).

## The arithmetic in code

```python
# 1. How many racks fit in a fixed power budget?
SITE_MW = 10                                    # power available for IT equipment
racks = [("GB200 NVL72", 120), ("Vera Rubin NVL72, MaxQ", 187), ("Vera Rubin NVL72, MaxP", 227)]
print("1. Racks in 10 MW of IT power, and total draw at two PUE values")
for name, kw in racks:
    n = SITE_MW * 1000 // kw
    print(f"   {name:<24} {kw:>4} kW  -> {n:>3} racks")
for pue in (1.09, 1.54):
    print(f"   PUE {pue}: site draws {SITE_MW * pue:.1f} MW, of which {SITE_MW * (pue - 1):.1f} MW is overhead")

# 2. Current needed to deliver rack power at two voltages (I = P / V).
print("\n2. Current into a rack")
for rack_kw in (120, 1000):
    for volts in (54, 800):
        print(f"   {rack_kw:>5} kW at {volts:>3} V -> {rack_kw * 1000 / volts:>8,.0f} A")

# 3. Coolant needed to carry the heat away: flow = power / (heat capacity x temperature rise).
print("\n3. Removing 187 kW of heat")
P = 187_000                                      # watts
water = P / (4186 * 10)                          # kg/s, water warming by 10 C
air = P / (1005 * 15)                            # kg/s, air warming by 15 C
print(f"   water, 10 C rise: {water:.1f} kg/s = {water * 60:,.0f} litres per minute")
print(f"   air,   15 C rise: {air:.1f} kg/s = {air / 1.2:,.1f} cubic metres per second")

# 4. Energy of a query from per-token factors (Wh per million tokens; one analyst estimate).
WH_OUT, WH_IN, WH_CACHED = 1950, 390, 39
queries = [                                      # fresh input, cached input, output tokens
    ("short chat answer",        500,        0,     300),
    ("long answer, big prompt",  8_000,      0,     1_500),
    ("reasoning, 5k thinking",   2_000,      0,     6_000),
    ("agent task, 40 calls",     40_000,     1_600_000, 30_000),
]
PRICE_PER_KWH = 0.08                             # assumed electricity price, US dollars
print("\n4. Energy and electricity cost per query")
for name, fresh, cached, out in queries:
    wh = (fresh * WH_IN + cached * WH_CACHED + out * WH_OUT) / 1e6
    print(f"   {name:<26} {wh:>7.2f} Wh   ${wh / 1000 * PRICE_PER_KWH:.6f}")
print(f"   electricity per million output tokens: ${WH_OUT / 1000 * PRICE_PER_KWH:.3f}")
```

Output:

```text
1. Racks in 10 MW of IT power, and total draw at two PUE values
   GB200 NVL72               120 kW  ->  83 racks
   Vera Rubin NVL72, MaxQ    187 kW  ->  53 racks
   Vera Rubin NVL72, MaxP    227 kW  ->  44 racks
   PUE 1.09: site draws 10.9 MW, of which 0.9 MW is overhead
   PUE 1.54: site draws 15.4 MW, of which 5.4 MW is overhead

2. Current into a rack
     120 kW at  54 V ->    2,222 A
     120 kW at 800 V ->      150 A
    1000 kW at  54 V ->   18,519 A
    1000 kW at 800 V ->    1,250 A

3. Removing 187 kW of heat
   water, 10 C rise: 4.5 kg/s = 268 litres per minute
   air,   15 C rise: 12.4 kg/s = 10.3 cubic metres per second

4. Energy and electricity cost per query
   short chat answer             0.78 Wh   $0.000062
   long answer, big prompt       6.04 Wh   $0.000484
   reasoning, 5k thinking       12.48 Wh   $0.000998
   agent task, 40 calls        136.50 Wh   $0.010920
   electricity per million output tokens: $0.156
```

Walking through it:

1. Part 1 divides 10 MW of IT power by each rack's draw. Newer racks are fewer, because each uses more.
2. The PUE lines show the overhead. At 1.09 the site draws 10.9 MW. At 1.54 it draws 15.4 MW for the same computing.
3. Part 2 applies current = power ÷ voltage. A 120 kW rack at 54 V already carries over 2,000 amps. A 1 MW rack would carry 18,500. At 800 V the same megawatt needs 1,250.
4. Part 3 uses flow = power ÷ (heat capacity × temperature rise). Water holds about four times as much heat per kilogram as air and is about 800 times denser.
5. So 187 kW needs 268 litres of water a minute, or over ten cubic metres of air a second. The real coolant is a water mixture, so treat the figure as approximate.
6. Part 4 prices four kinds of request using per-token energy factors: 1,950 Wh per million output tokens, 390 for fresh input, 39 for cached input.
7. The short answer comes to under 1 Wh. The agent task, with 40 calls that each re-read a cached 40,000-token context, comes to over 100 Wh.
8. The last line is the electricity cost of a million output tokens at the assumed price.

The per-token factors are one analyst's estimate for coding agents, not a measurement, and they run higher than the fleet medians above. The request shapes are mine. Use the ratios between rows, not the absolute values.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Denser racks | Short, fast copper links between chips | Liquid cooling; few buildings can host them |
| Liquid cooling | Handles high density; lower overhead | Plumbing, leak risk, retrofit cost |
| Warm coolant | Little or no chiller energy | Chips run closer to their limits |
| 800 V distribution | Less copper, lower losses | New equipment and safety practice |
| Running chips at a power cap | More chips per megawatt | Lower speed per chip |
| On-site generation | Avoids the grid queue | Fuel cost and emissions |
| Larger batches, higher utilisation | More tokens per watt | Higher latency |

## Common confusions

- **"Chips are the only bottleneck."** The IEA lists grid connections, transformers and gas turbines alongside chips.
- **"A query uses about 0.3 Wh, so multiply by the number of queries."** That is the median. The mean is several times higher.
- **"Energy per query figures are comparable."** They depend on the boundary: accelerator only, whole machine, idle capacity, site overhead.
- **"A low PUE means an efficient datacentre."** It means low overhead. It says nothing about idle machines.
- **"Liquid cooling means cold water."** Current designs use coolant at up to 45°C.
- **"Electricity is the main cost of a token."** Hardware is. Electricity is the main limit on how much hardware can run.
- **"Efficiency gains will reduce total energy use."** So far usage has grown faster.

## Related concepts

- [GPU architecture and the roofline model](gpu-architecture-and-roofline.md): what the watts buy.
- [Interconnects](interconnects.md): why racks are dense.
- [Other accelerators](other-accelerators.md): chips sold on performance per watt.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): why output tokens cost more.
- [Batching and paged attention](../02-inference-optimisation/batching-and-paged-attention.md): utilisation, and so tokens per watt.
- [Quantisation](../02-inference-optimisation/quantisation.md): fewer bytes moved per token.
- [Inference economics](../05-serving-systems/inference-economics.md): the full cost per token.
- [Cluster networking](../06-hardware-landscape/cluster-networking.md): the other half of datacentre design.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): rack power by generation.
- [Reasoning models and test-time compute](../../theory/04-generation/reasoning-models-and-test-time-compute.md): where the long tail of energy comes from.
- [Memory roadmap](../06-hardware-landscape/memory-roadmap.md): memory supply, the other limit on building accelerators.

## Sources

- IEA (2026), [Key Questions on Energy and AI: executive summary](https://www.iea.org/reports/key-questions-on-energy-and-ai/executive-summary)
- IEA (2026), [Data centre electricity use surged in 2025, even with tightening bottlenecks driving a scramble for solutions](https://www.iea.org/news/data-centre-electricity-use-surged-in-2025-even-with-tightening-bottlenecks-driving-a-scramble-for-solutions)
- Shehabi et al., Lawrence Berkeley National Laboratory (2024), [2024 United States Data Center Energy Usage Report](https://eta-publications.lbl.gov/sites/default/files/2024-12/lbnl-2024-united-states-data-center-energy-usage-report.pdf)
- Elsworth et al., Google (2025), [Measuring the environmental impact of delivering AI at Google Scale](https://arxiv.org/abs/2508.15734)
- OpenAI (2026), [Inference Water and Energy Use](https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf)
- Oviedo et al. (2026), [Energy use of AI inference, efficiency pathways, and test-time scaling](https://www.cell.com/joule/pdfExtended/S2542-4351(26)00114-5)
- Garland and Heneghan (2026), [Typical-query energy figures mislead institutional AI electricity demand](https://arxiv.org/html/2611.31960v1)
- Bahi (2026), [TokWatt: an open, boundary-annotated database of AI inference energy, from chat answers to agents](https://arxiv.org/html/2610.39846)
- Google, [Power usage effectiveness](https://datacenters.google/efficiency/) (read December 2026)
- Bizo, Uptime Institute (2023), [Global PUEs: are they going anywhere?](https://journal.uptimeinstitute.com/global-pues-are-they-going-anywhere/)
- Vertiv, [Liquid cooling options for data centers](https://www.vertiv.com/en-us/solutions/learn-about/liquid-cooling-options-for-data-centers/) (read December 2026)
- NVIDIA (2025), [NVIDIA 800 VDC architecture will power the next generation of AI factories](https://developer.nvidia.com/blog/nvidia-800-v-hvdc-architecture-will-power-the-next-generation-of-ai-factories/)
- NVIDIA (2026), [NVIDIA Vera Rubin Opens Agentic AI Frontier](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)
- AMC (2026), [Vera Rubin power and cooling](https://www.amcompute.com/insights/vera-rubin-power-and-cooling)
