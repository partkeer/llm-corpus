# Inference-specialised chips

Status: this is a landscape note, written as of December 2026. Almost every performance figure here is vendor-reported. Where an independent measurement exists it is named.

## In one sentence

Inference-specialised chips give up some of a GPU's flexibility, most often by keeping the model's weights in fast memory on the chip itself, so that one user's tokens arrive many times faster, at the price of small capacity, high capital cost and a narrower range of models.

## Why it matters

- **Speed for one user has a hard limit on GPUs.** Each generated token needs one pass over the weights, and a GPU's memory can only be read so fast.
- **Agents made that limit visible.** A coding agent that emits thousands of hidden reasoning tokens per step is waiting on single-stream speed, not on total throughput.
- **These chips are now mainstream.** In 2026 NVIDIA began shipping racks of Groq-designed processors, and OpenAI serves a model on Cerebras hardware.
- **The claims are hard to compare.** Tokens per second per user, per rack and per megawatt measure different things, and most numbers come from the seller.

This note goes deeper than the overview in [Other accelerators](../01-compute-fundamentals/other-accelerators.md), which introduces the main companies.

## The problem these chips attack

Generation is **memory-bound**. To produce one token, the processor must read every weight once. See [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md).

- A 70-billion-parameter model at 8 bits per weight is 70 GB.
- An H100 reads its memory at 3.35 TB/s.
- One pass therefore takes about 21 ms, so one user gets at most 48 tokens per second ([Ali et al., 2026](https://arxiv.org/html/2610.07094v1)).

A GPU's arithmetic units are mostly idle while this happens. GPUs recover by **batching**: one pass over the weights serves many users at once. That raises total throughput. It does nothing for the speed any one user sees.

### The balance point

Every chip has a **balance point**: its peak arithmetic rate divided by its memory bandwidth, in operations per byte. A workload that needs fewer operations per byte than that is limited by memory.

- An H100 at 8 bits balances near 300 operations per byte.
- Decoding for a handful of users needs only a few operations per byte.

So a GPU is built for a workload about a hundred times more arithmetic-heavy than single-user decoding. Batching hundreds of users closes the gap. An inference-specialised chip closes it from the other side, by raising bandwidth until the balance point sits where decoding actually is.

![Diagram: a logarithmic axis of operations per byte. Decoding for 1 user sits at 2 and the H100 at about 300, 148 times apart. A batching arrow moves the work right to 148 users, and a faster memory arrow points left towards four chips with weights in on-chip SRAM, between 2.4 and 16. Rubin lies far to the right](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/balance-points.svg)

Diagram: the balance point of six chips, with decoding for one user at 8 bits on the left. The gap to the H100 (yellow) can be closed by moving the work right or the chip left. The figures come from the worked example below. Each chip is shown at the precision quoted there, from 4 to 16 bits, and the Cerebras point is an upper estimate. Source: [inference_specialised_chips_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/inference_specialised_chips_diagrams.py).

## The main idea: weights in on-chip SRAM

**SRAM** is the fast memory built from ordinary transistors on the processor itself. See [Memory technology](../01-compute-fundamentals/memory-technology.md).

- **Why it is fast.** The memory sits beside the arithmetic. No data crosses a package boundary. The survey by Ali et al. puts on-chip SRAM bandwidth at 100 to 10,000 TB/s, against 3.35 TB/s for an H100.
- **Why it is small.** SRAM takes far more silicon per bit than DRAM. A chip holds megabytes to a few gigabytes, not hundreds of gigabytes.

![Diagram: seven chips placed by memory per chip and by how fast it can be read, both on logarithmic scales. Four HBM chips sit close together, from 80 to 288 GB and 3 to 9 TB/s. The Cerebras wafer has 44 GB but reads it at 21,000 TB/s. The Groq chip has only 0.23 GB, at 80 TB/s. The Apple laptop chip has 128 GB at 0.6 TB/s. A line at 40 GB separates the Groq chip from the other six](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/capacity-and-bandwidth.svg)

Diagram: the trade in one picture. The two chips that keep weights in on-chip SRAM (violet) read them far faster than the chips with HBM (blue), but hold less. A 40 GB model (yellow) just fits on one Cerebras wafer and has to be spread over 174 of Groq's first chip. One mark up is a factor of 100, and one mark across a factor of 10. [Other accelerators](../01-compute-fundamentals/other-accelerators.md) compares the same chips in more detail. Source: [other_accelerators_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/other_accelerators_diagrams.py).

Everything else follows from that trade. The designs differ in how they get enough capacity.

| Approach | How it gets capacity | Example |
|---|---|---|
| One enormous chip | Use a whole wafer | Cerebras |
| Many small chips | Link hundreds in a rack | Groq, now NVIDIA |
| Tiers of memory | Small fast memory backed by larger slow memory | SambaNova, d-Matrix |
| Fix the model in silicon | Store weights in the chip's wiring | Taalas |

![Diagram: five side views that show where the weights sit. Beside the processor in an H100, 80 GB at 3.35 TB/s. Between the cores of a wafer, 44 GB at 21,000 TB/s. In 256 linked chips, 128 GB at 150 TB/s per chip. In two tiers, 2 GB at 150 TB/s and 256 GB at 0.4 TB/s. In the wiring, one 8B model](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/where-weights-sit.svg)

Diagram: five designs seen from the side, not to scale, with the weights in yellow. The closer they sit to the arithmetic, the faster they are read and the fewer fit on one chip. Only 8 of the 256 linked chips are drawn. The other parts of each chip are left out. The sources of this note give no reading speed for weights fixed in the wiring. Source: [inference_specialised_chips_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/inference_specialised_chips_diagrams.py).

## Wafer-scale: one very large chip

Cerebras uses an entire silicon wafer as a single chip.

- **Memory**: 44 GB of SRAM spread across the wafer beside 900,000 cores, with 21 PB/s of total bandwidth, as stated by Cerebras ([Cerebras, 2026](https://www.cerebras.ai/blog/how-cerebras-serves-gpt-5-6-sol-at-up-to-750-tokens-per-second)).
- **Defects**: a wafer always has some. The design has redundant cores and routing, and works around faulty ones ([Cerebras](https://www.cerebras.ai/chip), read December 2026).

### How a large model is served

44 GB does not hold a large model, so the model is split.

1. The model is cut at layer boundaries into consecutive groups of layers.
2. Each group is assigned to one wafer, which keeps those layers' weights in its own SRAM.
3. For every token, the activation passes from one wafer to the next, like a production line.
4. The last wafer emits the token, and the line runs again.

Only activations move between wafers. They are tiny compared with the weights.

Cerebras reports that this serves OpenAI's GPT-5.6 Sol at up to 750 tokens per second, with the same weights and precision as the standard endpoint. It also reports that a sample of professional tasks completed 5.6 times faster. Both are the vendor's figures, and its post notes that results vary with workload.

The survey's table also lists a three-wafer successor announced in August 2026. I have not checked that against Cerebras's own announcement.

## Many small chips: the LPU

Groq's Language Processing Unit (LPU) takes the opposite route: small chips, many of them.

- **Static scheduling.** The compiler decides in advance when every piece of data moves. The chip has no caches and makes no run-time decisions, so every run takes the same time.
- **Small memory.** The first generation held 230 MB of SRAM per chip. The current Groq 3 holds about 500 MB.
- **Many chips per model.** A 70B model spans hundreds of chips ([Ali et al., 2026](https://arxiv.org/html/2610.07094v1)).

### The NVIDIA version

NVIDIA licensed the design in late 2025 and ships it as the **Groq 3 LPX** rack.

- 256 LPUs per rack, with 128 GB of on-chip SRAM in total and 640 TB/s of bandwidth between chips ([Data Center Dynamics, 2026](https://www.datacenterdynamics.com/en/news/nvidia-updates-data-center-product-roadmap-following-lpu-launch-at-gtc-2026/)).
- Each LPU delivers 1.23 PFLOPS at 8 bits, which is 315 PFLOPS per rack ([Tom's Hardware, 2026](https://www.tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed)).
- It is sold as an addition to a GPU rack, not a replacement. NVIDIA describes GPUs and LPUs jointly computing every layer of the model for every output token ([NVIDIA, 2026](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)).
- NVIDIA announced full production in August 2026 and cites 3,400 output tokens per second on Gemma 4 31B with a 100,000-token context, measured by the benchmarking firm Artificial Analysis ([NVIDIA, 2026](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Groq-3-LPX-Now-in-Full-Production-With-World-Class-Speed-for-Agentic-AI/)).
- The roadmap lists a new LPU each year: LP35 in 2027 and LP40 in 2028.

NVIDIA's claim of "4x faster responsiveness" than the nearest alternative is not tied to a published test in the release.

## Tiers: a little fast memory, a lot of slow memory

A third group accepts that SRAM alone is too small and backs it with larger memories.

**SambaNova** combines SRAM, HBM and a large pool of ordinary DRAM on each chip. Its December 2026 release for the SN50 stresses deployment, not peak speed ([SambaNova, 2026](https://sambanova.ai/press/sambanova-sn50-is-the-number-1-air-cooled-ai-chip)).

- 20 kW per rack with standard air cooling.
- Over 200 output tokens per second per user on Kimi K3.1 Pro, in a test by Artificial Analysis in which NVIDIA B200 GPUs processed the prompt.
- The claim of three times the performance of any air-cooled GPU is the vendor's.

**d-Matrix** builds arithmetic into the memory array itself, which it calls digital in-memory compute ([d-Matrix, 2024](https://d-matrix.ai/pdf/d-Matrix-Corsair-Product-Brief-FINAL.pdf)).

- Each card has 2 GB of "performance memory" at 150 TB/s.
- It also has up to 256 GB of "capacity memory" at 400 GB/s, for large models that do not need the speed.
- A card draws 600 W and is air-cooled.

The two modes show the trade plainly. The same card is very fast for a model that fits in 2 GB and ordinary for one that does not.

## Fixing the model in silicon

The most extreme designs remove programmability itself.

### Hard-wiring the architecture

Etched announced a chip called Sohu in 2024 that builds the transformer's computation directly into the circuit, in place of a general-purpose engine. The weights remain loadable. The chip cannot run other kinds of model.

Its status is hard to verify. Two secondary sources, a [maintained summary on GitHub](https://github.com/Yufeng98/AI-datacenter/blob/main/chips/etched-sohu/summary.md) and a [company profile](https://thebenchmarque.com/articles/etched-company-profile), agree on the following as of late 2026.

- First silicon came back in the first half of 2026.
- A first system is running at one named customer, the trading firm Jane Street.
- No independent benchmark has been published.
- The performance figures from 2024 have not been restated for the real chip.
- The profile says the company has since moved away from its strict transformer-only pitch.

### Hard-wiring the weights

Taalas goes further and stores one model's weights in the chip's wiring ([EE Times, 2026](https://www.eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/)).

- Weights are held in **mask ROM**: read-only memory whose contents are set when the chip is manufactured.
- A small programmable SRAM holds fine-tuned adjustments and the KV cache.
- Its first chip, the HC1, runs Llama 3.1 8B at over 16,000 tokens per second per user, by the company's account. EE Times saw over 15,000 in a public demonstration.
- The chip uses about 250 W, so ten fit in an air-cooled server.
- A new model needs only two of the chip's manufacturing layers changed. Taalas says it can deliver a chip for a new model in two months.

The costs are stated just as plainly.

- **One model per chip.** When the model is replaced, the chip is obsolete. The founder told EE Times the idea assumes a customer will commit to one model for a year.
- **Aggressive quantisation.** Taalas says its version of the model is heavily quantised, so its output quality may differ from the original's.
- **Small models so far.** Larger models need many chips. Taalas's figures for a 671B model are simulations.

For scale, this corpus's [inference arithmetic](../02-inference-optimisation/inference-arithmetic.md) note puts one H100's single-user ceiling for the same 8B model at about 205 tokens per second.

## What specialisation removes

The designs can be placed on one line, by what is fixed before the chip ships.

| Design | Fixed in advance | Still flexible |
|---|---|---|
| GPU | Nothing | Any model, any workload |
| SRAM chip with a compiler (Cerebras, SambaNova) | Where memory sits | Any model that compiles and fits |
| Statically scheduled chip (LPU) | Memory, and the timing of every operation | Any model the compiler can schedule |
| Architecture-specific chip (Etched) | The transformer's structure | Weights |
| Model-specific chip (Taalas) | The weights | Small adjustments only |

Each step down buys speed or efficiency and narrows what the chip can run.

## Why they are paired with GPUs

In 2026 nearly every one of these chips is deployed beside GPUs. Three reasons.

- **Prompt processing is the opposite workload.** Reading a long prompt reuses each weight for every prompt token, so it is arithmetic-bound and suits a GPU. See [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md).
- **The KV cache is large.** Ali et al. estimate about 160 kB per token for a 70B model at 8 bits, so a 128,000-token context needs about 20 GB. That is more than any single chip's SRAM.
- **Capacity is scarce.** SRAM spent on a waiting conversation is SRAM not holding weights.

The resulting pattern is a GPU pool that reads prompts and holds context, and an SRAM pool that generates. The survey calls the SRAM chip "a natural partner" for a memory-rich GPU, not a replacement.

![Diagram: a router sends each request to one GPU in a pool of prefill workers and one in a pool of decode workers. A thick arrow between the two chosen GPUs carries the 10.5 GB KV cache of a 4,000-token prompt. Two bars show how long that takes: 3,355 ms over 25 Gb Ethernet and 210 ms over 400 Gb RDMA.](../../visuals/diagrams/hardware-engineering/05-serving-systems/split-pools.svg)

Diagram: the ordinary version of this split, with GPUs in both pools. The KV cache has to travel to the chips that write the answer (yellow). Most SRAM chips have no room for it, which is one reason the pattern above leaves the context on the GPUs. The 10.5 GB is for 16-bit values, with no sharing of keys and values between heads. That is 16 times more per token than the estimate above (my arithmetic). Source: [disaggregated_prefill_and_decode_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/disaggregated_prefill_and_decode_diagrams.py).

## What it costs

Speed for one user does not settle the economics. Ali et al. give a simple rule, in a model they label illustrative.

- Cost per token is proportional to capital cost divided by (useful throughput × utilisation).
- At equal utilisation, a specialised appliance beats a GPU server only if its throughput advantage is bigger than its capital-cost disadvantage.
- Utilisation decides the rest. An appliance used 30% of the time can cost more per token than GPUs used 80% of the time, however fast it is.

Two practical consequences.

- **Fast tokens are sold at a premium.** OpenAI's price list has an "Ultrafast" tier that will cost six times the standard rate for two models from March 2027 ([OpenAI](https://developers.openai.com/api/docs/pricing.md), read December 2026). The page does not say what hardware serves it.
- **Renting removes the utilisation risk.** Buying tokens from a provider turns the capital cost into a price per token. See [Inference economics](../05-serving-systems/inference-economics.md).

### Where speed pays for itself

The case for paying more is strongest for agents.

- An agent's task time is the sum of many generation steps, so single-stream speed multiplies through.
- The benefit stops when generation is faster than the tools the agent is waiting on.
- Reliability matters as much as speed. In the survey's model, a 2% failure rate per step cancels a twofold speed advantage for a 20-step agent.

These points are from one preprint's analysis and are a reasoned model, not measurements.

## Reading a claim

Six questions to ask of any headline number.

1. **Per user, or in total?** Tokens per second for one stream and for a whole rack differ by orders of magnitude.
2. **Which model, and how large?** 16,000 tokens per second on an 8B model says little about a 70B one.
3. **At what precision?** A heavily quantised model is a different model.
4. **How long was the context?** Long contexts stress capacity, which is where SRAM designs are weakest.
5. **What else was in the system?** Several results include GPUs doing the prompt processing.
6. **Who measured it?** A named third party is better than a vendor, and a reproducible public endpoint is better than either.

## A worked example

This toy calculation sizes SRAM-based systems using the figures above. Device numbers are vendor-reported, and the cost ratios are the illustrative ones from Ali et al.

```python
# Toy model: sizing SRAM-based inference chips. Device figures are
# vendor-reported values quoted in this note; prices are illustrative ratios.
import math

# 1. Does the model fit? Weights must sit in on-chip SRAM.
sram_gb = {"Groq LPU v1": 0.23, "Groq 3 LPU": 0.5,
           "d-Matrix card": 2.0, "Cerebras wafer": 44.0}
models = {"8B at 8 bits": 8.0, "31B at 8 bits": 31.0,
          "70B at 8 bits": 70.0, "70B at 4 bits": 35.0}
print("1. Devices needed to hold the weights alone")
print(f"{'model':<15}" + "".join(f"{d:>16}" for d in sram_gb))
for m, gb in models.items():
    print(f"{m:<15}" + "".join(f"{math.ceil(gb / s):>16}" for s in sram_gb.values()))

# 2. The KV cache competes for the same SRAM.
kv_kb_per_token = 160                     # 70B-class model, 8-bit entries
rack_gb, weights_gb = 128, 70
print("\n2. KV cache against a 128 GB rack holding 70 GB of weights")
for ctx in (8_000, 32_000, 128_000):
    kv_gb = kv_kb_per_token * ctx / 1e6
    fit = int((rack_gb - weights_gb) // kv_gb)
    print(f"context {ctx:>7,}: {kv_gb:>5.1f} GB each, {fit:>3} conversations fit")

# 3. Balance point: peak arithmetic / memory bandwidth, in operations per byte.
#    Decoding one token for one stream uses about 2 operations per weight,
#    so streams to balance = operations per byte x bytes per weight / 2.
#    (name, peak operations/s, bytes/s, bytes per weight in the quoted format)
devices = [("H100, 8-bit",        0.99e15,  3.35e12, 1.0),
           ("Rubin, 4-bit",       35e15,    22e12,   0.5),
           ("Groq LPU v1, 16-bit", 0.188e15, 80e12,  2.0),
           ("Groq 3 LPU, 8-bit",  1.23e15,  150e12,  1.0),
           ("d-Matrix, 8-bit",    2.4e15,   150e12,  1.0),
           ("Cerebras, 16-bit",   125e15,   21e15,   2.0)]
print("\n3. Balance point")
print(f"{'device':<21}{'ops per byte':>13}{'streams to balance':>20}")
for name, flops, bw, bytes_per_weight in devices:
    ridge = flops / bw
    print(f"{name:<21}{ridge:>13.1f}{ridge * bytes_per_weight / 2:>20.1f}")

# 4. Time to read 70 GB of weights once (the floor on time per token).
print("\n4. One pass over 70 GB of weights")
for name, tb_s in [("H100, 3.35 TB/s", 3.35), ("Rubin, 22 TB/s", 22),
                   ("SRAM, 100 TB/s", 100), ("SRAM, 10,000 TB/s", 10_000)]:
    ms = 70 / tb_s
    print(f"{name:<19}{ms:>8.3f} ms  -> at most {1000 / ms:>9,.0f} tokens/s per stream")

# 5. Cost rule: cost per token is proportional to capital / (goodput x utilisation).
capital_ratio, goodput_ratio = 10, 15     # appliance relative to one GPU server
print("\n5. Appliance cost per token relative to a GPU server at 80% utilisation")
for u in (0.2, 0.3, 0.5, 0.8):
    rel = (capital_ratio / (goodput_ratio * u)) / (1 / 0.8)
    print(f"appliance utilisation {u:.0%}: {rel:.2f}x")
print(f"break-even utilisation: {capital_ratio / goodput_ratio * 0.8:.0%}")
```

Output:

```text
1. Devices needed to hold the weights alone
model               Groq LPU v1      Groq 3 LPU   d-Matrix card  Cerebras wafer
8B at 8 bits                 35              16               4               1
31B at 8 bits               135              62              16               1
70B at 8 bits               305             140              35               2
70B at 4 bits               153              70              18               1

2. KV cache against a 128 GB rack holding 70 GB of weights
context   8,000:   1.3 GB each,  45 conversations fit
context  32,000:   5.1 GB each,  11 conversations fit
context 128,000:  20.5 GB each,   2 conversations fit

3. Balance point
device                ops per byte  streams to balance
H100, 8-bit                  295.5               147.8
Rubin, 4-bit                1590.9               397.7
Groq LPU v1, 16-bit            2.4                 2.4
Groq 3 LPU, 8-bit              8.2                 4.1
d-Matrix, 8-bit               16.0                 8.0
Cerebras, 16-bit               6.0                 6.0

4. One pass over 70 GB of weights
H100, 3.35 TB/s      20.896 ms  -> at most        48 tokens/s per stream
Rubin, 22 TB/s        3.182 ms  -> at most       314 tokens/s per stream
SRAM, 100 TB/s        0.700 ms  -> at most     1,429 tokens/s per stream
SRAM, 10,000 TB/s     0.007 ms  -> at most   142,857 tokens/s per stream

5. Appliance cost per token relative to a GPU server at 80% utilisation
appliance utilisation 20%: 2.67x
appliance utilisation 30%: 1.78x
appliance utilisation 50%: 1.07x
appliance utilisation 80%: 0.67x
break-even utilisation: 53%
```

Walking through it:

1. **Fit.** A 70B model at 8 bits needs 305 first-generation LPUs, 140 Groq 3 LPUs, 35 d-Matrix cards or 2 wafers, for the weights alone. This is why SRAM systems are sold by the rack.
2. **KV cache.** With 70 GB of a 128 GB rack taken by weights, 58 GB is left. At 160 kB per token that is 45 conversations of 8,000 tokens, or only 2 of 128,000. Long contexts and many users do not fit in SRAM together.
3. **Balance point.** The GPUs balance at hundreds of streams: about 148 for the H100 and about 398 for Rubin. The SRAM designs balance at 2 to 8. They are built to be fully used by a handful of streams.
4. **The GPU trend runs the other way.** Rubin's balance point is higher than the H100's. Each GPU generation needs more batching to stay busy, which widens the opening for specialised chips.
5. **One pass over the weights.** 21 ms on an H100, 3.2 ms on Rubin, under 1 ms on SRAM. At SRAM speeds the weights stop being the limit. Arithmetic and the hops between chips take over (my reading), which is why real systems report hundreds or thousands of tokens per second, not hundreds of thousands.
6. **Cost.** With ten times the capital cost and fifteen times the throughput, the appliance is cheaper per token only above 53% utilisation, when the GPU server it is compared with runs at 80%.

The Cerebras row in part 3 uses a peak figure that the survey marks as sparse arithmetic, so its balance point is an upper estimate.

## Trade-offs

| Design | Strength | Weakness |
|---|---|---|
| GPU with HBM | Runs anything; large memory; cheap per token when batched | Single-user speed capped by memory bandwidth |
| Wafer-scale SRAM | Very high single-user speed; large models by chaining wafers | Capital cost; 44 GB per wafer; one vendor |
| Racks of small SRAM chips | Predictable timing; fits beside GPU racks | Hundreds of chips per model; little room for context |
| Tiered memory | Many models on one machine; air cooling | Speed depends on which tier the weights are in |
| In-memory compute cards | Standard server form; fast for small models | 2 GB of fast memory per card |
| Architecture-specific chip | Efficiency if transformers stay dominant | Unproven in public; bet on one architecture |
| Model-specific chip | Highest speed and lowest power per token | One model; quantised; obsolete when the model is |

## Common confusions

**"These chips are faster than GPUs."** They are faster for one stream. A GPU serving hundreds of users at once can produce more tokens in total per unit of capital cost.

**"On-chip memory removes the memory problem."** It replaces a bandwidth problem with a capacity problem. Weights, KV caches and several models all compete for a few gigabytes.

**"An SRAM rack replaces a GPU rack."** NVIDIA sells its LPU rack as an addition to a GPU rack, and the fastest published results from other vendors use GPUs for prompt processing.

**"The fast endpoint runs a smaller model."** Not necessarily. Cerebras states that its fast version of GPT-5.6 Sol uses the same weights and precision. Taalas, in contrast, says its model is heavily quantised. Check each case.

**"Hard-wired means the model can never change."** In Taalas's design a new model needs a new chip, but only two manufacturing layers change and a small SRAM allows fine-tuned adjustments.

**"Tokens per second per megawatt tells me my latency."** It is a fleet efficiency measure. A system can score well on it and still be slow for each user, or the reverse.

## Related concepts

- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): the overview of non-NVIDIA hardware.
- [Memory technology](../01-compute-fundamentals/memory-technology.md): why SRAM is fast and small.
- [Memory roadmap](memory-roadmap.md): where HBM, the alternative, is heading.
- [NVIDIA GPU generations](nvidia-gpu-generations.md): the GPUs these chips sit beside.
- [GPU architecture and the roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): the balance-point idea in full.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): tokens per second from bandwidth.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): the serving pattern these chips rely on.
- [Inference economics](../05-serving-systems/inference-economics.md): utilisation and cost per token.
- [Quantisation](../02-inference-optimisation/quantisation.md): what heavy quantisation costs in quality.
- [Cluster networking](cluster-networking.md): the links between chips in a rack.

## Sources

- Ali, Siddiqui and Zahid (2026), [Evaluating Inference Compute for Generative AI: A Framework for Enterprise Workloads](https://arxiv.org/html/2610.07094v1) (preprint)
- Chieng and Chang, Cerebras (2026), [How Cerebras serves GPT-5.6 Sol at up to 750 tokens per second](https://www.cerebras.ai/blog/how-cerebras-serves-gpt-5-6-sol-at-up-to-750-tokens-per-second)
- Cerebras, [Cerebras WSE-3 Turbo: Wafer-Scale AI Chip](https://www.cerebras.ai/chip), read December 2026
- NVIDIA (2026), [NVIDIA Groq 3 LPX Now in Full Production With World-Class Speed for Agentic AI](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Groq-3-LPX-Now-in-Full-Production-With-World-Class-Speed-for-Agentic-AI/)
- NVIDIA (2026), [NVIDIA Vera Rubin Opens Agentic AI Frontier](https://nvidianews.nvidia.com/news/nvidia-vera-rubin-platform)
- Trueman, Data Center Dynamics (2026), [Nvidia updates data center product roadmap following LPU launch at GTC 2026](https://www.datacenterdynamics.com/en/news/nvidia-updates-data-center-product-roadmap-following-lpu-launch-at-gtc-2026/)
- Shilov, Tom's Hardware (2026), [Nvidia removes Rubin CPX accelerators from its roadmap](https://www.tomshardware.com/pc-components/gpus/nvidia-removes-rubin-cpx-accelerators-from-its-roadmap-groq-3-lpus-take-center-stage-as-cpx-is-removed)
- SambaNova (2026), [SambaNova SN50 is the #1 Air-Cooled AI Chip](https://sambanova.ai/press/sambanova-sn50-is-the-number-1-air-cooled-ai-chip)
- d-Matrix (2024), [d-Matrix Corsair: Performance and Efficiency for AI Inference in Datacenters](https://d-matrix.ai/pdf/d-Matrix-Corsair-Product-Brief-FINAL.pdf)
- Ward-Foxton, EE Times (2026), [Taalas Specializes to Extremes for Extraordinary Token Speed](https://www.eetimes.com/taalas-specializes-to-extremes-for-extraordinary-token-speed/)
- Yufeng98 (2026), [Etched Sohu: Summary](https://github.com/Yufeng98/AI-datacenter/blob/main/chips/etched-sohu/summary.md) (secondary source)
- The Benchmarque (2026), [Etched Valuation: \$21B Series D, \$40B Talks, Zero Benchmarks](https://thebenchmarque.com/articles/etched-company-profile) (secondary source)
- OpenAI, [Pricing](https://developers.openai.com/api/docs/pricing.md), read December 2026
