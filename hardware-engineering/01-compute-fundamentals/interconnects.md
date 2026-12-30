# Interconnects

## In one sentence

An interconnect is the wiring and protocol that carries data between chips, and in a large-model system the ladder of interconnects (PCIe inside a server, NVLink between GPUs, InfiniBand or Ethernet between servers) decides how many GPUs can usefully work on one job.

## Why it matters

- A frontier model does not fit on one GPU. Every form of [parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md) turns into bytes that must cross a link.
- Links are far slower than the memory inside a GPU. The gap decides which parallelism goes where.
- At cluster scale, cables and optics are a real share of cost, power and failures.

## The problem it solves

One GPU reads its own memory at terabytes per second. The moment two GPUs co-operate, something has to carry activations, gradients or a KV cache between them.

Three things can go wrong:

1. **Too little bandwidth.** The GPUs wait for data instead of computing.
2. **Too much latency.** Small, frequent messages each pay a fixed delay.
3. **Too much CPU work.** If the operating system copies every packet, the processor becomes the bottleneck.

Each interconnect in this note is an answer to one or more of these.

## Two numbers describe a link

- **Bandwidth**: how many bytes per second the link carries once data is flowing.
- **Latency**: the fixed delay before the first byte arrives.

A simple model covers most reasoning:

$$\text{time} = \text{latency} + \frac{\text{bytes}}{\text{bandwidth}}$$

### Bits and bytes

This trips up almost everyone.

- Networking people quote **bits** per second: Gb/s, written with a small b.
- GPU people quote **bytes** per second: GB/s, with a capital B.
- One byte is 8 bits, so a "400 gig" network port carries 50 GB/s.

Vendors also differ on direction. NVIDIA's NVLink figures add both directions together. The [scaling book](https://jax-ml.github.io/scaling-book/gpus/) quotes one direction, which is what matters when you ask how long a transfer takes.

### A worked comparison

The snippet applies the formula to five links and four message sizes. Bandwidths come from the sources cited in the sections below. The latencies are round illustrative values, not measurements.

```python
# Time to move a message = fixed latency + bytes / bandwidth.
# Bandwidths are from the sources cited in the note; latencies are
# round illustrative values, not measurements.
links = {                       # (GB per second one way, latency in microseconds)
    "25 Gb Ethernet + TCP":      (25 / 8,  50.0),
    "PCIe 5.0 x16":              (63.0,     1.0),
    "InfiniBand NDR, 1 port":    (400 / 8,  2.0),
    "InfiniBand NDR, 8 ports":   (8 * 400 / 8, 2.0),
    "NVLink 4 (H100, 18 links)": (450.0,    1.0),
}
messages = {"4 kB": 4e3, "1 MB": 1e6, "1.2 GB": 1.2e9, "100 GB": 100e9}

def fmt(seconds):
    if seconds < 1e-3:
        return f"{seconds * 1e6:7.1f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:7.1f} ms"
    return f"{seconds:7.1f} s "

print(f"{'link':27s}" + "".join(f"{m:>12s}" for m in messages))
for name, (gb_per_s, latency_us) in links.items():
    row = f"{name:27s}"
    for size in messages.values():
        t = latency_us * 1e-6 + size / (gb_per_s * 1e9)
        row += f"{fmt(t):>12s}"
    print(row)

# Where does size start to matter more than latency?
print()
for name, (gb_per_s, latency_us) in links.items():
    crossover = latency_us * 1e-6 * gb_per_s * 1e9
    print(f"{name:27s} latency = transfer time at {crossover / 1e3:8.1f} kB")
```

Output:

```text
link                               4 kB        1 MB      1.2 GB      100 GB
25 Gb Ethernet + TCP            51.3 us    370.0 us    384.1 ms     32.0 s 
PCIe 5.0 x16                     1.1 us     16.9 us     19.0 ms      1.6 s 
InfiniBand NDR, 1 port           2.1 us     22.0 us     24.0 ms      2.0 s 
InfiniBand NDR, 8 ports          2.0 us      4.5 us      3.0 ms    250.0 ms
NVLink 4 (H100, 18 links)        1.0 us      3.2 us      2.7 ms    222.2 ms

25 Gb Ethernet + TCP        latency = transfer time at    156.2 kB
PCIe 5.0 x16                latency = transfer time at     63.0 kB
InfiniBand NDR, 1 port      latency = transfer time at    100.0 kB
InfiniBand NDR, 8 ports     latency = transfer time at    800.0 kB
NVLink 4 (H100, 18 links)   latency = transfer time at    450.0 kB
```

Walking through it:

1. `links` holds one-way bandwidth in GB/s and a latency in microseconds. Network ports are converted from bits by dividing by 8.
2. `messages` spans six orders of magnitude. The 1.2 GB entry is about the KV cache of one 512-token request on a 66-billion-parameter model, a figure from [DistServe](https://arxiv.org/pdf/2401.09670).
3. The first loop adds latency to bytes divided by bandwidth.
4. For the 4 kB message every fast link takes one to two microseconds. Latency is the whole story, and extra bandwidth buys nothing.
5. For the 100 GB message latency vanishes. The 25 Gb Ethernet link needs 32 seconds, NVLink 0.2 seconds.
6. The second loop finds the message size where the two terms are equal. Below it, shave latency. Above it, buy bandwidth.

![Diagram: transfer time against message size for the five links, both on logarithmic scales. Every line is flat for small messages and then climbs steadily. A dot marks the bend in each, from 63 kB on PCIe to 800 kB on eight InfiniBand ports. For large messages the lines form three groups: NVLink and eight ports are fastest, then PCIe and one port, then 25 Gb Ethernet with TCP](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/transfer-time-by-size.svg)

Diagram: each line is flat while the fixed delay decides the time, and climbs once the bandwidth does. The dots (yellow) mark the size at which the two take equally long. To the left of a dot more bandwidth buys little, and to the right a shorter delay buys little. The heights of the flat parts come from the made-up latencies in the code, so the dots would move with real ones. Source: [interconnects_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/interconnects_diagrams.py).

The lesson: tensor-parallel layers send many medium-sized messages every layer, so they need both numbers to be good. That is why they stay on NVLink.

## The ladder of links

| Link | Connects | Typical reach | One-way bandwidth |
|---|---|---|---|
| PCIe | CPU, GPU, network card, SSD inside one server | Centimetres | 63 GB/s (5.0 x16) |
| NVLink | GPU to GPU, in a server or a rack | Up to a rack | 450 GB/s per H100 |
| InfiniBand | Server to server | A data hall | 50 GB/s per NDR port |
| Ethernet with RoCE | Server to server | A data hall and beyond | 50 to 100 GB/s per port |

Sources for the bandwidth column: [PCI Express](https://en.wikipedia.org/wiki/PCI_Express), the [scaling book](https://jax-ml.github.io/scaling-book/gpus/) and [InfiniBand](https://en.wikipedia.org/wiki/InfiniBand).

![Diagram: two servers, each with a CPU, two GPUs, two network cards and an NVLink switch, joined by an InfiniBand network. Thick NVLink bars of 450 GB/s join the GPUs to their switch. Thin PCIe lines of 63 GB/s join the CPU, the GPUs and the network cards. Each network card has a port of 50 GB/s. The GPUDirect route runs from a GPU in server 1 to its network card, across the network, and through a network card in server 2 to a GPU there](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/server-link-map.svg)

Diagram: the thickness of a link is its one-way bandwidth, to scale. Two GPUs in one server talk through the NVLink switch. Two GPUs in different servers have only the thin links. The best route between them (yellow) goes from GPU to network card without passing the CPU, which a later section calls GPUDirect. Two of a server's eight GPUs are drawn, and the PCIe tree is simplified. Source: [interconnects_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/interconnects_diagrams.py).

## PCIe: the motherboard link

PCI Express (PCIe) connects everything inside a server to the CPU.

- A **lane** is two pairs of wires, one pair per direction. A slot has 1 to 16 lanes, written x1 to x16.
- Each generation roughly doubles the speed.

| Generation | Year | x16 throughput per direction |
|---|---|---|
| 3.0 | 2010 | 15.8 GB/s |
| 4.0 | 2017 | 31.5 GB/s |
| 5.0 | 2019 | 63.0 GB/s |
| 6.0 | 2022 | 121 GB/s |
| 7.0 | 2025 | 242 GB/s |

Figures are from the [PCI Express](https://en.wikipedia.org/wiki/PCI_Express) article.

PCIe is a tree with the CPU at the root. Two GPUs talking over it share the tree with the network cards and SSDs. It is fine for loading weights and feeding batches, and too narrow for GPUs that exchange activations every layer.

## NVLink and NVSwitch: the GPU-to-GPU link

NVLink is NVIDIA's private link that joins GPUs directly, bypassing the PCIe tree.

- A GPU has several NVLink **links**. An A100 has 12, an H100 has 18, per the [NVLink](https://en.wikipedia.org/wiki/NVLink) article.
- Each link is a point-to-point connection. To let every GPU reach every other at full speed, the links go into a switch chip called **NVSwitch**.

| Generation | GPU family | Bandwidth per GPU (both directions) | Largest switched group |
|---|---|---|---|
| NVLink 4 | Hopper (H100) | 900 GB/s | 8 GPUs in a server |
| NVLink 5 | Blackwell | 1,800 GB/s | 72 GPUs in a rack |
| NVLink 6 | Vera Rubin | 3,000 GB/s (preliminary) | 72 GPUs in a rack |

The table is from [NVIDIA's NVLink page](https://www.nvidia.com/en-us/data-center/nvlink/), which marks its specifications as preliminary. NVIDIA's own [Vera Rubin reference architecture](https://docs.nvidia.com/dgx-superpod-reference-architecture-with-dgx-vera-rubin-nvl72.pdf) gives 3.6 TB/s for the same generation, so treat the Rubin figure as unsettled.

Halve these for one direction. The [scaling book](https://jax-ml.github.io/scaling-book/gpus/) works with 450 GB/s per direction for an H100 (18 links at 25 GB/s) and 900 GB/s for Blackwell.

Two details worth knowing:

- NVLink switches include engines for in-network reductions (SHARP), according to [NVIDIA](https://www.nvidia.com/en-us/data-center/nvlink/). The switch itself can sum data on its way through, which helps the [all-reduce](../04-training-systems/collective-communication.md).
- NVLink Fusion, [announced in May 2025](https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Unveils-NVLink-Fusion-for-Industry-to-Build-Semi-Custom-AI-Infrastructure-With-NVIDIA-Partner-Ecosystem/), lets partners build custom chips that plug into NVLink.

The rack-sized version of this is covered in [cluster networking](../06-hardware-landscape/cluster-networking.md).

## RDMA: skipping the operating system

Between servers, the first problem is not the wire. It is the software.

With ordinary TCP networking, each message is copied from the application into the operating system, cut into packets, and copied again on the other side. Microsoft measured that sending at 40 Gb/s over TCP used 6% of a 32-core server's CPU time and receiving used 12% ([Guo et al., 2016](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)).

**Remote direct memory access (RDMA)** removes those steps:

1. The application registers a region of its memory with the network card.
2. The network card reads from that memory and puts the data on the wire itself.
3. The receiving card writes straight into the receiving application's memory.
4. Neither operating system touches the data. This is called zero-copy, as the [RDMA](https://en.wikipedia.org/wiki/Remote_direct_memory_access) article describes.

In the same Microsoft study, the 99th-percentile latency was 90 microseconds with RDMA against 700 with TCP.

The catch: the classic RDMA transport assumes packets are almost never dropped. So the network underneath has to be **lossless**. The next two sections are two ways of delivering that.

![Animation: data sent between two servers through both operating systems with TCP, then directly between memories with RDMA](../../visuals/gifs/hardware-engineering/01-compute-fundamentals/rdma-kernel-bypass.gif)

Animation: two servers, each drawn as application memory, operating system and network card. With TCP (red) the data is copied into the sender's operating system, crosses the network and is copied again by the receiver's operating system: 2 copies. With RDMA (green) the sender's card reads the application's memory directly and the receiver's card writes straight into the other application's memory: 0 copies, and neither operating system is involved. Source: [interconnects.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/interconnects.py).

## InfiniBand: built for RDMA

InfiniBand is a complete network standard designed around RDMA from the start.

- It is a switched fabric of point-to-point serial links, per the [InfiniBand](https://en.wikipedia.org/wiki/InfiniBand) article.
- Speeds have names. NDR (2022) is 400 Gb/s on a standard four-lane port. XDR (2024) is 800 Gb/s.
- A central piece of software, the **subnet manager**, works out the routes and programs them into every switch ([NVIDIA InfiniBand FAQ](https://network.nvidia.com/files/pdf/whitepapers/InfiniBandFAQ_FQ_100.pdf)).

Losslessness comes from **credit-based flow control**:

1. The receiver on each link tells the sender how much buffer space it has. That is the credit.
2. The sender never sends more than its credit.
3. As the receiver empties its buffer, it hands back more credit.

A buffer can never overflow, so a packet is never dropped for lack of room.

## RoCE: RDMA on Ethernet

Ethernet is the cheap, universal network, with many vendors. RDMA over Converged Ethernet (RoCE, said "rocky") carries the InfiniBand transport inside Ethernet packets.

- **RoCE v1** stays within one Ethernet segment.
- **RoCE v2** wraps the data in UDP/IP, on destination port 4791, so routers can forward it ([NVIDIA DOCA documentation](https://networking-docs.nvidia.com/doca/archive/3-6-1/rdma-over-converged-ethernet)). This is the version used in practice.

Plain Ethernet drops packets when a queue fills. Two mechanisms are added to stop that.

### Priority Flow Control

**Priority Flow Control (PFC)** is a pause button.

1. A switch watches its queue for RDMA traffic.
2. When the queue passes a threshold, the switch sends a pause frame to whoever is feeding it.
3. The upstream device stops sending that traffic class until told to resume.

PFC has to be switched on at every endpoint and every switch along the path, per the [DOCA documentation](https://networking-docs.nvidia.com/doca/archive/3-6-1/rdma-over-converged-ethernet).

It is a blunt tool. A pause stops every flow in that class, including innocent ones, and pauses can spread backwards through the network.

### Congestion control

The finer tool slows the one sender causing the problem.

1. A switch whose queue is building marks passing packets with a congestion flag (Explicit Congestion Notification, ECN).
2. The receiving network card sees the flag and sends a congestion notification packet back.
3. The sending card lowers its rate, then creeps back up.

This scheme is called DCQCN, and [Broadcom's congestion-control paper](https://docs.broadcom.com/doc/NCC-WP1XX) describes the family. The intent is that ECN acts first and PFC is the safety net.

![Diagram: a sender, a switch with a six-slot queue and a receiver, drawn three times. With credits, the switch reports room for two packets and the sender sends two. With ECN, a marked packet reaches the receiver, a notice goes back, and the heavy flow slows while the other carries on. With PFC, the switch sends a pause and both flows stop](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/avoiding-lost-packets.svg)

Diagram: three ways to stop a switch's queue overflowing, each with its own warning to the sender (yellow). InfiniBand's credits say how much fits before anything is sent. On Ethernet, ECN slows the flow that causes the queue. If the queue still grows, PFC pauses every flow in the class. The queue sizes are made up, and the credits on the second link are left out. Source: [interconnects_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/interconnects_diagrams.py).

### What goes wrong

Microsoft's paper on running RoCE at scale is a catalogue of failure modes ([Guo et al., 2016](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)):

- **Livelock.** The original recovery rule restarted a whole message after one lost packet. With one packet in 256 dropped, a 4 MB message never completed. Resending only from the lost packet fixed it.
- **Deadlock.** Switches can end up pausing each other in a loop.
- **Pause storms.** A faulty network card sends pause frames continuously and freezes part of the network.

### Two current directions

- Meta reported in 2024 that it ran its 400 Gb/s training network without DCQCN, relying on PFC plus admission control in the collective library ([Meta Engineering](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)).
- In 2026 Meta described MetaRoCE, which gives up on losslessness: no PFC, packets spread over many paths, out-of-order arrival accepted, and only the lost packets resent ([Meta Engineering](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/)).
- The Ultra Ethernet Consortium published its 1.0 specification in June 2025 as a redesigned RDMA transport for Ethernet ([UEC announcement](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale/)).

## GPUDirect RDMA: the last copy

RDMA removes the operating system from the path. One copy can remain: GPU memory to host memory, before the network card sees the data.

GPUDirect RDMA lets the network card read and write GPU memory directly over PCIe, according to [NVIDIA's documentation](https://docs.nvidia.com/cuda/gpudirect-rdma/). The main condition is that the card and the GPU sit under the same PCIe root complex, meaning the same branch of the PCIe tree.

This is why AI servers pair each GPU with a nearby network card. It is also what [KV-cache transfer](../05-serving-systems/disaggregated-prefill-and-decode.md) between serving machines relies on.

## Open alternatives to NVLink

NVLink is proprietary. Two open efforts target the same GPU-to-GPU role:

- **UALink.** The [UALink 200G 1.0 white paper](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL.pdf) describes 200 Gb/s lanes, up to 1,024 accelerators behind switches, cables under 4 metres, and memory-style read and write operations.
- **ESUN.** An Open Compute Project workstream [launched in October 2025](https://www.opencompute.org/news/introducing-esun-advancing-ethernet-for-scale-up-ai-infrastructure-at-ocp/) to use Ethernet for the same job.

Both are covered with the rest of the landscape in [cluster networking](../06-hardware-landscape/cluster-networking.md).

## Copper versus optics

The physical cable is its own engineering problem. Electrical signals fade quickly at these speeds, so reach and power trade against each other.

| Cable type | What it is | Reach | Power |
|---|---|---|---|
| DAC (direct attach copper) | Plain copper, no electronics | 2.5 to 5 m | Under 0.1 W |
| AEC (active electrical cable) | Copper with signal-cleaning chips in the plugs | Up to 7 m | About 5 W at 400 Gb/s |
| AOC (active optical cable) | Fibre with fixed converters on both ends | 30 m to hundreds of metres | Up to 10 W per end |
| LPO (linear pluggable optics) | Optical module without the signal-processing chip | About 500 m | Lower than a standard module |
| Pluggable transceiver | Optical module plus separate fibre | Up to kilometres | Often the highest |

Reach and power figures are from the [AMD](https://docs.amd.com/r/en-US/xapp1404-pollara-cable-guide/Cable-Types-Summary) and [Broadcom](https://docs.broadcom.com/doc/957608-AN1XX) cable guides.

The rule of thumb that follows:

- **Inside a rack, use copper.** It draws almost no power and has nothing to fail. An NVL72 rack joins its 72 GPUs with passive copper.
- **Between racks, use optics.** Copper cannot reach.

### Co-packaged optics

A pluggable module sits at the edge of a switch. The electrical signal has to cross the circuit board to reach it, losing strength on the way.

**Co-packaged optics** move the light converter next to the switch chip. NVIDIA's figures: electrical loss falls from 22 dB to about 4 dB, and power from "often 30W per interface" to as low as 9 W ([NVIDIA, 2025](https://developer.nvidia.com/blog/scaling-ai-factories-with-co-packaged-optics-for-better-power-efficiency/)). These are vendor claims.

![Diagram: two network switches seen from the side. In the pluggable one, the electrical path runs from the switch chip through the circuit board to a converter at the edge, with up to 22 dB lost and often 30 W used. In the co-packaged one, the converter sits beside the chip in the same package, the path is short, about 4 dB is lost, and power is as low as 9 W](../../visuals/diagrams/hardware-engineering/01-compute-fundamentals/optics-beside-the-chip.svg)

Diagram: two switches from the side, not to scale. In a pluggable design the signal crosses the circuit board before it becomes light. Moving the converter beside the chip shortens the electrical path (yellow), so less of the signal is lost and less power is needed. Fibre covers the rest of the distance. The figures are NVIDIA's own, and the watts are for one connection. Source: [interconnects_diagrams.py](../../visuals/src/hardware-engineering/01-compute-fundamentals/interconnects_diagrams.py).

The drawback is serviceability. A failed pluggable is swapped in minutes. A failed optical engine inside the switch package is not, as the [co-packaged optics](https://en.wikipedia.org/wiki/Co-packaged_optics) article notes.

## Trade-offs

| Choice | Gains | Costs |
|---|---|---|
| NVLink over network | Roughly ten times the bandwidth per GPU | Proprietary, short reach, limited group size |
| InfiniBand | Lossless by design, mature RDMA | Effectively one vendor, separate network to run |
| RoCE on Ethernet | Many vendors, one technology everywhere | Needs careful tuning of PFC and congestion control |
| Copper | Cheap, cool, reliable | A few metres of reach |
| Optics | Reach | Power, cost, more parts to fail |

## Common confusions

- **"400G means 400 gigabytes per second."** It means 400 gigabits, which is 50 gigabytes.
- **"NVLink is a network."** A single NVLink is a point-to-point wire. It becomes a network only when NVSwitch chips join many of them.
- **"RDMA and InfiniBand are the same thing."** RDMA is the technique. InfiniBand and RoCE are two networks that carry it.
- **"Lossless means reliable."** Lossless means packets are not dropped for lack of buffer space. Links still fail and bits still flip.
- **"More bandwidth always helps."** For small messages, latency dominates and bandwidth is irrelevant, as the snippet shows.
- **"NVIDIA's 900 GB/s and the scaling book's 450 GB/s disagree."** One counts both directions, the other counts one.

## Related concepts

- [GPU architecture and roofline](gpu-architecture-and-roofline.md): the memory and compute the links connect.
- [Cluster networking](../06-hardware-landscape/cluster-networking.md): how thousands of these links are arranged.
- [Collective communication](../04-training-systems/collective-communication.md): the operations that generate the traffic.
- [Tensor, pipeline and expert parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md): which parallelism needs which link.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): moving a KV cache over these links.
- [Power and datacentre constraints](power-and-datacentre-constraints.md): why dense racks need so much power and cooling.
- [Multi-GPU inference](../05-serving-systems/multi-gpu-inference.md): what link speed means for a model split across GPUs.
- [NVIDIA GPU generations](../06-hardware-landscape/nvidia-gpu-generations.md): NVLink speeds by generation.

## Sources

- Austin et al. (2025), [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/), in How to Scale Your Model
- NVIDIA, [NVLink and NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/)
- NVIDIA, [DGX SuperPOD reference architecture with DGX Vera Rubin NVL72](https://docs.nvidia.com/dgx-superpod-reference-architecture-with-dgx-vera-rubin-nvl72.pdf)
- NVIDIA (2025), [NVIDIA Unveils NVLink Fusion](https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Unveils-NVLink-Fusion-for-Industry-to-Build-Semi-Custom-AI-Infrastructure-With-NVIDIA-Partner-Ecosystem/)
- Wikipedia, [PCI Express](https://en.wikipedia.org/wiki/PCI_Express), [NVLink](https://en.wikipedia.org/wiki/NVLink), [InfiniBand](https://en.wikipedia.org/wiki/InfiniBand), [Remote direct memory access](https://en.wikipedia.org/wiki/Remote_direct_memory_access), [Co-packaged optics](https://en.wikipedia.org/wiki/Co-packaged_optics)
- NVIDIA, [InfiniBand Frequently Asked Questions](https://network.nvidia.com/files/pdf/whitepapers/InfiniBandFAQ_FQ_100.pdf)
- Guo et al. (2016), [RDMA over Commodity Ethernet at Scale](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/rdma_sigcomm2016.pdf)
- NVIDIA, [RDMA over Converged Ethernet (DOCA documentation)](https://networking-docs.nvidia.com/doca/archive/3-6-1/rdma-over-converged-ethernet)
- Broadcom, [Introduction to Congestion Control for RoCE](https://docs.broadcom.com/doc/NCC-WP1XX)
- Meta (2024), [RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)
- Meta (2026), [MetaRoCE: A New RDMA Transport Built for AI-Scale Ethernet](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/)
- Ultra Ethernet Consortium (2025), [UEC launches Specification 1.0](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale/)
- NVIDIA, [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)
- UALink Consortium (2025), [UALink 200G 1.0 white paper](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL.pdf)
- Open Compute Project (2025), [Introducing ESUN](https://www.opencompute.org/news/introducing-esun-advancing-ethernet-for-scale-up-ai-infrastructure-at-ocp/)
- AMD, [Pollara cable guide: cable types summary](https://docs.amd.com/r/en-US/xapp1404-pollara-cable-guide/Cable-Types-Summary)
- Broadcom, [BCM957608 Cable Solutions Guide](https://docs.broadcom.com/doc/957608-AN1XX)
- NVIDIA (2025), [Scaling AI factories with co-packaged optics](https://developer.nvidia.com/blog/scaling-ai-factories-with-co-packaged-optics-for-better-power-efficiency/)
- Zhong et al. (2024), [DistServe](https://arxiv.org/pdf/2401.09670)
