# Cluster networking

Status: this is a landscape note, written as of December 2026. Product names, speeds and standards here change quickly. The ideas (scale-up versus scale-out, fat trees, flow hashing) change slowly.

## In one sentence

Cluster networking is how tens of thousands of GPUs are wired into one machine: a very fast, small "scale-up" network joins the GPUs in a rack, and a larger "scale-out" network of switches joins the racks.

## Why it matters

- A training job is only as fast as its slowest link. Thousands of GPUs wait at every step for the last gradient to arrive.
- The network fixes which GPU groupings are cheap. That shapes how [parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md) is laid out.
- It is where the industry is least settled. Several competing standards appeared between 2025 and 2026.

## The problem it solves

A switch chip has a fixed number of ports. No single switch can connect 100,000 GPUs.

So the network must be built from many small switches, and three questions follow:

1. How do you wire small switches so that any GPU can reach any other at full speed?
2. With many possible paths between two GPUs, which path does each flow take?
3. What happens when a cable or switch fails in the middle of a run that lasts weeks?

## Scale-up, scale-out and scale-across

These three terms organise everything else.

| Term | What it connects | Typical size | Priority |
|---|---|---|---|
| Scale-up | Accelerators inside one tightly coupled group | Tens to hundreds, usually one rack | Highest bandwidth, lowest latency |
| Scale-out | Many such groups across a data centre | Up to hundreds of thousands | Reach and size |
| Scale-across | Separate data centres | Hundreds of kilometres apart | Distance |

The definitions follow [Broadcom's explainer](https://www.broadcom.com/topics/what-is-scale-up-networking-for-ai-clusters) and [Semiconductor Engineering](https://semiengineering.com/ai-interconnect-scale-up-vs-scale-out-explained/).

![Diagram: three nested areas. In a rack, eight accelerators each have one thick link to a central switch. In the data centre around it, thinner links join that rack and four others through several switches. One thin line, broken to show distance, leads to a second data centre](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/three-network-scales.svg)

Diagram: the three networks (yellow), from the inside out. Each reaches further than the last and takes longer to cross, which the thinner links stand for. The widths show the order only. Across 200 km, light in a fibre takes about a millisecond (my arithmetic), against a target of under 250 nanoseconds inside the rack. The numbers of accelerators (blue), racks and switches are made up for the picture. Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

How the two inner tiers differ:

- In a scale-up network, every accelerator reaches every other through a single switch hop. Broadcom lists a latency target under 250 nanoseconds.
- Accelerators in a scale-up group talk through memory-style read and write operations, as if they shared one memory, according to a [2026 survey of scale-up networking](https://arxiv.org/pdf/2611.26156v1).
- A scale-out network is a general, multi-level network, usually InfiniBand or RoCE. Both are explained in [interconnects](../01-compute-fundamentals/interconnects.md).

Why two tiers and not one? The same survey estimates that tensor-parallel inference of a 405-billion-parameter model needs roughly 235 to 470 GB/s of one-way bandwidth per accelerator. A network port offers 50 to 100 GB/s. Only a scale-up link is wide enough.

## One cluster, several networks

A GPU cluster is not one network. It is four or five, physically separate.

NVIDIA's [SuperPOD reference design for GB200](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/_downloads/238ab33ee345a7241fc2f15eedc2ff6c/RA11338001-DSPGB200-ReferenceArch.pdf) lists five:

| Network | Carries | Technology in that design |
|---|---|---|
| NVLink | GPU-to-GPU traffic inside a rack | NVLink 5 over copper |
| Compute fabric | GPU-to-GPU traffic between racks | InfiniBand |
| Storage fabric | Datasets and checkpoints | 800 Gb/s Ethernet |
| In-band management | Provisioning, user access, services | Ethernet |
| Out-of-band management | Remote control of hardware, isolated from users | 1 Gb/s Ethernet |

Operators use two broader words:

- **Back-end network**: the compute fabric. It carries training traffic only.
- **Front-end network**: everything else, such as data ingestion, checkpointing, logging, and in Alibaba's case inference.

Both [Meta](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/) and [Alibaba](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf) keep the two physically apart so that front-end traffic cannot disturb training.

## Building a big network from small switches

### Leaf and spine

The standard answer is a **Clos network**, also called a fat tree.

1. **Leaf** switches connect to servers. Half of a leaf's ports face down to servers and half face up.
2. **Spine** switches connect only to leaves. Every leaf connects to every spine.
3. Any two servers on different leaves are now joined by as many paths as there are spines.
4. To grow further, add a third layer of **core** switches above groups of leaves and spines. Each group is called a pod.

### How far it scales

[Al-Fares, Loukissas and Vahdat (2008)](http://ccr.sigcomm.org/online/files/p63-alfares.pdf) worked out the three-layer case for switches with $k$ ports each:

- $k$ pods, each with $k/2$ leaf and $k/2$ spine switches.
- $(k/2)^2$ core switches.
- $k^3/4$ servers in total.
- $(k/2)^2$ different shortest paths between servers in different pods.

With 48-port switches that gives 27,648 servers.

![Diagram: four pods, each with four servers, two leaf switches and two spine switches, under a row of four core switches. Four highlighted paths join a server in pod 1 to one in pod 4, each through a different core switch. A small table compares 4-port and 48-port switches](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/fat-tree.svg)

Diagram: the smallest useful case, built from 20 identical switches (blue) with four cables each. Two servers in different pods are joined by four equally short paths (yellow), one through each core switch. The same pattern with 48-port switches joins 27,648 servers with 576 such paths. In the paper, leaf and spine switches are called edge and aggregation switches. Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

### Oversubscription

If a leaf has as much capacity going up as coming down, the network can carry every server sending at full speed at once. That is **1:1 oversubscription**, also called non-blocking or full bisection bandwidth.

Ordinary data centres save money by providing less uplink than downlink. The fat-tree paper cites typical ratios of 2.5:1 to 8:1. AI back-end networks are built at or near 1:1, because during a [collective](../04-training-systems/collective-communication.md) every GPU really does send at once.

## Choosing a path: ECMP

A fat tree offers many equal paths. **Equal-cost multi-path routing (ECMP)** picks one per flow:

1. The switch takes five fields from the packet header: source and destination address, source and destination port, and protocol.
2. It hashes them to a number.
3. The number selects one of the uplinks.

All packets of one flow hash the same way, so they follow the same path and arrive in order. Different flows scatter across the uplinks.

This works when there are very many small flows. The law of large numbers evens out the load.

### Why AI traffic breaks it

AI training has the opposite profile.

- **Few flows.** A GPU in Alibaba's clusters used only a few dozen to hundreds of connections, where an ordinary cloud server has hundreds of thousands ([Qian et al., 2024](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)).
- **Huge flows.** Each can burst to the full 400 Gb/s of the network card. These are called **elephant flows**.
- **Low entropy.** Meta's term for the same thing: few, repetitive, predictable flows, so the hash has little to work with ([Meta Engineering](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)).

When two elephants hash to the same uplink, that link is overloaded while its neighbour sits idle.

It gets worse with more layers. In a three-layer network the same header is hashed three times, and the collisions compound. Alibaba calls this hash polarisation.

![Animation: ECMP spreading many small flows evenly and colliding on a few huge ones](../../visuals/gifs/hardware-engineering/06-hardware-landscape/ecmp-collisions.gif)

Animation: a switch with four equal uplinks of 400 Gb/s. First, 32 small flows of 25 Gb/s hash onto them and the loads come out close to even. Then four flows of 400 Gb/s: two hash to the same link, which is asked for twice what it can carry, while another link carries nothing. One flow per link would have fitted exactly. The assignments shown are one possible draw, chosen to match the text. Source: [cluster_networking.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking.py).

### Checking both ideas with code

The first half of the snippet counts a fat tree. The second half throws flows at 16 uplinks at random, as ECMP does, and measures the busiest link.

```python
import numpy as np

def fat_tree(k):
    """Three-level fat tree built only from k-port switches."""
    half = k // 2
    return {
        "pods": k,
        "edge switches": k * half,
        "aggregation switches": k * half,
        "core switches": half * half,
        "hosts": k * half * half,          # k^3 / 4
        "paths between pods": half * half,
    }

for k in (4, 48, 64):
    t = fat_tree(k)
    switches = t["edge switches"] + t["aggregation switches"] + t["core switches"]
    print(f"k={k:2d}: hosts={t['hosts']:6,d}  switches={switches:5,d}  "
          f"core={t['core switches']:5,d}  paths={t['paths between pods']:5,d}")

# ECMP: each flow is hashed onto one of n_paths equal-cost uplinks.
rng = np.random.default_rng(0)
n_paths, trials = 16, 20_000

def simulate(n_flows, total_load):
    """Return (mean worst-link load, share of trials with an overloaded link)."""
    per_flow = total_load / n_flows
    # multinomial = "throw n_flows balls into n_paths bins", once per trial
    flows_per_path = rng.multinomial(n_flows, [1 / n_paths] * n_paths, size=trials)
    worst = flows_per_path.max(axis=1) * per_flow
    return worst.mean(), (worst > 1.0).mean()

print()
print("16 uplinks of capacity 1.0, total offered load 8.0 (50% of capacity)")
for n_flows in (8, 16, 160, 1600, 16000):
    mean_worst, overloaded = simulate(n_flows, total_load=8.0)
    print(f"{n_flows:6d} flows of size {8.0 / n_flows:6.4f}: "
          f"worst link carries {mean_worst:4.2f}, overloaded in {overloaded:6.1%} of trials")
```

Output:

```text
k= 4: hosts=    16  switches=   20  core=    4  paths=    4
k=48: hosts=27,648  switches=2,880  core=  576  paths=  576
k=64: hosts=65,536  switches=5,120  core=1,024  paths=1,024

16 uplinks of capacity 1.0, total offered load 8.0 (50% of capacity)
     8 flows of size 1.0000: worst link carries 2.07, overloaded in  87.7% of trials
    16 flows of size 0.5000: worst link carries 1.54, overloaded in  80.9% of trials
   160 flows of size 0.0500: worst link carries 0.80, overloaded in   1.7% of trials
  1600 flows of size 0.0050: worst link carries 0.59, overloaded in   0.0% of trials
 16000 flows of size 0.0005: worst link carries 0.53, overloaded in   0.0% of trials
```

Walking through it:

1. `fat_tree` applies the formulas above. For $k = 48$ it reproduces the paper's 27,648 servers and 576 paths.
2. The $k = 4$ row is small enough to draw by hand: 16 servers, 20 switches.
3. `simulate` models one leaf switch with 16 uplinks. `rng.multinomial` assigns each flow to a random uplink, which is what a hash does.
4. The total traffic is always 8.0, exactly half of the 16.0 available. Only the number of flows changes.
5. With 8 flows that each fill a link, the busiest uplink is asked to carry 2.07 times its capacity on average. Some link is overloaded in 88% of trials.
6. With 16,000 tiny flows the busiest uplink carries 0.53, almost exactly the average of 0.50. Nothing is ever overloaded.
7. The network is identical in every row. Half-empty on paper, it still fails when the flows are few and large.

### How operators fix it

| Fix | Idea | Who |
|---|---|---|
| Fewer layers | A two-layer network hashes less often | Alibaba HPN |
| More flows | Split each connection into several, and hash on an extra field | Meta, improving all-reduce by up to 40% |
| Rail-optimised wiring | Keep most traffic within one leaf, so no hashing is needed | NVIDIA, Alibaba |
| Packet spraying | Send each packet, not each flow, down a different path and reorder at the far end | MetaRoCE, Ultra Ethernet |

Meta's first attempt, pinning each flow to a fixed path, degraded performance by more than 30% when jobs were placed unevenly across racks.

## Rail-optimised wiring

This idea is worth its own section because it appears in almost every design.

A server with 8 GPUs has 8 network cards, one per GPU. Each card and its GPU is called a **rail**.

- The obvious wiring sends all 8 cards to the same one or two leaf switches. A leaf then serves few servers.
- **Rail-optimised** wiring sends card 1 of every server to leaf group 1, card 2 of every server to leaf group 2, and so on.

![Diagram: two servers of eight numbered network cards under a row of leaf switches and a row of spine switches, wired in two ways. With one leaf per server, the route from GPU 3 to GPU 3 climbs through a leaf, a spine and another leaf. With one leaf per rail, both cards numbered 3 join leaf 3](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/rail-wiring.svg)

Diagram: the same servers, cards and switches, wired in two ways. With one leaf per server, data from GPU 3 to GPU 3 passes three switches (yellow). With one leaf per rail it passes one, because both cards numbered 3 join leaf 3. Only two servers are drawn; the dashed leaves serve others. The number of spine switches is made up. Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

The effect of rail-optimised wiring:

1. GPU 3 in one server reaches GPU 3 in any other server through a single leaf. No spine, no hashing.
2. To reach a GPU on a different rail, data first hops inside the server over NVLink, which is faster than the network anyway.
3. Alibaba reports that this multiplies the number of GPUs one leaf layer can hold by 8.

## Three real designs

### NVIDIA SuperPOD with H100 servers

From the [reference architecture](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf) and the [scaling book](https://jax-ml.github.io/scaling-book/gpus/):

- A **scalable unit** is 32 servers of 8 GPUs, so 256 GPUs, with 8 leaf switches. One leaf per rail.
- Four units make 1,024 GPUs, with 32 leaf and 16 spine switches, all 64-port InfiniBand.
- The fabric is a rail-optimised full fat tree.

The numbers fit together (my arithmetic). Each leaf uses 32 ports down, one per server, and 32 up. So 32 leaves have 1,024 uplinks, which exactly fill 16 spines of 64 ports.

### Meta's RoCE back-end

From [Meta Engineering (2024)](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/):

- The unit is an **AI Zone**: a two-layer Clos. Leaf switches reach the GPUs in their rack over copper, and spine switches join the leaves.
- Zones are joined by a further aggregation layer, which is deliberately oversubscribed.
- The job scheduler therefore tries to place a job so that as little traffic as possible crosses between zones.

### Alibaba's HPN

From [Qian et al. (2024)](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf):

- A **segment** is 1,024 active GPUs plus 64 spares under one layer of switches. About 96.3% of their production training jobs fit in one segment.
- A pod holds about 15,000 GPUs in only two layers, using 51.2 Tb/s switch chips.
- Each network card connects to two leaf switches. If one fails, the server stays reachable.
- The aggregation layer is split into two independent planes, which avoids the repeated-hash problem.
- Reported gain: more than 14.9% in end-to-end training performance over their previous network.

On failures, the paper reports that 0.057% of server-to-leaf links fail each month and about 0.051% of leaf switches hit critical errors. Small numbers, but multiplied by thousands of links they mean regular faults. See [checkpointing and fault tolerance](../04-training-systems/checkpointing-and-fault-tolerance.md).

## The rack as the scale-up unit

Since 2024 the scale-up group has grown from one server to one rack.

**GB200 NVL72**, from NVIDIA's [hardware guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html) and [launch post](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/):

- 18 compute trays, each with 2 CPUs and 4 GPUs: 72 GPUs.
- 9 NVLink switch trays with 2 switch chips each.
- GPUs and switches are joined by passive copper cable cartridges at the back of the rack.
- About 120 kW per rack, liquid cooled.
- Each compute tray also has 4 network cards for the scale-out network: 400 Gb/s on GB200, 800 Gb/s on GB300.

All 72 GPUs sit in one NVLink group, so a model can be tensor-parallel across the whole rack. A SuperPOD scalable unit is now 8 racks, 576 GPUs.

![Diagram: the front of a GB200 NVL72 rack from top to bottom, with 10 compute trays above and 8 below 9 NVLink switch trays, between power shelves. One compute tray is opened to show 4 GPUs, 2 CPUs and 4 network cards, with a link from each GPU to every switch tray](../../visuals/diagrams/hardware-engineering/06-hardware-landscape/rack-scale-unit.svg)

Diagram: the front of a GB200 NVL72 rack, with one of its 18 compute trays opened. Each GPU is joined to all nine switch trays (yellow), and every other tray is wired the same way. So any of the 72 GPUs reaches any other through a single switch. The real cables run down the back, and the two switches at the top only manage the rack. The order of the trays follows [NVIDIA's guide](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html). Source: [cluster_networking_diagrams.py](../../visuals/src/hardware-engineering/06-hardware-landscape/cluster_networking_diagrams.py).

**Vera Rubin NVL72** keeps the shape (72 GPUs, 18 compute trays, 9 switch trays) on NVLink 6, with eight network cards per tray, per its [reference architecture](https://docs.nvidia.com/dgx-superpod-reference-architecture-with-dgx-vera-rubin-nvl72.pdf).

Does the rack pay off? An independent benchmark found that at 60 tokens per second per user, each GPU in a GB200 NVL72 produced a little under three times the tokens of a GPU in an 8-GPU B200 server. At 130 tokens per second per user the advantage almost vanished ([InferenceX v2, February 2026](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)). The benefit depends on the workload.

## The standards landscape

As of December 2026:

| Name | Tier | Owner | Status |
|---|---|---|---|
| NVLink | Scale-up | NVIDIA | Shipping. NVLink Fusion (May 2025) opens it to partner chips |
| UALink | Scale-up | UALink Consortium | 200G 1.0 specification released April 2025 |
| ESUN | Scale-up | Open Compute Project | Launched October 2025, 1.0 specification March 2026 |
| InfiniBand | Scale-out | Effectively NVIDIA | Shipping at 400 and 800 Gb/s |
| RoCE v2 | Scale-out | Open, on Ethernet | Shipping, widely deployed |
| Ultra Ethernet | Scale-out, extending to scale-up | Ultra Ethernet Consortium | 1.0 specification June 2025 |

A little more on the newer three:

- **UALink** switches connect up to 1,024 accelerators in a single layer. Switch-to-switch links are excluded, per the [scale-up survey](https://arxiv.org/pdf/2611.26156v1). It reuses Ethernet's physical layer with its own protocol on top ([white paper](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL.pdf)).
- **ESUN** (Ethernet for Scale-Up Networking) keeps Ethernet framing and switching. Its [1.0 specification](https://www.opencompute.org/news/the-ocp-esun-10-specification-has-been-released/) uses PFC and credit-based flow control, retries at the link level, and replaces the 28 to 48 bytes of IP and UDP headers with a 4-byte header. NVIDIA is among its [12 founding members](https://www.opencompute.org/news/introducing-esun-advancing-ethernet-for-scale-up-ai-infrastructure-at-ocp/).
- **Ultra Ethernet** is a new RDMA transport for Ethernet aimed at very large scale-out networks ([UEC](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale/)).

The scale-up survey notes that link-level retry and credit-based flow control are shared by NVLink, UALink and ESUN alike. The standards differ more in ownership and ecosystem than in the basic mechanism.

## Trade-offs

| Choice | Gains | Costs |
|---|---|---|
| Bigger scale-up group (rack, not server) | Tensor parallelism across 72 GPUs | 120 kW racks, liquid cooling, one vendor |
| 1:1 fat tree | Any placement of a job works | Many switches and optical cables |
| Oversubscribed upper layer | Cheaper | Scheduler must keep jobs local |
| Two layers, not three | Less hashing, fewer hops | Needs the largest switch chips |
| InfiniBand | Lossless and well understood | Single supplier |
| Ethernet | Many suppliers | More tuning, standards still moving |

## Common confusions

- **"Scale-up means a bigger machine and scale-out means more machines."** That is the general computing meaning. In AI networking they name two network tiers: inside the tightly coupled group, and between groups.
- **"A non-blocking network cannot be congested."** It has enough capacity in total. ECMP can still put two elephant flows on one link, as the snippet shows.
- **"A GPU cluster has one network."** It has four or five, kept apart on purpose.
- **"Rail-optimised means faster cables."** It is a wiring pattern. The same cables and switches are connected differently.
- **"Ethernet has replaced InfiniBand."** Both are shipping. NVIDIA's reference designs use InfiniBand for the compute fabric, and Meta and Alibaba use Ethernet.
- **"UALink and Ultra Ethernet compete."** UALink targets scale-up and Ultra Ethernet began with scale-out. UALink's direct rivals are NVLink and ESUN.

## Related concepts

- [Interconnects](../01-compute-fundamentals/interconnects.md): the individual links, RDMA, and cables.
- [Collective communication](../04-training-systems/collective-communication.md): the traffic these networks carry.
- [Tensor, pipeline and expert parallelism](../04-training-systems/tensor-pipeline-and-expert-parallelism.md): which parallelism sits on which tier.
- [Checkpointing and fault tolerance](../04-training-systems/checkpointing-and-fault-tolerance.md): living with link and switch failures.
- [Data loading and storage](../04-training-systems/data-loading-and-storage.md): what the storage fabric is for.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): an inference workload that leans on the network.
- [Power and datacentre constraints](../01-compute-fundamentals/power-and-datacentre-constraints.md): the power and cooling side of datacentre design.
- [NVIDIA GPU generations](nvidia-gpu-generations.md): the GPUs that the racks are built from.
- [Inference-specialised chips](inference-specialised-chips.md): racks of small chips that depend on fast links.

## Sources

- Al-Fares, Loukissas and Vahdat (2008), [A Scalable, Commodity Data Center Network Architecture](http://ccr.sigcomm.org/online/files/p63-alfares.pdf)
- Qian et al. (2024), [Alibaba HPN: A Data Center Network for Large Language Model Training](https://ennanzhai.github.io/pub/sigcomm24-hpn.pdf)
- Meta (2024), [RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)
- Meta (2026), [MetaRoCE: A New RDMA Transport Built for AI-Scale Ethernet](https://engineering.fb.com/2026/08/24/networking-traffic/metaroce-rdma-transport-ai-ethernet/)
- NVIDIA, [DGX SuperPOD reference architecture with DGX H100](https://docs.nvidia.com/dgx-superpod-reference-architecture-dgx-h100.pdf)
- NVIDIA, [DGX SuperPOD reference architecture with DGX GB200](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/_downloads/238ab33ee345a7241fc2f15eedc2ff6c/RA11338001-DSPGB200-ReferenceArch.pdf)
- NVIDIA, [DGX SuperPOD reference architecture with DGX Vera Rubin NVL72](https://docs.nvidia.com/dgx-superpod-reference-architecture-with-dgx-vera-rubin-nvl72.pdf)
- NVIDIA, [DGX GB200 user guide: hardware](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)
- NVIDIA (2024), [GB200 NVL72 delivers trillion-parameter LLM training and real-time inference](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference/)
- Austin et al. (2025), [How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/), in How to Scale Your Model
- Broadcom, [What is scale-up networking for AI clusters?](https://www.broadcom.com/topics/what-is-scale-up-networking-for-ai-clusters)
- Semiconductor Engineering, [AI Interconnect: Scale-Up vs. Scale-Out Explained](https://semiengineering.com/ai-interconnect-scale-up-vs-scale-out-explained/)
- Xu et al. (2026), [Towards Scale-Up Networking: Challenges and Open Questions](https://arxiv.org/pdf/2611.26156v1)
- UALink Consortium (2025), [UALink 200G 1.0 white paper](https://ualinkconsortium.org/wp-content/uploads/2025/04/UALink-1.0-White_Paper_FINAL.pdf)
- Open Compute Project (2025), [Introducing ESUN](https://www.opencompute.org/news/introducing-esun-advancing-ethernet-for-scale-up-ai-infrastructure-at-ocp/)
- Open Compute Project (2026), [The OCP ESUN 1.0 specification has been released](https://www.opencompute.org/news/the-ocp-esun-10-specification-has-been-released/)
- Ultra Ethernet Consortium (2025), [UEC launches Specification 1.0](https://ultraethernet.org/ultra-ethernet-consortium-uec-launches-specification-1-0-transforming-ethernet-for-ai-and-hpc-at-scale/)
- SemiAnalysis (2026), [InferenceX v2: NVIDIA Blackwell vs AMD vs Hopper](https://inferencex.semianalysis.com/blog/inferencex-v2-nvidia-blackwell-vs-amd-vs-hopper)
