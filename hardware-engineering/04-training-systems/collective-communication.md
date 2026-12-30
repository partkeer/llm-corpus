# Collective communication

## In one sentence

A collective is a communication operation that a whole group of GPUs performs together, such as "everyone add up your gradients and everyone receive the total", and a small set of these operations carries almost all the traffic in distributed training.

## Why it matters

- Every form of training parallelism is defined by which collective it uses, and where.
- Collectives decide how well training scales. A step is only as fast as its compute plus whatever communication cannot be hidden behind that compute.
- Many distributed-training failures (hangs, timeouts) show up inside a collective, even when the cause is elsewhere.

## The problem it solves

Suppose 1,000 GPUs each hold a gradient and all need the average.

The naive design sends everything to one coordinator, which averages and sends the result back. That machine's network link carries 1,000 times the traffic of anyone else's. It is a bottleneck.

Early distributed training used a version of this design, called a parameter server. [Horovod](https://arxiv.org/pdf/1802.05799) reported that standard distributed TensorFlow lost about half its resources to communication overhead on 128 GPUs. Replacing the parameter server with an all-reduce among peers brought scaling efficiency to 88%.

A collective spreads the work so that no participant carries more than its share.

## The vocabulary

Take $k$ ranks (processes, usually one per GPU), each holding a buffer of $N$ numbers. The definitions below follow the [NCCL documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html).

| Collective | What happens | Each rank ends with |
|---|---|---|
| Broadcast | One root rank copies its buffer to everyone | The root's $N$ numbers |
| Reduce | Buffers are combined (for example summed) element by element | Only the root has the result |
| All-reduce | The same, but everyone receives the result | The $N$ combined numbers |
| All-gather | Buffers are concatenated in rank order | All $k \times N$ numbers |
| Reduce-scatter | Buffers are combined, then the result is cut into $k$ equal blocks | One block of the result |
| All-to-all | Each rank's buffer has one chunk addressed to each rank | The chunks addressed to it |

A tiny example with three ranks holding `[1, 2, 3]`, `[10, 20, 30]` and `[100, 200, 300]`:

- **All-reduce (sum)**: every rank ends with `[111, 222, 333]`.
- **Reduce-scatter**: rank 0 gets `[111]`, rank 1 gets `[222]`, rank 2 gets `[333]`.
- **All-gather**: every rank ends with all nine numbers in rank order.

![Diagram: three ranks start with 1, 2, 3 and 10, 20, 30 and 100, 200, 300. Six tables show what they hold afterwards. Broadcast copies rank 0's row to all. Reduce leaves the sums 111, 222, 333 at rank 0, all-reduce leaves them at every rank, and reduce-scatter leaves one at each. All-to-all swaps rows and columns. All-gather gives every rank all nine numbers.](../../visuals/diagrams/hardware-engineering/04-training-systems/six-collectives.svg)

Diagram: the example above, for all six collectives. The colour of a number shows which rank it came from, and sums (yellow) belong to nobody in particular. Three of the operations only move or copy numbers. The other three also add them, and differ in who gets the result. Rank 0 is taken as the root of the broadcast and the reduce. Source: [collective_communication_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/collective_communication_diagrams.py).

Two identities from the NCCL documentation are worth remembering:

- A reduce followed by a broadcast equals an all-reduce.
- A reduce-scatter followed by an all-gather equals an all-reduce.

The second is the key to [FSDP](data-parallelism-and-fsdp.md).

## Where each one appears in training

| Collective | Used by | Carrying |
|---|---|---|
| Broadcast | DDP start-up | Initial weights from rank 0 |
| All-reduce | Data parallelism | Gradients, averaged every step |
| All-reduce | Tensor parallelism | Partial layer outputs, summed twice per layer in each direction |
| All-gather | FSDP | Weight shards, reassembled before each unit runs |
| Reduce-scatter | FSDP | Gradients, each rank keeping only its shard |
| All-to-all | Expert parallelism | Tokens, sent to whichever GPU hosts their expert |
| Point-to-point send and receive | Pipeline parallelism | Activations between neighbouring stages |

Details are in [Data parallelism and FSDP](data-parallelism-and-fsdp.md) and [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md).

## How an all-reduce is actually carried out

The definition says what the result is, not how the bytes move. The classic method is the ring.

### The ring algorithm, step by step

Arrange the $N$ ranks in a circle. Each rank only ever sends to its right-hand neighbour. Cut each buffer into $N$ chunks.

**Phase 1: reduce-scatter** ($N-1$ rounds)

1. In round 0, each rank sends one chunk to its neighbour: rank $r$ sends chunk $r$.
2. The neighbour adds what it receives to its own copy of that chunk.
3. In the next round, each rank passes on the chunk it has just updated.
4. After $N-1$ rounds, each chunk has travelled all the way round and collected every rank's contribution. Each rank holds exactly one finished chunk.

**Phase 2: all-gather** ($N-1$ rounds)

1. Each rank sends its finished chunk to its neighbour, which overwrites its own copy.
2. In each further round, ranks pass on the finished chunk they have just received.
3. After $N-1$ rounds, every rank has every finished chunk.

This is the algorithm analysed by [Patarasuk and Yuan (2009)](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf) and popularised for deep learning by Horovod.

![Animation: four GPUs in a ring passing chunks to their neighbours, three steps of reduce-scatter then three of all-gather](../../visuals/gifs/hardware-engineering/04-training-systems/ring-all-reduce.gif)

Animation: the ring with four GPUs, as in the simulation below. Each chunk carries four small squares, one per GPU, and a filled square means that GPU's gradient is included. In the three reduce-scatter steps every GPU passes one chunk to its neighbour, which adds it, until each GPU holds one finished chunk, shown in green. In the three all-gather steps the finished chunks travel round the ring and overwrite the unfinished copies. Every link carries exactly one chunk in every step, and the total is $2(N-1) = 6$ steps. Source: [collective_communication.py](../../visuals/src/hardware-engineering/04-training-systems/collective_communication.py).

### A runnable simulation

```python
import numpy as np

N, size = 4, 8                                     # 4 ranks, 8 numbers each
rng = np.random.default_rng(0)
data = [rng.integers(0, 10, size) for _ in range(N)]
chunks = lambda v: np.split(v, N)                  # N equal chunks

# The basic collectives, written as plain functions over a list of per-rank buffers
all_reduce     = lambda bufs: [sum(bufs) for _ in bufs]
reduce_scatter = lambda bufs: [chunks(sum(bufs))[r] for r in range(N)]
all_gather     = lambda bufs: [np.concatenate(bufs) for _ in bufs]

rs_then_ag = all_gather(reduce_scatter(data))
print(all(np.array_equal(a, b) for a, b in zip(all_reduce(data), rs_then_ag)))   # True

# Ring all-reduce: each rank only ever talks to its neighbour
buf = [chunks(d.copy()) for d in data]             # buf[rank][chunk]
sent = 0
for step in range(N - 1):                          # phase 1: reduce-scatter
    msgs = [(r, (r - step) % N, buf[r][(r - step) % N].copy()) for r in range(N)]
    for r, c, payload in msgs:
        buf[(r + 1) % N][c] = buf[(r + 1) % N][c] + payload; sent += payload.size
for step in range(N - 1):                          # phase 2: all-gather
    msgs = [(r, (r + 1 - step) % N, buf[r][(r + 1 - step) % N].copy()) for r in range(N)]
    for r, c, payload in msgs:
        buf[(r + 1) % N][c] = payload; sent += payload.size

ok = all(np.array_equal(np.concatenate(buf[r]), sum(data)) for r in range(N))
print(ok, sent // N, 2 * (N - 1) * size // N)      # True 12 12
```

Output:

```
True
True 12 12
```

Walking through it:

1. **The three lambdas** define the collectives by their results only: what each rank should end up holding.
2. **`rs_then_ag`** confirms the identity: reduce-scatter then all-gather gives the same result as all-reduce.
3. **`buf`** is the real state: `buf[r][c]` is rank `r`'s copy of chunk `c`.
4. **Phase 1.** In each round, `msgs` first collects what every rank sends (so that all sends in a round happen at once). Each receiver then adds the payload to its chunk.
5. **Phase 2.** The same pattern, but the receiver overwrites its chunk with the finished one.
6. **Result.** Every rank holds the full sum. Each rank sent 12 numbers, which equals $2(N-1)/N$ times its buffer of 8.

### Why the ring is good, and where it fails

Patarasuk and Yuan prove a lower bound: in any all-reduce of $X$ items among $N$ processes, some process must communicate at least about $2(N-1)X/N$ items. The ring meets it. It is bandwidth optimal.

The striking consequence: each rank sends roughly twice its own buffer, however many ranks there are. Traffic per GPU does not grow with cluster size.

The weakness is the number of rounds, $2(N-1)$. Each round carries a fixed delay (latency), so:

- For large buffers, bandwidth dominates and the ring is ideal.
- For small buffers or thousands of GPUs, the fixed delays dominate. The paper notes the ring is not latency optimal.

### Trees and hierarchies

[NVIDIA's NCCL 2.4 article](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/) describes the fix used at scale.

- **Double binary trees.** Data is reduced up a tree and broadcast back down, so the number of rounds grows with the logarithm of the number of GPUs. Two complementary trees each carry half the data, which keeps full bandwidth.
- **Result.** Up to 180 times lower latency than rings at 24,000 GPUs.
- **Hierarchical rings.** Reduce-scatter within a server, all-reduce between servers, then all-gather within a server.

| Algorithm | Bandwidth | Latency grows as | Best for |
|---|---|---|---|
| Parameter server | Bottleneck at the server | Constant | Small clusters |
| Ring | Optimal | Number of GPUs | Large buffers, modest GPU counts |
| Double binary tree | Full | Logarithm of GPU count | Very large GPU counts |
| Hierarchical ring | Good | Between the two | Clusters of multi-GPU servers |

![Diagram: eight GPUs joined in four ways. All send to one parameter server: 2 steps. In a ring, each sends to the next: 14 steps. In two rings of four, one per server, with links between the servers: 8 steps. In two binary trees over the same eight GPUs: 6 steps.](../../visuals/diagrams/hardware-engineering/04-training-systems/all-reduce-shapes.svg)

Diagram: the four rows of the table for $N = 8$ GPUs. The longest chain of messages (yellow) sets the delay: each one has to wait for the one before. The chain is run twice, once to collect the sum and once to hand it out, so the steps are twice its length (my arithmetic). Grey frames are servers with four GPUs each. A brighter circle passes data on in one tree and is a leaf of the other. Source: [collective_communication_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/collective_communication_diagrams.py).

## A rough cost model

The time for a collective is approximately:

$$\text{time} \approx \text{rounds} \times \text{latency per round} + \frac{\text{bytes sent per rank}}{\text{bandwidth}}$$

A worked estimate (my arithmetic, ignoring latency and any overlap with compute):

- A 7-billion-parameter model has 14 GB of 16-bit gradients.
- A ring all-reduce sends about twice that per rank: 28 GB.
- [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) quotes 160 GB/s for NVLink within a server and 50 GB/s for InfiniBand between servers.
- That gives about 0.18 seconds inside a server and 0.56 seconds across servers.

This is why the slow links matter so much, and why systems work to hide communication behind compute, as described next.

## Making collectives cheap in practice

- **Overlap with compute.** Start the collective as soon as its data is ready and keep computing. DDP does this with gradient buckets, FSDP with prefetched all-gathers.
- **Batch small tensors.** Collectives are inefficient on small buffers, so gradients are grouped into buckets ([Li et al. (2020)](https://arxiv.org/pdf/2006.15704)).
- **Match the topology.** Keep the most frequent, blocking collectives on the fastest links. Tensor parallelism stays inside a server.
- **Send fewer bytes.** Lower-precision gradients and weights shrink every collective. See [Mixed precision training](mixed-precision-training.md).
- **Restrict the pattern.** DeepSeek-V3 limits each token's experts to at most 4 servers to cut cross-server all-to-all traffic.

## NCCL

NCCL (NVIDIA Collective Communications Library, pronounced "nickel") is the library that PyTorch uses for collectives on NVIDIA GPUs. According to its [overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html):

- It provides the collectives in the table above, plus point-to-point send and receive.
- It is topology-aware: it discovers how the GPUs are connected and chooses routes accordingly.
- It works over PCIe, NVLink, InfiniBand and ordinary IP sockets.
- Its interface closely follows MPI, the long-standing standard from scientific computing.

Large labs tune it further. [Llama 3](https://arxiv.org/pdf/2407.21783) was trained with a fork called NCCLX, adjusted for the long delays of a very large network.

## When collectives go wrong

A collective needs every rank to take part, in the same order, with the same sizes.

- The NCCL documentation warns that inconsistent calls can cause hangs, crashes or data corruption.
- The [DDP notes](https://docs.pytorch.org/docs/2.16/notes/ddp.html) say that a mismatch in all-reduce order across processes can give wrong results or hang the backward pass.
- [Meta's reliability study](https://arxiv.org/pdf/2410.21680) cautions that an apparent network timeout can arise simply because another rank never started the collective.

So a hang inside a collective usually means one rank took a different path through the code, or died, not that the network failed.

## Common confusions

- **"All-reduce means everything is sent to one place."** That is the parameter-server design it replaced. In a ring, each rank talks only to a neighbour.
- **"More GPUs means more gradient traffic per GPU."** With a bandwidth-optimal algorithm, each rank sends about twice its buffer whatever the count. What grows is latency.
- **"All-gather and all-reduce are the same size."** All-reduce leaves each rank with $N$ numbers. All-gather leaves each with $k \times N$.
- **"All-to-all is just a bigger all-gather."** In all-to-all, each rank sends different data to each destination. Nothing is duplicated to everyone.
- **"Communication time is simply added to the step."** Only the part that cannot overlap with compute adds to the step time.

## Related concepts

- [Data parallelism and FSDP](data-parallelism-and-fsdp.md): all-reduce, all-gather and reduce-scatter at work.
- [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md): blocking all-reduces and all-to-all.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): the links collectives run over.
- [Mixed precision training](mixed-precision-training.md): fewer bytes per number sent.
- [Checkpointing and fault tolerance](checkpointing-and-fault-tolerance.md): what happens when one rank dies mid-collective.
- [Interconnects](../01-compute-fundamentals/interconnects.md): NVLink, InfiniBand and RDMA in detail.
- [Cluster networking](../06-hardware-landscape/cluster-networking.md): fat trees and why few large flows are hard to balance.

## Sources

- NVIDIA, [NCCL: Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- NVIDIA, [Overview of NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html)
- NVIDIA (2019), [Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)
- Sergeev and Del Balso (2018), [Horovod: fast and easy distributed deep learning in TensorFlow](https://arxiv.org/pdf/1802.05799)
- Patarasuk and Yuan (2009), [Bandwidth Optimal All-reduce Algorithms for Clusters of Workstations](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf)
- Li et al. (2020), [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/pdf/2006.15704)
- PyTorch documentation, [How DistributedDataParallel works internally](https://docs.pytorch.org/docs/2.16/notes/ddp.html)
- Kokolis et al. (2024), [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/pdf/2410.21680)
- Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783)
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437)
