# Data parallelism and FSDP

## In one sentence

Data parallelism gives every GPU a full copy of the model and a different slice of the batch, then averages their gradients; fully sharded data parallelism (FSDP) does the same but stores only a fraction of the model on each GPU, fetching the rest just before it is needed.

## Why it matters

- It is the simplest way to use many GPUs: more GPUs means more data processed per step.
- Plain data parallelism has a hard ceiling. The whole model, with its optimiser state, must fit on one GPU.
- FSDP removes that ceiling without changing the model's code, which is why it is the default way to train large models in PyTorch.

## The problem it solves

One GPU processes a batch too slowly. The obvious fix is to split the batch across many GPUs.

Two questions follow:

1. How do the GPUs stay in agreement, so that there is still one model being trained?
2. What happens when the model itself is too big for one GPU?

Data parallelism answers the first. FSDP answers the second.

## Part 1: plain data parallelism (DDP)

PyTorch's implementation is `DistributedDataParallel`, or DDP. Some vocabulary first:

- **Rank**: one training process, usually one per GPU.
- **Replica**: that process's copy of the model.
- **All-reduce**: a communication step in which every rank contributes a tensor and every rank receives the combined result. See [Collective communication](collective-communication.md).

### How it works, step by step

From the [DDP internals notes](https://docs.pytorch.org/docs/2.16/notes/ddp.html) and [API documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html):

1. **Start identical.** Rank 0 broadcasts its weights to every other rank, so all replicas begin from the same state.
2. **Split the data.** Each rank loads a different slice of the batch. DDP does not do this for you. The usual tool is `DistributedSampler`.
3. **Forward and backward, locally.** Each rank runs an ordinary forward and backward pass on its own slice.
4. **Average the gradients.** An all-reduce computes the mean of each gradient across all ranks. Every rank now holds the same averaged gradient.
5. **Step, locally.** Each rank runs its own optimiser. Since all started equal and received equal gradients, they stay equal.

Note what is never sent: the weights (after step 1) and the data. Only gradients cross the network.

### Why averaging gives the right answer

The loss is an average over examples. So the gradient of the full batch is the average of the gradients of equal-sized slices. The first half of the snippet further down checks this numerically.

### Two tricks that make it fast

[Li et al. (2020)](https://arxiv.org/pdf/2006.15704) describe how DDP keeps communication cheap.

**Bucketing.**

- Communication is inefficient on small tensors, and a model has many small parameters.
- So DDP groups gradients into buckets, 25 MiB by default, and sends each bucket as one all-reduce.

**Overlap.**

- Waiting for the whole backward pass before communicating wastes time.
- Buckets are filled in roughly the reverse order of the model's parameters, which is the order in which the backward pass produces gradients.
- As soon as a bucket is complete, its all-reduce starts in the background while the backward pass continues.
- The paper measured speed-ups of 38% on ResNet and 35% on BERT from this overlap.

With these, the paper reports near-linear scaling to 256 GPUs.

![Diagram: Two timelines of the backward pass and the update that follows it. In the first, the gradients of layers 4 to 1 are sent only after the whole backward pass, and the GPU waits for all four. In the second, each layer's gradients are sent while the next layer is being computed, so the GPU waits only for the last one and finishes earlier](../../visuals/diagrams/hardware-engineering/04-training-systems/bucket-overlap.svg)

Diagram: the backward pass and the update of one step. The gradients on the network (yellow) take just as long in both timelines. In the second, three of the four are sent while the GPU is busy anyway. The picture is simplified: one layer fills exactly one bucket, the lengths are made up, and the forward pass is left out. Source: [data_parallelism_and_fsdp_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/data_parallelism_and_fsdp_diagrams.py).

### The ceiling

Every rank holds everything: weights, gradients and optimiser state. Adding GPUs adds throughput, but frees no memory.

Using the 16 bytes per parameter from [Training memory accounting](training-memory-accounting.md), a 7.5-billion-parameter model needs 120 GB of model states on every GPU. No number of extra GPUs helps.

## Part 2: ZeRO, removing the redundancy

[ZeRO](https://arxiv.org/pdf/1910.02054) (Zero Redundancy Optimizer) starts from one observation. If 64 GPUs each hold an identical copy of the optimiser state, 63 of those copies are redundant.

So split ("shard") the state: each rank keeps only $1/N_d$ of it, where $N_d$ is the number of ranks. ZeRO does this in three stages.

| Stage | What is sharded | Model-state memory per rank | Communication per step |
|---|---|---|---|
| Plain DP | Nothing | $16\Psi$ | $2\Psi$ |
| 1 | Optimiser states | $4\Psi + 12\Psi/N_d$ | $2\Psi$ |
| 2 | + gradients | $2\Psi + 14\Psi/N_d$ | $2\Psi$ |
| 3 | + parameters | $16\Psi/N_d$ | $3\Psi$ |

Here $\Psi$ is the parameter count, and memory is in bytes for mixed-precision Adam.

![Diagram: Four rows of bars for the memory each GPU holds, with columns for weights, gradients and optimiser state. Plain data parallelism holds all three in full, 120 GB. Stage 1 keeps 1/64 of the optimiser state, 31.4 GB in total. Stage 2 also keeps 1/64 of the gradients, 16.6 GB. Stage 3 also keeps 1/64 of the weights, 1.9 GB](../../visuals/diagrams/hardware-engineering/04-training-systems/zero-stages.svg)

Diagram: the 7.5-billion-parameter model from the previous section on 64 GPUs, drawn to scale. Blue is a full copy. Yellow is the copy that the stage splits for the first time: the sliver is what each GPU keeps, and the dashed box is what it no longer holds. The master weights, 30 of the 90 GB, are counted with the optimiser state, as in the table. Source: [data_parallelism_and_fsdp_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/data_parallelism_and_fsdp_diagrams.py).

How each stage is possible:

- **Stage 1.** Each rank only needs the optimiser state for the slice of weights it is responsible for updating. After updating, the new weights are shared with everyone.
- **Stage 2.** A rank only needs the averaged gradient for its own slice. So each gradient is reduced directly to the rank that owns it.
- **Stage 3.** A rank does not even keep the full weights. It fetches each layer's weights from the other ranks just before using them and discards them straight after.

Stage 3 costs 1.5 times the communication of plain data parallelism, because weights must be fetched for both the forward and the backward pass.

### The numbers

```python
import numpy as np

# Part 1: averaging per-device gradients reproduces the full-batch gradient
rng = np.random.default_rng(0)
X, y, w = rng.normal(size=(16, 3)), rng.normal(size=16), rng.normal(size=3)
grad = lambda Xb, yb: 2 * Xb.T @ (Xb @ w - yb) / len(yb)

ranks = 4
local = [grad(X[r::ranks], y[r::ranks]) for r in range(ranks)]   # each device sees its own quarter
print(np.allclose(np.mean(local, axis=0), grad(X, y)))            # True

# Part 2: model-state memory per device under ZeRO (psi parameters, n_d devices, K = 12)
def zero_gb(psi, n_d, stage, K=12):
    return {0: (2 + 2 + K) * psi,                 # plain data parallelism: everything replicated
            1: 4 * psi + K * psi / n_d,           # optimiser states sharded
            2: 2 * psi + (2 + K) * psi / n_d,     # + gradients sharded
            3: (2 + 2 + K) * psi / n_d}[stage] / 1e9  # + parameters sharded

for stage in range(4):
    print(stage, round(zero_gb(7.5e9, 64, stage), 1))
```

Output:

```
True
0 120.0
1 31.4
2 16.6
3 1.9
```

Walking through it:

1. **Part 1.** Four ranks each compute a gradient on a quarter of the data. Their mean equals the gradient on all 16 examples. This is the whole basis of data parallelism.
2. **`zero_gb`** encodes the table above. `K = 12` is the 12 bytes per parameter of 32-bit master weights plus Adam's two moments.
3. **The loop** evaluates a 7.5-billion-parameter model on 64 GPUs. The results, 120, 31.4, 16.6 and 1.9 GB, reproduce the figures in the ZeRO paper's own table.

A model that could not fit on any GPU now needs under 2 GB of model states per GPU.

## Part 3: FSDP, stage 3 in PyTorch

FSDP is PyTorch's implementation of the stage 3 idea, described by [Zhao et al. (2023)](https://arxiv.org/pdf/2304.11277). The [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) sums it up as a decomposition of DDP's all-reduce into two halves: a reduce-scatter and an all-gather.

### How it works, step by step

The model is divided into **units**, typically one transformer layer each. At rest, every rank holds $1/N$ of each unit's weights.

For each unit, in the forward pass:

1. **All-gather.** Every rank collects the missing shards from its peers and now holds the unit's full weights.
2. **Compute** the unit's forward pass.
3. **Free** the gathered shards, returning to the sharded state.

In the backward pass, per unit:

1. **All-gather** the weights again.
2. **Compute** the unit's backward pass, producing a full local gradient.
3. **Reduce-scatter.** Gradients are summed across ranks, and each rank receives only its own shard of the result.
4. **Free** the gathered weights.

Finally, each rank's optimiser updates its shard of the weights using its shard of the gradients. The optimiser state is therefore sharded too, with no extra effort.

![Animation: four GPUs gathering, using and freeing one layer at a time, with a memory bar under each](../../visuals/gifs/hardware-engineering/04-training-systems/fsdp-gather-use-free.gif)

Animation: the forward pass on four GPUs for a model of four layers. At rest each GPU stores one quarter of every layer. For each layer in turn, every GPU collects the other shards into a working copy, computes the layer, and frees the copy. The memory bar shows a quarter of the model at rest and a peak of the shards plus one full layer. With only four layers that peak is 50%; with many layers, one layer is a far smaller addition. Source: [data_parallelism_and_fsdp.py](../../visuals/src/hardware-engineering/04-training-systems/data_parallelism_and_fsdp.py).

### What sets the peak memory

The paper states it directly: memory is proportional to the size of the sharded model plus the size of the largest fully gathered unit.

This gives a clear tuning rule:

- **Smaller units** lower the peak, but need more communication calls.
- **Larger units** mean fewer calls, but more memory in use at once.

### Making it fast

- **Prefetching.** The all-gather for the next unit is issued before the current unit finishes, so communication overlaps with compute. Backward prefetching improved throughput on a 175-billion-parameter GPT by about 18%.
- **Rate limiting.** At most two all-gathers are in flight at once, which keeps memory use steady.
- **Hybrid sharding.** Shard only within a group of GPUs, such as one server, and replicate across groups. The heavy weight traffic then stays on the fast links inside a server.
- **Mixed precision built in.** The tutorial's example gathers weights as `bfloat16` for the arithmetic and reduces gradients in `float32`. See [Mixed precision training](mixed-precision-training.md).

In practice, the tutorial applies `fully_shard` to each layer and then to the root model, and constructs the optimiser afterwards.

### Results

From the FSDP paper:

- DDP ran out of memory on T5 models above 2.28 billion parameters. FSDP trained the 11-billion-parameter version.
- At sizes both could run, their speeds were similar.
- A 175-billion-parameter GPT trained on 512 A100 GPUs at more than 173 teraFLOPs per GPU, scaling linearly from 128 to 512 GPUs.

Related options exist outside PyTorch core. [DeepSpeed](https://deepspeed.readthedocs.io/en/latest/zero3.html) exposes the three ZeRO stages as a setting, and can also offload state to CPU memory or NVMe disks (ZeRO-Offload and ZeRO-Infinity).

## When data parallelism stops scaling

Communication per step depends on model size, not batch size. Compute per step depends on both.

So if each GPU gets too small a slice of the batch, compute finishes quickly and the GPU waits on the network. [How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/) turns this into a rule: data parallelism and FSDP stay limited by compute only while the per-device batch exceeds the ratio of the chip's compute speed to its network bandwidth. For the accelerator it analyses, that threshold is roughly 850 to 2,550 tokens per chip, depending on how many network directions are used.

Other limits:

- Activations are not sharded. Each rank still stores the activations for its own slice of the batch.
- With FSDP, one unit's full weights must still fit on a GPU.

When these bite, the model itself must be split. See [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md).

![Diagram: the same batch of four examples and four-layer model, drawn four times and shared between two GPUs. Data parallelism splits the examples, tensor parallelism halves every matrix, pipeline parallelism gives each GPU two layers, and expert parallelism gives each GPU two of the four experts in every layer.](../../visuals/diagrams/hardware-engineering/04-training-systems/four-ways-to-split.svg)

Diagram: the choices beyond data parallelism. Data parallelism, in the first column, cuts only the batch, so every GPU runs the whole model. FSDP stores the weights in pieces but runs the same way. The other three cut the model itself: inside each matrix, between layers, or between the experts of a mixture-of-experts model. The cut is yellow, and grey is what a method leaves whole. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

## Trade-offs

| Approach | Model states per GPU | Communication | Use when |
|---|---|---|---|
| DDP | Everything | Lowest, gradients only | The model fits comfortably on one GPU |
| ZeRO stage 1 or 2 | Weights, plus shards of the rest | Same as DDP | Optimiser state is what does not fit |
| FSDP (stage 3) | A shard of everything | 1.5 times DDP | The model does not fit on one GPU |
| Hybrid sharding | In between | Less cross-server traffic | The links between servers are the bottleneck |

## Common confusions

- **"Data parallelism splits the model across GPUs."** It splits the data. Each GPU runs the whole model. FSDP shards the storage of the weights, but each GPU still computes every layer in full.
- **"FSDP is a different training algorithm."** The gradients and updates are the same as DDP. Only where the numbers are stored, and when they move, differs.
- **"More GPUs with DDP lets me train a bigger model."** It lets you process a bigger batch. Memory per GPU is unchanged.
- **"Each GPU using batch size 8 means a batch of 8."** The effective batch is 8 times the number of ranks, which matters for the learning rate.
- **"FSDP reduces activation memory."** It shards model states only.

## Related concepts

- [Training memory accounting](training-memory-accounting.md): the 16 bytes per parameter that ZeRO divides up.
- [Collective communication](collective-communication.md): all-reduce, all-gather and reduce-scatter in detail.
- [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md): splitting the model's computation, not just its storage.
- [Activation checkpointing and gradient accumulation](activation-checkpointing-and-gradient-accumulation.md): skipping synchronisation while accumulating.
- [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md): the optimiser state being sharded.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): the links between GPUs.

## Sources

- PyTorch documentation, [How DistributedDataParallel works internally](https://docs.pytorch.org/docs/2.16/notes/ddp.html)
- PyTorch documentation, [DistributedDataParallel](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html)
- Li et al. (2020), [PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/pdf/2006.15704)
- Rajbhandari et al. (2019), [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/pdf/1910.02054)
- Zhao et al. (2023), [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/pdf/2304.11277)
- PyTorch tutorials, [Getting Started with Fully Sharded Data Parallel (FSDP2)](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- DeepSpeed documentation, [ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)
- [How to Parallelize a Transformer for Training, How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/)
