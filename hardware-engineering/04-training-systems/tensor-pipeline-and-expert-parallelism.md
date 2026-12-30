# Tensor, pipeline and expert parallelism

## In one sentence

These are three ways of cutting one model into pieces that live on different GPUs: tensor parallelism cuts each layer's matrices, pipeline parallelism cuts the stack of layers into stages, and expert parallelism spreads the experts of a mixture-of-experts model across devices.

## Why it matters

- [Data parallelism](data-parallelism-and-fsdp.md) only splits the batch. When one layer's work or one sequence's activations are too much for a single GPU, the model itself must be split.
- Each method communicates at a different point and in a different amount. Choosing well decides whether GPUs compute or wait.
- Every frontier model is trained with several of these at once. Reading a training paper requires knowing what "TP=8, PP=16, DP=128" means.

## The problem they solve

Data parallelism, even with FSDP, still asks each GPU to compute every layer in full for its share of the batch. That fails when:

- The activations for even one sequence do not fit.
- There are so many GPUs that each would receive too small a slice of the batch to be worth the communication.

The alternative is model parallelism: several GPUs cooperate on the same sequences.

![Diagram: the same batch of four examples and four-layer model, drawn four times and shared between two GPUs. Data parallelism splits the examples, tensor parallelism halves every matrix, pipeline parallelism gives each GPU two layers, and expert parallelism gives each GPU two of the four experts in every layer.](../../visuals/diagrams/hardware-engineering/04-training-systems/four-ways-to-split.svg)

Diagram: one small mixture-of-experts model, cut between two GPUs in four ways. Follow the cut (yellow). What it does not touch is grey: with data parallelism, for example, each GPU has a copy of the whole model. The counts in the last row are for the simplest version of each method. The last three are for the forward pass, and the backward pass repeats them. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

## Part 1: tensor parallelism

### The idea

Split each weight matrix across $t$ GPUs. Every GPU holds $1/t$ of every layer and does $1/t$ of each matrix multiplication. Introduced for transformers in [Megatron-LM](https://arxiv.org/pdf/1909.08053).

The art is in choosing the cuts so that GPUs can work alone for as long as possible.

### How it works, step by step

Take the feed-forward block (see [Feed-forward and activations](../../theory/02-architecture/feed-forward-and-activations.md)). It computes $\text{act}(XA)\,B$: multiply by a first matrix $A$, apply an activation, multiply by a second matrix $B$.

1. **Split $A$ by columns.** GPU $i$ holds a slice of columns $A_i$ and computes $XA_i$. This is a slice of the hidden units.
2. **Apply the activation locally.** The activation acts on each number independently, so no communication is needed.
3. **Split $B$ by rows.** GPU $i$ holds exactly the rows $B_i$ that multiply its slice of hidden units, and computes a partial output.
4. **Sum the partial outputs.** One [all-reduce](collective-communication.md) adds them, giving every GPU the full result.

Attention is cut the same way, by heads:

- Each GPU holds the query, key and value projections for a subset of heads and runs those heads locally.
- The output projection is split by rows, followed by one all-reduce.

Per layer, this costs two all-reduces in the forward pass and two in the backward pass.

![Animation: a feed-forward block cut between two GPUs, with one all-reduce adding the partial outputs](../../visuals/gifs/hardware-engineering/04-training-systems/tensor-parallel-split.gif)

Animation: the feed-forward block $Y = \text{act}(XA)B$, first on one GPU. Then $A$ is cut by columns and $B$ by rows, and each GPU receives one half of each. Each GPU computes its own half of the hidden units and a partial output ($Y_1$, $Y_2$) without talking to the other. One all-reduce adds the two partial outputs, giving the same $Y$ as the single GPU. Source: [tensor_pipeline_and_expert_parallelism.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism.py).

### A runnable check

```python
import numpy as np

rng = np.random.default_rng(0)
d, f = 8, 32
X = rng.normal(size=(4, d))                  # 4 tokens, hidden size 8
A = rng.normal(size=(d, f))                  # first feed-forward matrix
B = rng.normal(size=(f, d))                  # second feed-forward matrix
act = lambda z: np.maximum(z, 0)             # any element-wise activation works

reference = act(X @ A) @ B                   # one device

# Two devices: split A by columns and B by rows
halves = [slice(0, f // 2), slice(f // 2, f)]
partials = [act(X @ A[:, h]) @ B[h, :] for h in halves]   # each device works alone
combined = partials[0] + partials[1]         # one all-reduce (a sum) at the end

print(np.allclose(reference, combined))      # True

# Pipeline bubble: fraction of time devices sit idle, (p - 1) / (v * m)
bubble = lambda p, m, v=1: (p - 1) / (v * m)
print(bubble(8, 8), bubble(8, 64), bubble(8, 64, v=4))    # 0.875 0.109375 0.02734375
```

Walking through the first half (the last two lines belong to Part 2):

1. **`reference`** is the block computed on one device.
2. **`halves`** gives each of two devices half of the 32 hidden units.
3. **`partials`** is each device's own work: `A[:, h]` is its columns of the first matrix, `B[h, :]` its rows of the second. Nothing is exchanged.
4. **`combined`** adds the two partial outputs. This addition is the all-reduce.
5. **Result.** The split computation matches the single-device one exactly.

### What it costs

The all-reduces sit on the critical path. The next layer cannot start until they finish, so they cannot be hidden behind other work.

- [Narayanan et al. (2021)](https://arxiv.org/pdf/2104.04473) give the volume per layer as $8\,bsh\,(t-1)/t$ for batch $b$, sequence length $s$ and hidden size $h$. It is activations that travel, so the volume grows with the amount of data.
- Their advice: use tensor parallelism up to the number of GPUs in one server, where the links are fastest, and no further.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/) reaches a similar limit by analysis: beyond roughly 8 to 16 ways, most models become limited by communication.

### Sequence parallelism

Tensor parallelism leaves some parts replicated on every GPU, such as layer normalisation and dropout. [Korthikanti et al. (2022)](https://arxiv.org/pdf/2205.05198) split those regions along the sequence instead, so each GPU handles a share of the tokens there.

Activation memory per layer then falls by the full factor $t$, with no extra communication volume.

## Part 2: pipeline parallelism

### The idea

Cut the model by depth. With $p$ stages, GPU 1 holds the first group of layers, GPU 2 the next, and so on. Activations pass from one stage to the next, like a factory line.

Communication is light: one activation tensor between neighbouring stages. The difficulty is idleness.

### The bubble

If a single batch travels down the line, only one stage works at a time. The fix, from [GPipe](https://arxiv.org/pdf/1811.06965), is to split the batch into $m$ **micro-batches** and send them one after another, so that several stages are busy at once.

Some idleness remains. At the start, later stages wait for the first micro-batch to arrive. At the end, earlier stages have nothing left to do. This idle time is the **pipeline bubble**.

Narayanan et al. give its size as a fraction of useful time:

$$\text{bubble fraction} = \frac{p-1}{m}$$

The last line of the snippet evaluates this (my arithmetic):

| Stages $p$ | Micro-batches $m$ | Interleaving $v$ | Bubble fraction |
|---|---|---|---|
| 8 | 8 | 1 | 87.5% |
| 8 | 64 | 1 | 10.9% |
| 8 | 64 | 4 | 2.7% |

So the first rule is: use many more micro-batches than stages. GPipe found the bubble negligible once $m \geq 4p$.

Gradients from all micro-batches are accumulated and applied once per batch, exactly as in [gradient accumulation](activation-checkpointing-and-gradient-accumulation.md). The result is the same as training without a pipeline.

![Animation: one pipeline step on four GPUs with 4, 8 and 16 micro-batches](../../visuals/gifs/hardware-engineering/04-training-systems/pipeline-bubble.gif)

Animation: one training step on a line of 4 GPUs, drawn three times at the same width. Blue cells are forward work, violet cells are backward work, and dark red cells are a GPU waiting. With 4 micro-batches the bubble is 3 / 4 = 75%. With 8 it is 37.5% and with 16 it is 18.75%: each micro-batch is a smaller piece, so the wait for the first one to arrive is shorter. Source: [tensor_pipeline_and_expert_parallelism.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism.py).

### Schedules

The order in which forward and backward passes run matters for memory.

| Schedule | How it runs | Activations held | Bubble |
|---|---|---|---|
| All-forward, all-backward (GPipe) | Every micro-batch forward, then every one backward | All $m$ micro-batches | $(p-1)/m$ |
| 1F1B | After a warm-up, alternate one forward with one backward | At most $p$ micro-batches | $(p-1)/m$ |
| Interleaved 1F1B | Each GPU holds $v$ smaller, non-adjacent chunks of layers | At most $p$ micro-batches | $(p-1)/(v \cdot m)$ |

- 1F1B saves memory because a micro-batch's activations are freed as soon as its backward pass is done.
- Interleaving shrinks the bubble by a factor $v$, but communication also rises by a factor $v$, because activations change GPU more often.

![Diagram: two timetables for eight micro-batches on four GPUs, both 22 time slots long. With all forward passes first, GPU 1 holds the activations of all eight micro-batches. With forward and backward passes alternating, it never holds more than four. Every GPU waits in 6 slots either way.](../../visuals/diagrams/hardware-engineering/04-training-systems/pipeline-schedules.svg)

Diagram: the first two rows of the table for $p = 4$ GPUs and $m = 8$ micro-batches, numbered in the cells. GPU 1 holds the activations of far fewer micro-batches (yellow) when passes alternate. The empty cells move but their number does not: 6 idle slots for 16 busy ones is the $(p-1)/m = 37.5\%$ of the formula. A forward and a backward pass are drawn equally long, which is a simplification. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

Stages should also do equal work. Llama 3's pipeline put only the embedding on the first stage and only the output layer and loss on the last, to keep the stages balanced ([Meta (2024)](https://arxiv.org/pdf/2407.21783)).

## Part 3: expert parallelism

### The idea

In a [mixture-of-experts (MoE)](../../theory/02-architecture/mixture-of-experts.md) model, each feed-forward block is replaced by many alternative blocks, called experts. A small router sends each token to only a few of them.

Since each token uses only a few experts, the experts can live on different GPUs. That is expert parallelism: with $E$ experts and degree $EP$, each GPU holds $E/EP$ experts.

The theory note has an animation of the routing itself, one token at a time, under [How one MoE layer works, step by step](../../theory/02-architecture/mixture-of-experts.md#how-one-moe-layer-works-step-by-step).

### How it works, step by step

From the [Megatron Core MoE report](https://arxiv.org/html/2603.07685v1):

1. **Route.** On each GPU, the router picks the top $k$ experts for each of its tokens.
2. **Dispatch.** An [all-to-all](collective-communication.md) exchange sends each token to the GPUs hosting its chosen experts.
3. **Compute.** Each GPU runs its local experts on the tokens it received.
4. **Combine.** A second all-to-all returns the results to the GPUs the tokens came from.

![Diagram: three GPUs, each starting with three tokens and holding two experts. In the first all-to-all exchange, tokens cross to the GPUs whose experts they need. The experts process them, and a second all-to-all exchange brings every token back to the GPU it started on.](../../visuals/diagrams/hardware-engineering/04-training-systems/expert-exchange.svg)

Diagram: one mixture-of-experts layer on three GPUs, with $k = 1$ expert per token. A token's colour shows the GPU it belongs to, and a solid square has been through its expert. Follow token 3 through the two exchanges (yellow). Six of the nine tokens have to cross to another GPU, twice. The routing is made up, and evener than a real router's. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

Attention layers are unaffected and keep using the other forms of parallelism.

### What it costs

- **Volume.** Each GPU sends roughly $T \cdot k \cdot h \cdot (EP-1)/EP$ per exchange, for $T$ local tokens and hidden size $h$. Dispatch and combine double it, and it happens in every MoE layer.
- **Time.** The report says all-to-all can take 20–60% of training time before optimisation: about 20% when it stays within one server's fast links, and 40–60% when it crosses servers. After optimisation it can fall below 5%.
- **Imbalance.** If the router favours some experts, their GPUs become the bottleneck while others idle.

[DeepSeek-V3](https://arxiv.org/pdf/2412.19437) shows the engineering involved. It used 64-way expert parallelism across 8 servers, limited each token to experts on at most 4 servers, and scheduled work so that communication overlaps with computation.

## Combining them

The methods multiply. Narayanan et al. write the total as $p \cdot t \cdot d = n$ GPUs, for pipeline, tensor and data parallel sizes. The [Megatron Core guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html) adds context parallelism (CP), which splits long sequences across GPUs, and expert parallelism to the product.

Reported configurations:

| Model | Configuration | GPUs | Reported efficiency |
|---|---|---|---|
| 8.3 billion parameters ([Megatron-LM](https://arxiv.org/pdf/1909.08053)) | 8-way tensor, 64-way data | 512 | 76% scaling efficiency |
| 1 trillion parameters ([Narayanan et al.](https://arxiv.org/pdf/2104.04473)) | Pipeline, tensor and data combined | 3,072 | 52% of theoretical peak |
| Llama 3 405B ([Meta](https://arxiv.org/pdf/2407.21783)) | TP 8, CP 1, PP 16, DP 128 | 16,384 | 41% utilisation |
| DeepSeek-V3 ([DeepSeek-AI](https://arxiv.org/pdf/2412.19437)) | PP 16, EP 64, stage 1 ZeRO for DP | 2,048 | Not stated here |

The ordering follows the network. Llama 3 lists its dimensions as tensor, context, pipeline, data, from innermost to outermost:

- **Innermost, on the fastest links**: tensor parallelism, whose communication is frequent and blocking.
- **Outermost, on the slowest links**: data parallelism, whose communication can be overlapped with compute.

Llama 3's TP of 8 matches the 8 GPUs in each of its servers, as the Narayanan rule suggests.

![Diagram: Llama 3 405B's 16,384 GPUs drawn as a solid block, 128 copies of the model wide, 16 pipeline stages tall and 8 tensor slices deep. One row of 8 is enlarged to show the eight GPUs of a single server, all joined by fast links.](../../visuals/diagrams/hardware-engineering/04-training-systems/gpu-grid.svg)

Diagram: Llama 3 405B's configuration as a block, with one small square per GPU, to scale. A step along each edge changes one role: which copy of the model, which stage, or which slice of the matrices. The tensor direction talks most, so each row of 8 (yellow) stays inside one server. That makes 2,048 servers (my arithmetic). Context parallelism is left out, because its size here is 1. Source: [tensor_pipeline_and_expert_parallelism_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/tensor_pipeline_and_expert_parallelism_diagrams.py).

## Trade-offs

| Method | What is cut | Communication | Main weakness |
|---|---|---|---|
| Data (and FSDP) | The batch | Gradients or weights, can overlap with compute | Each GPU still computes whole layers |
| Tensor | Each weight matrix | Activations, twice per layer each way, blocking | Needs very fast links; limited to about 8–16 ways |
| Pipeline | The stack of layers | One activation tensor between neighbours | Bubbles; needs many micro-batches |
| Expert | The set of experts | Tokens, all-to-all, twice per MoE layer | Uneven load; heavy if it crosses servers |
| Context | The sequence | Attention must reach across chunks | Only worthwhile for long sequences |

## Common confusions

- **"Tensor parallelism and FSDP both shard the weights, so they are the same."** FSDP shards storage and reassembles full weights before computing. Tensor parallelism never reassembles them: each GPU computes with its slice only.
- **"Pipeline parallelism makes one sequence go faster."** A micro-batch still passes through every stage in turn. The gain is throughput from keeping all stages busy.
- **"Micro-batches change the training result."** Gradients are accumulated over all micro-batches and applied once, so the update matches the full batch.
- **"More tensor parallelism is always better if there are spare GPUs."** Its communication is on the critical path and grows with the data, so beyond one server it usually slows training.
- **"Expert parallelism is a kind of data parallelism."** Tokens physically move to wherever their expert lives, which is why it needs all-to-all and not all-reduce.

## Related concepts

- [Data parallelism and FSDP](data-parallelism-and-fsdp.md): the outer layer of every configuration above.
- [Collective communication](collective-communication.md): all-reduce and all-to-all in detail.
- [Training memory accounting](training-memory-accounting.md): the budget each split is trying to meet.
- [Activation checkpointing and gradient accumulation](activation-checkpointing-and-gradient-accumulation.md): micro-batches and recomputation.
- [Feed-forward and activations](../../theory/02-architecture/feed-forward-and-activations.md) and [Self-attention](../../theory/02-architecture/self-attention.md): the blocks being cut.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): fast links within a server, slower links between servers.
- [Interconnects](../01-compute-fundamentals/interconnects.md) and [Cluster networking](../06-hardware-landscape/cluster-networking.md): NVLink, InfiniBand and the scale-up and scale-out tiers.
- [Multi-GPU inference](../05-serving-systems/multi-gpu-inference.md): the same splits used for serving.

## Sources

- Shoeybi et al. (2019), [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/pdf/1909.08053)
- Narayanan et al. (2021), [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/pdf/2104.04473)
- Huang et al. (2018), [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/pdf/1811.06965)
- Korthikanti et al. (2022), [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/pdf/2205.05198)
- NVIDIA, [Megatron Core: Parallelism Strategies Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
- NVIDIA (2026), [Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/html/2603.07685v1)
- Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783)
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437)
- [How to Parallelize a Transformer for Training, How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/)
