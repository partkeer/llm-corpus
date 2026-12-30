# Training memory accounting

## In one sentence

Training memory accounting is the habit of adding up, before you run anything, every large thing a training step must hold in GPU memory: the weights, their gradients, the optimiser's running statistics, and the activations saved for the backward pass.

## Why it matters

- A model that fits comfortably for inference can be many times too large to train on the same GPU.
- Each of the four items responds to a different fix. You cannot choose the right fix without knowing which item is the problem.
- Every other note in this folder (mixed precision, checkpointing, sharding) is a way of shrinking one line of this budget.

## The problem it solves

The file size of a model tells you only the size of its weights.

[The ZeRO paper](https://arxiv.org/pdf/1910.02054) gives a sharp example. A 1.5-billion-parameter GPT-2 has 3 GB of 16-bit weights, yet needs at least 24 GB just for what the paper calls its model states, before a single activation is stored.

So the question is: where do the other 21 GB come from?

## Two buckets

ZeRO splits training memory into two groups. This split is the most useful mental model.

| Bucket | Contents | Grows with |
|---|---|---|
| Model states | Parameters, gradients, optimiser states | Number of parameters |
| Residual states | Activations, temporary buffers, fragmentation | Batch size, sequence length, depth |

The first bucket is fixed once you pick a model and an optimiser. The second depends on how much data you push through per step.

## Bucket 1: model states, step by step

Write $\Psi$ for the number of parameters. Take the standard set-up: [mixed precision](mixed-precision-training.md) with the Adam optimiser.

1. **Working weights.** A 16-bit copy used for the forward and backward pass: 2 bytes each, so $2\Psi$ bytes.
2. **Gradients.** One number per weight, also 16-bit: $2\Psi$ bytes.
3. **Master weights.** A 32-bit copy that the optimiser actually updates, because small updates would be lost in 16 bits: $4\Psi$ bytes.
4. **Adam's first moment** (momentum, a running average of gradients): 32-bit, $4\Psi$ bytes.
5. **Adam's second moment** (variance, a running average of squared gradients): 32-bit, $4\Psi$ bytes.

Total: $2\Psi + 2\Psi + 12\Psi = 16\Psi$ bytes. This is ZeRO's count, and it is why 1.5 billion parameters become 24 GB.

Items 4 and 5 exist because of how Adam works; see [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md).

### Why different sources quote different numbers

You will see 10, 16 and 18 bytes per parameter in the literature. They are all correct for the set-up each one assumes.

| Source | Weights | Gradients | Optimiser | Total per parameter |
|---|---|---|---|---|
| [ZeRO](https://arxiv.org/pdf/1910.02054) | 2 (fp16) + 4 (fp32 master) | 2 (fp16) | 8 | 16 bytes |
| [Hugging Face guide](https://huggingface.co/docs/transformers/model_memory_anatomy) | 2 (fp16) + 4 (fp32 main copy) | 4 (fp32) | 8 | 18 bytes |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/) | 2 (bf16) | not counted | 8 | 10 bytes |
| [FP8-LM](https://arxiv.org/pdf/2310.18313) | 2 (16-bit master copy) | 1 (8-bit) | 1 + 2 | 6 bytes |

![Diagram: One row of bars for each of the four sources, with one column for each kind of copy. ZeRO and the Hugging Face guide count every copy, but gradients are 2 bytes in one and 4 in the other. How to Scale Your Model leaves out the master copy and the gradients. FP8-LM leaves out the weights in use, and its other bars are shorter](../../visuals/diagrams/hardware-engineering/04-training-systems/bytes-per-parameter.svg)

Diagram: the table as bars, with one column for each kind of copy. The gradients (yellow) alone explain the step from 16 to 18 bytes. A dashed box is a copy that the source leaves out, drawn at the largest size in its column. FP8-LM's 2 bytes are its master copy, so the 8-bit weights in use are the part it does not count. Source: [training_memory_accounting_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/training_memory_accounting_diagrams.py).

Things to notice:

- The optimiser's 8 bytes appear in the first three rows. For Adam it is the largest single item.
- The scaling book's figure is a lower bound. It gives 130 GB for LLaMA-2 13B, which already exceeds the 96 GB of memory on the accelerator it considers.
- The FP8-LM row shows where the field is heading: shrink every copy, including the optimiser's. Its 6 bytes are the paper's count for its 8-bit optimiser, which it compares with a 16-byte baseline.

## Bucket 2: activations

To compute gradients, the backward pass needs the intermediate results of the forward pass. These are the activations. [Backpropagation](../../theory/03-training/backpropagation.md) explains why they must be kept.

[Korthikanti et al. (2022)](https://arxiv.org/pdf/2205.05198) count them for one transformer layer, assuming 16-bit storage:

$$\text{activation memory per layer} = 34\,sbh + 5\,as^2b \ \text{bytes}$$

Here $s$ is sequence length, $b$ is batch size, $h$ is hidden size and $a$ is the number of attention heads.

Read the formula in two parts:

- $34\,sbh$ grows in step with the number of tokens in the batch ($s \times b$).
- $5\,as^2b$ comes from the attention score matrices, which have one entry per pair of tokens. It grows with the square of the sequence length.

Neither part contains the parameter count directly. Activations depend on how much data you process at once, which is why they are the part you can negotiate.

The ZeRO paper's example shows the scale. For GPT-2 at sequence length 1,000 and batch size 32, activations need about 60 GB. Recomputing them instead of storing them cuts this to about 8 GB, for a stated 33% recomputation overhead.

## A worked estimate

The snippet below applies both formulas to an illustrative model. The model is made up for the exercise: 7 billion parameters, 32 layers, hidden size 4,096, 32 heads. The numbers are my arithmetic, not measurements.

```python
GB = 1e9

def model_state_gb(n_params, bytes_per_param):
    return n_params * bytes_per_param / GB

def activation_gb(layers, s, b, h, a, mode="full"):
    per_layer = {
        "full":      34 * s * b * h + 5 * a * s * s * b,   # store everything
        "selective": 34 * s * b * h,                       # recompute the attention-pattern parts
        "recompute": 2 * s * b * h,                        # store only each layer's input
    }[mode]
    return layers * per_layer / GB

n, layers, h, a = 7e9, 32, 4096, 32        # an illustrative 7-billion-parameter model
s, b = 2048, 8                             # 8 sequences of 2,048 tokens

print(f"weights only (16-bit):     {model_state_gb(n, 2):6.0f} GB")
print(f"model states (16 B/param): {model_state_gb(n, 16):6.0f} GB")
for mode in ("full", "selective", "recompute"):
    print(f"activations, {mode:9s}:    {activation_gb(layers, s, b, h, a, mode):6.1f} GB")
```

Output:

```
weights only (16-bit):         14 GB
model states (16 B/param):    112 GB
activations, full     :     244.8 GB
activations, selective:      73.0 GB
activations, recompute:       4.3 GB
```

Walking through it:

1. **`model_state_gb`** multiplies parameters by bytes per parameter. At 2 bytes this is the inference figure, 14 GB. At 16 bytes it is the training figure, 112 GB. That is eight times larger and already beyond a single 80 GB GPU.
2. **`activation_gb`, mode `full`** applies the formula above to all 32 layers. Storing everything for just 8 sequences costs 245 GB.
3. **Mode `selective`** drops the $5\,as^2b$ term. That term is 172 of the 245 GB, about 70%. This matches the 70% saving that Korthikanti et al. report for a GPT-3-sized model at 2.7% extra compute.
4. **Mode `recompute`** keeps only each layer's input, $2\,sbh$ bytes. Memory falls to 4.3 GB, but every layer's forward pass is run twice.

![Diagram: four bars on one scale. Inference needs 14 GB. Training needs 356.8 GB when every activation is kept, 185 GB when the attention scores are recomputed, and 116.3 GB when every layer is recomputed. A dashed line marks one 80 GB GPU, and all three training bars cross it](../../visuals/diagrams/hardware-engineering/04-training-systems/seven-billion-budget.svg)

Diagram: the same figures drawn to scale. The model states (weights, gradients and Adam's statistics) are more than one 80 GB GPU can hold, so saving on activations (yellow) is not enough on its own. The totals on the right are my sums. Source: [training_memory_accounting_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/training_memory_accounting_diagrams.py).

The lesson: on one GPU this model does not fit for training, for two separate reasons. The model states need sharding across devices. The activations need recomputation or a smaller batch.

One caution about the quadratic term. It assumes the attention matrices are actually stored. Kernels in the [FlashAttention](../02-inference-optimisation/flash-attention.md) family avoid writing them out, which removes most of that term without a separate recomputation step.

## The rest: buffers, fragmentation and the allocator

Three smaller effects decide whether a run that fits on paper also fits in practice.

**Temporary buffers.** Operations such as softmax and matrix multiplication create short-lived tensors. The [Hugging Face guide](https://huggingface.co/docs/transformers/model_memory_anatomy) notes that a single heavy operation can cause a brief spike that triggers an out-of-memory error. ZeRO gives a concrete case: gathering all gradients of a 1.5-billion-parameter model into one 32-bit buffer costs 6 GB.

**Fragmentation.** Memory can be free but split into pieces too small to use. ZeRO reports out-of-memory failures with more than 30% of memory still free.

**The caching allocator.** PyTorch does not hand memory back to the GPU driver when a tensor is deleted. It keeps the block for reuse. According to the [PyTorch CUDA notes](https://docs.pytorch.org/docs/stable/notes/cuda.html):

- `nvidia-smi` shows this cached memory as used, even when no tensor occupies it.
- `torch.cuda.memory_allocated()` reports memory held by tensors.
- `torch.cuda.memory_reserved()` reports everything the allocator is holding, cached blocks included.
- `torch.cuda.empty_cache()` releases unused cached blocks to other programs. It does not give PyTorch any more memory to work with.
- The `PYTORCH_ALLOC_CONF` setting tunes the allocator. `max_split_size_mb` is described as a last resort against fragmentation, and `expandable_segments` is an experimental option for workloads whose allocation sizes keep changing.

So to measure a run, use `max_memory_allocated()` for what the tensors needed and `max_memory_reserved()` for what the process actually took.

## Which lever moves which line

| Line of the budget | Lever | Cost | Note |
|---|---|---|---|
| Weights and gradients | Lower precision | Numerical care | [Mixed precision training](mixed-precision-training.md) |
| Optimiser states | Sharding across devices, or lower-precision moments | Communication | [Data parallelism and FSDP](data-parallelism-and-fsdp.md) |
| All model states | Splitting the model itself | Communication on the critical path | [Tensor, pipeline and expert parallelism](tensor-pipeline-and-expert-parallelism.md) |
| Activations | Recomputation | Extra forward compute | [Activation checkpointing and gradient accumulation](activation-checkpointing-and-gradient-accumulation.md) |
| Activations | Smaller micro-batches | More steps per update | Same note |
| Trainable parameters | Train a small add-on, not the whole model | Less capacity to change | [Fine-tuning and PEFT](../../theory/03-training/fine-tuning-and-peft.md) |

## Common confusions

- **"The model is 14 GB, so it trains on a 24 GB card."** The 14 GB is the weights alone. Training with Adam needs roughly eight times that for model states, plus activations.
- **"Halving the batch size halves memory."** It halves activations only. Model states do not change with batch size.
- **"`nvidia-smi` shows the GPU is full, so my tensors are using all of it."** Part of that figure is the allocator's cache. Check `memory_allocated()` against `memory_reserved()`.
- **"Out of memory means there was no memory left."** Fragmentation can cause the error with a large fraction still free.
- **"Gradients are small."** There is one gradient value per parameter, so gradients are as large as the weights they belong to.

## Related concepts

- [Backpropagation](../../theory/03-training/backpropagation.md): why activations must be stored.
- [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md): what Adam's two moments are.
- [Mixed precision training](mixed-precision-training.md): where the 16-bit and 32-bit copies come from.
- [Activation checkpointing and gradient accumulation](activation-checkpointing-and-gradient-accumulation.md): shrinking the activation line.
- [Data parallelism and FSDP](data-parallelism-and-fsdp.md): shrinking the model-state line by sharding.
- [GPU architecture and roofline](../01-compute-fundamentals/gpu-architecture-and-roofline.md): how much memory a GPU has in the first place.

## Sources

- Rajbhandari et al. (2019), [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/pdf/1910.02054)
- Korthikanti et al. (2022), [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/pdf/2205.05198)
- Hugging Face, [GPU memory usage](https://huggingface.co/docs/transformers/model_memory_anatomy)
- [How to Parallelize a Transformer for Training, How to Scale Your Model](https://jax-ml.github.io/scaling-book/training/)
- Peng et al. (2023), [FP8-LM: Training FP8 Large Language Models](https://arxiv.org/pdf/2310.18313)
- PyTorch documentation, [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
