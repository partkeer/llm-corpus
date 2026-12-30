# Fine-tuning and parameter-efficient methods (PEFT)

## In one sentence

Fine-tuning continues training a pretrained model on a smaller, more specific dataset; parameter-efficient methods do this while changing only a tiny fraction of the weights, with LoRA the most widely used.

## Why it matters

- Pretraining costs millions. Fine-tuning reuses that investment for a new task at a small fraction of the cost.
- Updating every weight of a large model needs enormous memory and produces a full-size copy of the model per task.
- Parameter-efficient methods make fine-tuning possible on a single GPU and reduce a task-specific model to a file of a few megabytes.

## Full fine-tuning

The original recipe, established by [BERT](https://arxiv.org/pdf/1810.04805):

1. Start from the pretrained weights.
2. Add any small task-specific output layer.
3. Train **all** weights on labelled task data, with a small learning rate and for a short time.

BERT's reported settings give a sense of scale: learning rates of $2 \times 10^{-5}$ to $5 \times 10^{-5}$, 2 to 4 passes over the data, and results reproducible in about an hour on one accelerator. Compare that with the weeks of pretraining.

### Why it stops scaling

| Problem | Detail |
|---|---|
| Memory | Training needs gradients and optimiser state for every weight, plus activations (see [Backpropagation](backpropagation.md)). [LoRA's authors](https://arxiv.org/pdf/2106.09685) quote 1.2 TB of GPU memory to fine-tune GPT-3 175B. |
| Storage | Each task produces a complete new copy of the model. For GPT-3 175B, that is 350 GB per task. |
| Forgetting | Changing all weights can damage general abilities (see [Catastrophic forgetting](catastrophic-forgetting.md)). |

## The parameter-efficient idea

Freeze the pretrained weights. Train only a small number of new ones.

Four main families, in order of appearance:

| Method | What is trained | Where it sits | Extra cost at inference | Source |
|---|---|---|---|---|
| Adapters | Small bottleneck layers | Inserted inside each block, after attention and after the feed-forward network | Yes: extra layers to run | [Houlsby et al. (2019)](https://arxiv.org/pdf/1902.00751) |
| Prefix tuning | Learned vectors acting as "virtual tokens" | Prepended at every layer | Uses up context positions | [Li and Liang (2021)](https://arxiv.org/pdf/2101.00190) |
| Prompt tuning | Learned vectors | Prepended at the input layer only | Uses up context positions | [Lester et al. (2021)](https://arxiv.org/pdf/2104.08691) |
| LoRA | Two small matrices per adapted weight matrix | Alongside existing weight matrices | None once merged | [Hu et al. (2021)](https://arxiv.org/pdf/2106.09685) |

![Diagram: four copies of the same two frozen layers, each with small trained parts added. Adapters sit after attention and after the feed-forward network. Prefix tuning adds vectors at the attention of every layer. Prompt tuning adds vectors to the input only. LoRA adds a side path of two thin matrices next to attention.](../../visuals/diagrams/theory/03-training/where-peft-attaches.svg)

Diagram: the same frozen layers four times, each with its own trained parts (yellow). The methods differ mainly in where those parts sit. LoRA is drawn beside the whole attention box, but each pair really sits beside one weight matrix inside it. Normalisation and skip connections are left out, and the sizes are not to scale. Source: [fine_tuning_and_peft_diagrams.py](../../visuals/src/theory/03-training/fine_tuning_and_peft_diagrams.py).

### Adapters

An adapter squeezes the hidden vector down to a small size $m$, applies a non-linearity, and expands it back, with a skip connection around the whole thing. Initialised near zero, it starts as a pass-through.

On the GLUE benchmark, adapters came within 0.4 points of full fine-tuning (80.0 against 80.4) while training only 3.6% as many parameters per task ([Houlsby et al. (2019)](https://arxiv.org/pdf/1902.00751)).

### Prefix and prompt tuning

Instead of changing the model, learn an input that steers it.

- An ordinary prompt is made of real tokens. A **soft prompt** is a set of vectors that need not correspond to any token; they are trained directly by gradient descent.
- **Prompt tuning** adds these only at the input. For T5-XXL, a 100-vector prompt is 409,600 trainable parameters against 11 billion frozen ones ([Lester et al. (2021)](https://arxiv.org/pdf/2104.08691)).
- **Prefix tuning** adds trainable vectors at every layer, which is more expressive. It reached results comparable to full fine-tuning on table-to-text generation with 0.1% of the parameters ([Li and Liang (2021)](https://arxiv.org/pdf/2101.00190)).

Prompt tuning's main finding was about scale: the gap to full fine-tuning closes as the model gets larger.

## LoRA, step by step

### The idea

A weight matrix $W_0$ has $d \times k$ numbers. Fine-tuning changes it to $W_0 + \Delta W$.

[Hu et al. (2021)](https://arxiv.org/pdf/2106.09685) hypothesised that the change $\Delta W$ has low "intrinsic rank": it can be described with far fewer numbers than a full matrix. So write it as a product of two thin matrices:

$$W = W_0 + \frac{\alpha}{r} B A$$

| Symbol | Shape | Role |
|---|---|---|
| $W_0$ | $d \times k$ | Pretrained weight, frozen |
| $A$ | $r \times k$ | Trainable; squeezes the input down to $r$ numbers |
| $B$ | $d \times r$ | Trainable; expands those $r$ numbers back out |
| $r$ | A small integer | The **rank**: how much room the update has |
| $\alpha$ | A constant | Scales the update |

### The details that make it work

1. **Initialisation.** $A$ starts random and $B$ starts at zero. So $BA = 0$ and the model begins exactly as the pretrained one.
2. **Only $A$ and $B$ receive gradients.** $W_0$ is frozen, so no gradients or optimiser state are kept for it.
3. **Which matrices.** The original paper adapts only the attention query and value projections. Later practice often adapts every linear layer.
4. **Merging.** After training, compute $W_0 + \frac{\alpha}{r}BA$ once and store it as an ordinary weight. The deployed model has the same shape and speed as the original.

![Animation: a frozen square weight with two thin matrices on a side path, later folded into it](../../visuals/gifs/theory/03-training/lora-low-rank-update.gif)

Animation: the layer from the code below. $W_0$ is 512 × 512 and frozen. $A$ (8 × 512) and $B$ (512 × 8) sit on a side path and together hold 8,192 numbers, 3.1% of the 262,144 in $W_0$. $B$ starts at zero, so at first the side path adds nothing and the output is unchanged. Training changes only $A$ and $B$. Afterwards $BA$ is a full-size square that is added into $W_0$, leaving one matrix of the original size. The drawing leaves out the constant $\alpha / r$, and the strips are drawn thicker than true scale. For many adapters kept separate and served on one base model, see the animation in [Multi-tenant serving](../../hardware-engineering/05-serving-systems/multi-tenant-serving.md#the-fix-keep-the-adapter-separate). Source: [fine_tuning_and_peft.py](../../visuals/src/theory/03-training/fine_tuning_and_peft.py).

### In code

```python
import numpy as np

rng = np.random.default_rng(0)
d, r, alpha = 512, 8, 16
W0 = rng.normal(size=(d, d)) / np.sqrt(d)       # frozen pretrained weight
A = rng.normal(size=(r, d)) * 0.01              # trainable, random start
B = np.zeros((d, r))                            # trainable, starts at zero -> no change at step 0

x = rng.normal(size=d)
print(np.allclose(W0 @ x + (alpha / r) * B @ (A @ x), W0 @ x))   # True: training starts from the original model

B = rng.normal(size=(d, r)) * 0.01              # pretend training has updated B
h_adapter = W0 @ x + (alpha / r) * B @ (A @ x)  # run with the adapter as a side path
W_merged = W0 + (alpha / r) * B @ A             # or fold the adapter into the weight
print(np.allclose(h_adapter, W_merged @ x))     # True: merged model gives the same output

print(d * d, 2 * d * r, f"{2 * d * r / (d * d):.1%}")            # 262144 8192 3.1%
```

Walking through it:

1. **Set-up.** A 512 × 512 frozen weight, and two thin matrices with rank 8.
2. **First check.** With $B = 0$, the adapter path adds nothing. The output equals the original model's.
3. **Second check.** Running the adapter as a side path gives the same answer as folding it into the weight. This is why merging is safe.
4. **Parameter count.** 8,192 trainable numbers against 262,144 in the full matrix: 3.1%.

The saving grows with matrix size. For a 4,096 × 4,096 matrix at rank 8, the adapter is 65,536 numbers against about 16.8 million: 0.4% (worked estimate).

### What it saves

All figures are for GPT-3 175B, from [Hu et al. (2021)](https://arxiv.org/pdf/2106.09685):

| | Full fine-tuning | LoRA |
|---|---|---|
| Trainable parameters | All | About 10,000 times fewer |
| GPU memory in training | 1.2 TB | 350 GB |
| Saved file per task | 350 GB | 35 MB (rank 4, query and value only) |
| Added inference latency | None | None once merged |

## QLoRA: LoRA on a compressed model

LoRA still needs the frozen base model in memory. [QLoRA (Dettmers et al., 2023)](https://arxiv.org/pdf/2305.14314) shrinks that too:

1. Store the frozen base weights in 4-bit form (see [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md)).
2. Convert them to 16-bit on the fly for each calculation.
3. Pass gradients through them to the LoRA matrices, which stay in normal precision.

The paper reports that fine-tuning a 65-billion-parameter model fell from more than 780 GB of GPU memory to under 48 GB, enough for one GPU.

## Variants of LoRA

| Variant | Change | Source |
|---|---|---|
| DoRA | Splits each weight into a size and a direction. LoRA updates the direction; a separate small vector learns the size. Improved on LoRA across the paper's benchmarks, for example 85.2 against 80.8 on a commonsense reasoning suite with Llama 3 8B. | [Liu et al. (2024)](https://arxiv.org/pdf/2402.09353) |
| rsLoRA | Scales by $\alpha/\sqrt{r}$ instead of $\alpha/r$ | [PEFT documentation](https://huggingface.co/docs/peft/conceptual_guides/adapter) |
| LoRA+ | Uses different learning rates for $A$ and $B$ | [PEFT documentation](https://huggingface.co/docs/peft/conceptual_guides/adapter) |
| PiSSA | Initialises $A$ and $B$ from the most important directions of $W_0$ rather than at random | [PEFT documentation](https://huggingface.co/docs/peft/conceptual_guides/adapter) |

## Does LoRA match full fine-tuning?

Not always. [Biderman et al. (2024)](https://arxiv.org/pdf/2405.09673) compared the two on code and mathematics with Llama-2-7B:

- **Instruction-style fine-tuning** (smaller datasets of prompt and answer pairs): high-rank LoRA came close. On code, rank 256 scored 0.498 against 0.497 for full fine-tuning.
- **Continued pretraining** (billions of tokens of raw domain text): LoRA fell clearly short. On code, 0.224 against 0.263.
- **Forgetting:** LoRA kept more of the base model's general abilities.
- **Rank:** the weight changes made by full fine-tuning had a rank 10 to 100 times higher than typical LoRA settings. The "low intrinsic rank" assumption does not always hold.

The title of that paper is a fair summary: LoRA learns less and forgets less.

## Choosing a method

| Situation | Reasonable choice |
|---|---|
| Plenty of compute, large domain shift, lots of data | Full fine-tuning |
| One GPU, instruction-style data | LoRA or QLoRA |
| Many tasks sharing one base model | LoRA: keep one base, swap small adapter files |
| Need to preserve general abilities | LoRA, at moderate rank |
| Extremely small per-task footprint, very large model | Prompt tuning |

Practical LoRA settings suggested by [Biderman et al. (2024)](https://arxiv.org/pdf/2405.09673): adapt all modules if memory allows, set $\alpha = 2r$, and choose the highest learning rate that trains stably.

## Common confusions

- **LoRA does not make the model smaller.** The merged model is the same size as the original. What shrinks is the number of trained weights and the per-task file.
- **LoRA is not faster at inference.** Merged, it is the same speed. Unmerged, it is slightly slower.
- **Rank is not quality.** Higher rank gives the update more room, at the cost of more parameters and more forgetting.
- **PEFT and quantisation are different things.** PEFT reduces what is trained. Quantisation reduces how many bits each weight uses. QLoRA combines them.
- **Soft prompts are not text.** They are vectors with no guaranteed readable meaning.

## Related concepts

- [Catastrophic forgetting](catastrophic-forgetting.md)
- [Instruction tuning and chat templates](instruction-tuning-and-chat-templates.md)
- [Backpropagation through a transformer](backpropagation.md)
- [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md)
- [Self-attention](../02-architecture/self-attention.md)
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md)
- [Multi-tenant serving](../../hardware-engineering/05-serving-systems/multi-tenant-serving.md): serving many adapters on one base model.

## Sources

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/pdf/1810.04805) (Devlin et al., 2018)
- [Parameter-Efficient Transfer Learning for NLP (adapters)](https://arxiv.org/pdf/1902.00751) (Houlsby et al., 2019)
- [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/pdf/2101.00190) (Li and Liang, 2021)
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/pdf/2104.08691) (Lester et al., 2021)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/pdf/2106.09685) (Hu et al., 2021)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/pdf/2305.14314) (Dettmers et al., 2023)
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/pdf/2402.09353) (Liu et al., 2024)
- [LoRA Learns Less and Forgets Less](https://arxiv.org/pdf/2405.09673) (Biderman et al., 2024)
- [LoRA conceptual guide, Hugging Face PEFT documentation](https://huggingface.co/docs/peft/conceptual_guides/adapter)
