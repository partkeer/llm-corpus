# Distillation and synthetic data

## In one sentence

Distillation trains a small "student" model to imitate a large "teacher" model, and synthetic data is training text written by a model rather than by people; both use one model's outputs to teach another.

## Why it matters

- Large models are expensive to run. A distilled model can keep most of the quality at a fraction of the cost.
- Human-written training data is slow and costly to produce. Model-written data is cheap and can be made to order.
- Several well-known small models, such as DistilBERT, phi-1 and the distilled DeepSeek-R1 models, were built this way.
- There is a known hazard: models trained repeatedly on model output degrade.

## Part 1: Distillation

### The core insight

A trained model's output is richer than a label.

A label says: "this is a cat". A model's output says: "97.6% cat, 1.8% dog, 0.7% fox, almost certainly not a car". The small probabilities on the wrong answers carry information about which things resemble each other.

[Hinton et al. (2015)](https://arxiv.org/pdf/1503.02531) gave the classic example: an image of a BMW is far more likely to be mistaken for a garbage truck than for a carrot. That pattern of near-misses is knowledge the teacher learned, and the student can learn it directly instead of having to rediscover it.

For language models the same applies at every position: the teacher's full probability distribution over the next token says far more than the single token that actually followed.

### Temperature: making the hints visible

A confident teacher puts nearly all its probability on one answer, and the useful small values are almost invisible. Dividing the scores (logits) by a **temperature** $T$ before softmax spreads the probability out:

$$q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

```python
import numpy as np

def softmax(z, T=1.0):
    e = np.exp(z / T - (z / T).max()); return e / e.sum()

teacher_logits = np.array([9.0, 5.0, 4.0, -2.0])     # classes: cat, dog, fox, car
print(softmax(teacher_logits, T=1).round(3))         # [0.976 0.018 0.007 0.   ]
print(softmax(teacher_logits, T=4).round(3))         # [0.582 0.214 0.167 0.037]
```

Reading it:

- At $T = 1$, "cat" takes 97.6% and the rest are close to zero.
- At $T = 4$, the ranking is unchanged but the structure shows: dog and fox are plausible alternatives, car is not.

This is the same temperature used in [sampling](../04-generation/decoding-and-sampling.md), applied for a different purpose. That note has an animation of a distribution sharpening and flattening as the temperature changes, under [Temperature](../04-generation/decoding-and-sampling.md#temperature).

### The training recipe

From [Hinton et al. (2015)](https://arxiv.org/pdf/1503.02531):

1. Run the teacher on the training inputs with a raised temperature. Its outputs are the **soft targets**.
2. Train the student, at the same temperature, to match those soft targets.
3. If true labels exist, add a second loss term on those, at temperature 1.
4. Combine the two as a weighted average, multiplying the soft-target term by $T^2$ to keep the two in balance.
5. After training, use the student at temperature 1.

![Diagram: an input goes to a frozen teacher and to a student. The student gives two outputs. The one at T = 4 is compared with the teacher's output at T = 4, and that loss is multiplied by T squared. The one at T = 1 is compared with the true label. The two losses meet in a weighted average](../../visuals/diagrams/theory/03-training/teacher-and-student.svg)

Diagram: the student has two targets (yellow). The teacher's softened answer says that dog and fox are near misses; the true label says only "cat". The teacher's bars are the note's example at T = 4, and all bars share one scale. The student's scores are made up, to show it part of the way through training. Only the student's weights are updated. Source: [distillation_and_synthetic_data_diagrams.py](../../visuals/src/theory/03-training/distillation_and_synthetic_data_diagrams.py).

Evidence from Hinton et al.:

- On handwritten digits, a small network made 146 errors when trained normally and 74 when distilled from a larger network that made 67.
- In a speech task with only 3% of the training data, soft targets gave 57.0% accuracy against 44.5% for hard labels. Soft targets carry much more information per example.

### DistilBERT: a worked case

[Sanh et al. (2019)](https://arxiv.org/pdf/1910.01108) distilled BERT into a model with half the layers.

| | BERT-base | DistilBERT |
|---|---|---|
| Parameters | 110 million | 66 million |
| Language-understanding score retained | 100% | 97% |
| Inference speed | Baseline | 60% faster |

Two details beyond matching outputs:

- The student was **initialised from the teacher**, by taking every other layer.
- The loss had three parts: match the teacher's output distribution, do the original training task, and align the direction of the student's internal vectors with the teacher's.

### Three levels of imitation

| What the student matches | Needs from the teacher | Typical use |
|---|---|---|
| Internal activations | Full access to the model's internals | DistilBERT's third loss term |
| Output probabilities (soft targets) | The full distribution at each step | Classic distillation |
| Generated text only | Just the outputs | Distilling from a model behind an API |

The third is the weakest signal but the most common for LLMs, since it needs nothing but the teacher's text. It is ordinary fine-tuning on teacher-written data, which is where distillation and synthetic data meet.

[DeepSeek-R1](https://arxiv.org/pdf/2501.12948) is an example: about 800,000 samples generated with the large model were used to fine-tune six smaller open models, from 1.5 to 70 billion parameters, which then outperformed their original instruction-tuned versions.

## Part 2: Synthetic data

Synthetic data is any training text produced by a model. Three uses stand out.

### 1. Instructions and answers

[Self-Instruct (Wang et al., 2022)](https://arxiv.org/pdf/2212.10560) grew a dataset from almost nothing:

1. Start with 175 hand-written tasks.
2. Ask a model to write new instructions in the same spirit.
3. Ask it to write inputs and outputs for each.
4. Filter: discard any new instruction too similar to an existing one, and other low-quality items.
5. Add the survivors to the pool and repeat.

Result: over 52,000 instructions. Only 54% of sampled examples were fully correct, yet fine-tuning on them improved the model substantially.

### 2. Controlled, simple text

[TinyStories (Eldan and Li, 2023)](https://arxiv.org/pdf/2305.07759) used large models to write short stories with the vocabulary of a three- to four-year-old.

- To force variety, each story had to include three randomly chosen words (a noun, a verb, an adjective) and random features such as dialogue or a plot twist.
- Models with fewer than 10 million parameters, trained on these stories, produced fluent and consistent multi-paragraph stories.

The lesson: how much model is needed depends on how complex the data is. Simplify the data and very small models become capable within that narrow world.

### 3. "Textbook-quality" data

[phi-1 (Gunasekar et al., 2023)](https://arxiv.org/pdf/2306.11644) applied the idea to code.

| Ingredient | Size |
|---|---|
| Filtered real code | About 6 billion tokens |
| Model-written Python textbooks | Under 1 billion tokens |
| Model-written exercises with solutions | About 180 million tokens |

A 1.3-billion-parameter model trained on under 7 billion tokens reached 50.6% on the HumanEval coding benchmark. The authors' argument: clear, self-contained, instructive data can stand in for a great deal of scale.

### What makes synthetic data work

| Practice | Why | Seen in |
|---|---|---|
| Inject randomness into the prompt | Models asked the same thing repeatedly produce near-identical text | TinyStories' random words |
| Filter for similarity | Keeps the dataset from collapsing onto a few patterns | Self-Instruct's similarity threshold |
| Filter for correctness | Generated answers are often wrong | DeepSeek-R1's rejection sampling |
| Mix with real data | Preserves coverage of rare cases | Model collapse results, below |

## The hazard: model collapse

What happens when models are trained on the output of models, generation after generation?

[Shumailov et al. (2023)](https://arxiv.org/pdf/2305.17493) call the result **model collapse**: a degenerative process in which generated data pollutes the training set of the next generation, which then misperceives reality.

**Why it happens.** Rare events are under-sampled.

1. A model generates a finite sample from its learned distribution.
2. An event with a very small probability is likely to be absent from that sample entirely.
3. The next model, trained on the sample, has never seen it. For that model the event no longer exists.
4. Repeat. Each generation loses a little more of the tails.

**The stages:**

- **Early collapse:** the model loses the rare cases (the tails of the distribution).
- **Late collapse:** the distribution narrows to something with little variety that bears little resemblance to the original.

**The mitigation.** In their language-model experiment, keeping 10% of the original human-written data in each generation's training set led to only minor degradation. Their conclusion is that access to real, human-produced data remains essential.

![Diagram: two rows of bar charts of the shares of 40 kinds of text, from common to rare, at the start and after 5, 20 and 50 generations. Trained on model output only, 5, then 15, then 21 kinds are missing, nearly all of them rare, and a few kinds have grown large. With 10% original data only 3, 1 and 2 kinds are missing and the shape stays close to the original](../../visuals/diagrams/theory/03-training/model-collapse.svg)

Diagram: each bar is one kind of text, and a yellow mark under the axis is a kind that is missing. In the top row a missing kind can never return. In the lower row the original data bring it back. The dashed line is the original shape. The numbers come from one run of a small simulation in the source file, with 1,000 texts per generation, and not from the paper. Source: [distillation_and_synthetic_data_diagrams.py](../../visuals/src/theory/03-training/distillation_and_synthetic_data_diagrams.py).

## Trade-offs

| | Benefit | Cost or risk |
|---|---|---|
| Distillation | Smaller, faster model with most of the quality | The student learns the teacher's mistakes along with its knowledge |
| Text-only distillation | Needs only the teacher's outputs | Weaker signal than full probabilities |
| Synthetic data | Cheap, scalable, targeted at exactly what is wanted | Errors, narrow style, reduced variety |
| Recursive synthetic training | No new human data needed | Model collapse |

## Common confusions

- **Distillation is not compression of the weights.** The student is a separate, smaller network trained from scratch or from a partial copy. Shrinking the numbers inside an existing model is [quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md).
- **The student does not need the teacher's architecture.** It only needs to produce outputs of the same kind.
- **"Distilled" is used loosely.** It can mean matching probabilities, or merely fine-tuning on another model's text.
- **Synthetic data is not automatically worse than real data.** For narrow, well-specified skills it can be better. The risk lies in using it without real data, repeatedly.
- **Model collapse is about recursion.** One round of well-filtered synthetic data mixed with real data is standard practice.

## Related concepts

- [Decoding and sampling](../04-generation/decoding-and-sampling.md)
- [Instruction tuning and chat templates](instruction-tuning-and-chat-templates.md)
- [Reinforcement learning for reasoning](reinforcement-learning-for-reasoning.md)
- [The pretraining data pipeline](pretraining-data-pipeline.md)
- [Scaling laws](scaling-laws.md)
- [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md)
- [Watermarking and provenance](../08-safety/watermarking-and-provenance.md): watermarks that survive into a model trained on another model's output
- [On-device inference](../../hardware-engineering/05-serving-systems/on-device-inference.md): small models built to run locally.

## Sources

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/pdf/1503.02531) (Hinton et al., 2015)
- [DistilBERT, a distilled version of BERT](https://arxiv.org/pdf/1910.01108) (Sanh et al., 2019)
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/pdf/2212.10560) (Wang et al., 2022)
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/pdf/2305.07759) (Eldan and Li, 2023)
- [Textbooks Are All You Need (phi-1)](https://arxiv.org/pdf/2306.11644) (Gunasekar et al., 2023)
- [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/pdf/2305.17493) (Shumailov et al., 2023)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/pdf/2501.12948) (DeepSeek-AI, 2025)
