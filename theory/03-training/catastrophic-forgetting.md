# Catastrophic forgetting and continual learning

## In one sentence

When a neural network is trained on something new, it tends to overwrite what it knew before, because the same weights hold both; continual learning is the set of techniques for adding knowledge without that loss.

## Why it matters

- Every fine-tune risks damaging general abilities the base model had.
- A model cannot simply be "topped up" with this year's news by training on it alone.
- It explains several habits covered elsewhere: small learning rates in fine-tuning, mixing old data with new, and the appeal of [LoRA](fine-tuning-and-peft.md).

## What it is

[Kirkpatrick et al. (2017)](https://arxiv.org/pdf/1612.00796) describe the mechanism: when a network is trained on tasks one after another, weights that mattered for the earlier task are changed to serve the later one, and the earlier ability is lost abruptly.

Three features set it apart from human forgetting:

- **It is fast.** A short burst of new training can undo a great deal.
- **It is not gradual decay.** Nothing fades with time. Weights are actively overwritten.
- **It is silent.** The loss on the new task looks healthy throughout. The damage only shows if you test the old abilities.

## Why it happens

1. Knowledge in a network is not stored in separate places. Each weight contributes to many abilities.
2. Training on task B follows the gradient of task B's loss only.
3. Nothing in that gradient says "this weight was important for task A".
4. So the weights move wherever suits B, including directions that harm A.

### A minimal demonstration

```python
import numpy as np

rng = np.random.default_rng(0)
d = 20                                                   # 20 weights: plenty of room for both tasks
XA, yA = rng.normal(size=(5, d)), rng.normal(size=5)     # task A: 5 examples
XB, yB = rng.normal(size=(5, d)), rng.normal(size=5)     # task B: 5 different examples

def train(w, X, y, steps=2000, lr=0.01):
    for _ in range(steps):
        w = w - lr * 2 * X.T @ (X @ w - y) / len(y)      # plain gradient descent on squared error
    return w

def loss(w, X, y): return ((X @ w - y) ** 2).mean()

w_a = train(np.zeros(d), XA, yA)                         # 1. learn task A
w_seq = train(w_a, XB, yB)                               # 2. then train on task B alone
w_mix = train(w_a, np.vstack([XA, XB]), np.concatenate([yA, yB]))   # 2'. or on B mixed with A (replay)

print("after A          A loss %.3f" % loss(w_a, XA, yA))
print("then B only      A loss %.3f   B loss %.3f" % (loss(w_seq, XA, yA), loss(w_seq, XB, yB)))
print("then B + replay  A loss %.3f   B loss %.3f" % (loss(w_mix, XA, yA), loss(w_mix, XB, yB)))
```

Output:

```
after A          A loss 0.000
then B only      A loss 0.214   B loss 0.000
then B + replay  A loss 0.000   B loss 0.000
```

Walking through it:

1. **The model** is 20 weights. Each task is 5 examples. There is ample room to fit both tasks perfectly.
2. **After training on A,** the loss on A is zero.
3. **After then training on B alone,** B is perfect but A's loss has risen from 0 to 0.214. Task A was damaged even though a solution fitting both existed.
4. **Training on B mixed with A's examples** finds that joint solution. Both losses are zero.

The point of the example: forgetting is not caused by lack of capacity. It is caused by the training signal containing no information about the old task.

![Animation: loss curves for two tasks: task A is learnt, training on B alone lifts A's loss to 0.214, and training on B mixed with A leaves both at zero](../../visuals/gifs/theory/03-training/forgetting-and-replay.gif)

Animation: the demonstration above as loss curves, recorded at every step of the same code. Task A is learnt first. Training on B alone then drives B's loss to zero while A's rises to 0.214. The second phase is rewound and run again with A's examples mixed in, and both losses end at zero. Only the first 500 of each phase's 2,000 steps are drawn, on a stretched time axis, because everything happens in the first 50 or so. B's loss during the first phase is left out. Source: [catastrophic_forgetting.py](../../visuals/src/theory/03-training/catastrophic_forgetting.py).

## Where it shows up with LLMs

The [survey by Shi et al. (2024)](https://arxiv.org/pdf/2404.16789) separates two directions:

| Direction | What changes | Example | What is forgotten |
|---|---|---|---|
| Vertical | General to specific | Pretraining → domain training → task fine-tuning | General knowledge |
| Horizontal | Over time or across domains | Updating a model with new data each year | Earlier tasks or periods |

Concrete cases:

- **Fine-tuning on a narrow domain.** For illustration: a model tuned heavily on legal text may get worse at code.
- **A series of fine-tunes.** Each new task can erode the ones before it, as measured below.
- **Continued pretraining** on new data without the old.

### Measurements

[Luo et al. (2023)](https://arxiv.org/pdf/2308.08747) fine-tuned models on a sequence of instruction tasks and tracked general abilities.

- Forgetting appeared in every model tested, across domain knowledge, reasoning and reading comprehension.
- Within one model family, larger models forgot **more**: 9.5% of domain-knowledge performance was lost at 1.1 billion parameters, rising to 18.4% at 7.1 billion.
- A model that had already been through general instruction tuning forgot less in later fine-tuning than its raw base version.
- Mixing general instruction data into the new training reduced the damage. One model's score on a general-knowledge test fell from 34.7% to 26.8% without mixing, and to 30% with it.

## How to reduce it

The [survey](https://arxiv.org/pdf/2404.16789) groups methods into families. The three most used:

![Diagram: four copies of one map of weight space, with an oval of weights that suit the old task, an oval that suits the new task, and a small overlap that suits both. From the same start in the old oval, plain fine-tuning ends in the new oval outside the overlap. Replay and EWC end inside the overlap, EWC held back by a spring. Freeze and add stays at the start and points to new weights off the map](../../visuals/diagrams/theory/03-training/weight-space-paths.svg)

Diagram: the aim is the small region that suits both tasks (yellow). Plain fine-tuning takes the steepest way to the new task and misses it. Replay and elastic weight consolidation (EWC) bend the path towards it. Freezing keeps the old weights where they are and learns in added ones. The map is made up: it has two weights where a real model has billions. The paths are gradient descent on it. Source: [catastrophic_forgetting_diagrams.py](../../visuals/src/theory/03-training/catastrophic_forgetting_diagrams.py).

### 1. Replay (rehearsal)

Keep some old data and mix it into the new training.

- This is the fix shown in the code above.
- It is the simplest and most reliable method.
- The catch: you need access to the old data, or something like it.

### 2. Regularisation

Add a penalty for moving weights away from their old values.

The best-known version is **elastic weight consolidation (EWC)** from [Kirkpatrick et al. (2017)](https://arxiv.org/pdf/1612.00796):

$$L(\theta) = L_B(\theta) + \sum_i \frac{\lambda}{2} F_i \,(\theta_i - \theta^*_{A,i})^2$$

| Term | Meaning |
|---|---|
| $L_B$ | The loss on the new task |
| $\theta^*_{A,i}$ | Weight $i$'s value after learning the old task |
| $F_i$ | How important weight $i$ was to the old task (its Fisher information) |
| $\lambda$ | How much the old task matters relative to the new one |

In words: each weight is attached to its old value by a spring. Important weights get stiff springs; unimportant ones are free to move.

In the paper's tests, a plain penalty with equal stiffness for every weight protected the old task but prevented the new one being learned. Weighting by importance allowed both.

### 3. Architecture: freeze and add

Leave the old weights untouched and put new learning into new parameters.

This is what [LoRA and adapters](fine-tuning-and-peft.md) do. The base model is frozen, so its knowledge cannot be overwritten directly.

[Biderman et al. (2024)](https://arxiv.org/pdf/2405.09673) tested this claim. Their finding gives the paper its title: LoRA learns less and forgets less.

- After continued pretraining on code, the full fine-tune scored 0.545 on a set of general benchmarks, against 0.617 for LoRA.
- The amount of forgetting was controlled by rank: a lower rank forgets less and learns less.
- LoRA does still forget. In the paper's mathematics experiments, high-rank LoRA forgot nearly as much as full fine-tuning.

### Simple measures

| Measure | Why it helps |
|---|---|
| Lower learning rate | Smaller moves away from the old solution |
| Fewer training steps | Less time to drift |
| Check old abilities during training | Makes the silent damage visible |

## Trade-offs: the stability–plasticity balance

A model that changes easily (plastic) learns new things well and forgets readily. A model that resists change (stable) keeps what it knows and learns poorly. Every method picks a point between the two.

| Method | Protects old knowledge | Learns the new task | Needs |
|---|---|---|---|
| Plain fine-tuning | Poorly | Best | Nothing extra |
| Replay | Well | Well | Old data |
| EWC-style penalty | Moderately | Moderately | Importance estimates for each weight |
| LoRA at low rank | Well | Limited | Nothing extra |
| LoRA at high rank | Less well | Close to full fine-tuning on some tasks | More memory |

## Why not retrain from scratch?

Retraining on old and new data together avoids forgetting entirely. It is also the most expensive option by far, which is why models are released with a fixed knowledge cut-off and updated rarely. Retrieval (looking information up at inference time) is the usual way to supply recent facts without retraining.

## Common confusions

- **Forgetting is not the model running out of room.** The demonstration above shows it happening with capacity to spare.
- **It is not the same as overfitting.** Overfitting is doing badly on unseen examples of the same task. Forgetting is doing badly on a previous task.
- **It is not [model collapse](distillation-and-synthetic-data.md).** Collapse comes from training on model-generated data across generations. Forgetting comes from training on a new distribution.
- **Freezing the base model does not fully prevent it.** The frozen weights are intact, but the adapter changes the combined model's outputs on old tasks as well as new ones.
- **Forgetting is not always unwanted.** Deliberately removing knowledge is a research area of its own, called machine unlearning.

## Related concepts

- [Fine-tuning and PEFT](fine-tuning-and-peft.md)
- [Instruction tuning and chat templates](instruction-tuning-and-chat-templates.md)
- [Optimisers and schedules](optimisers-and-schedules.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [Backpropagation through a transformer](backpropagation.md)
- [Memorisation and privacy](../08-safety/memorisation-and-privacy.md): machine unlearning, where forgetting is the goal and proves hard to do cleanly

## Sources

- [Overcoming catastrophic forgetting in neural networks (EWC)](https://arxiv.org/pdf/1612.00796) (Kirkpatrick et al., 2017)
- [An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning](https://arxiv.org/pdf/2308.08747) (Luo et al., 2023)
- [Continual Learning of Large Language Models: A Comprehensive Survey](https://arxiv.org/pdf/2404.16789) (Shi et al., 2024)
- [LoRA Learns Less and Forgets Less](https://arxiv.org/pdf/2405.09673) (Biderman et al., 2024)
