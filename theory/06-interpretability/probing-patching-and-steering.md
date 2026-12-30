# Probing, patching and steering

## In one sentence

Probing asks whether a piece of information can be read out of a model's activations, patching asks whether the model actually uses it, and steering asks whether changing it changes what the model does.

## Why it matters

- These are the three everyday experimental tools of interpretability. Most claims of the form "the model represents X" or "component Y is responsible for Z" rest on one of them.
- They answer different questions, and the commonest mistake in the field is to use the answer to one as if it were the answer to another.
- They are cheap. All three work on a single labelled dataset and need no extra model to be trained, unlike [sparse autoencoders](superposition-and-sparse-autoencoders.md). On several head-to-head tests they also perform better.
- Probes and steering vectors are now used in practice, for monitoring and for adjusting model behaviour, so their failure modes matter outside research.

## Three questions

| Question | Tool | What you do | Kind of evidence |
|---|---|---|---|
| Is it represented? | Probing | Train a small classifier on activations to predict a property | Correlational |
| Is it used? | Patching | Swap activations between two runs and watch the output | Causal, for the inputs tested |
| Can we change it? | Steering | Add a direction to the activations during generation | Causal, and a means of control |

All three act on the [residual stream](residual-stream-and-circuits.md) or on the outputs of individual components. All three usually assume that concepts are **directions** in activation space (the linear representation hypothesis, discussed in the [previous note](superposition-and-sparse-autoencoders.md)).

## Probing

### The method

1. Choose a property with known labels. For example: is this statement true or false?
2. Run the model on labelled inputs and save the activations at one layer.
3. Train a small classifier, the **probe**, to predict the label from the activations. The model itself is frozen.
4. Test on held-out inputs. High accuracy is taken as evidence that the property is encoded at that layer.

[Alain and Bengio (2016)](https://arxiv.org/abs/1610.01644) introduced linear classifier probes for vision networks. They trained probes independently of the model, at every layer, and found that linear separability increased steadily with depth.

A **linear probe** is the usual choice: one weight vector and a bias. Its weight vector is a direction in activation space, so a successful linear probe also proposes where the property lives.

### Problem 1: the probe may be doing the work

A powerful enough classifier can learn almost any labelling from almost any input. High accuracy might reflect the probe, not the representation.

- [Hewitt and Liang (2019)](https://arxiv.org/abs/1909.03368) proposed **control tasks**: assign random labels to word types and train the same probe on those. Random labels can only be memorised by the probe itself. A trustworthy probe scores high on the real task and low on the control. They call the gap **selectivity**, and found that popular probes on ELMo representations were not selective.
- [Voita and Titov (2020)](https://arxiv.org/abs/2003.12298) observed that probe accuracy can be similar for real labels and random ones, and for trained and randomly initialised models. They proposed measuring **minimum description length** instead: how much effort it takes to reach a given accuracy, counting probe size and the amount of data needed.

This is the argument for keeping probes linear and always running a control.

### Problem 2: represented is not the same as used

A probe shows that information is **available** in the activations. It does not show that the model reads it.

- [Elazar et al. (2020)](https://arxiv.org/abs/2006.00995) tested this directly. They removed a property from the representation and measured the effect on the model's task (**amnesic probing**). Their finding: conventional probing performance "is not correlated to task importance".
- [Belinkov (2021)](https://arxiv.org/abs/2102.12452) reviews these and other shortcomings of the probing framework.

The code in this note shows a clean case: a property that a probe reads out at 96% accuracy and that the model does not use at all.

### What probes have found

**A board the model was never shown.** [Li et al. (2023)](https://arxiv.org/abs/2210.13382) trained a GPT variant to predict legal moves in the board game Othello, from move sequences alone. Probes recovered the state of the board from its activations, and intervening on that representation changed the moves it predicted. The representation looked non-linear. [Nanda et al. (2023)](https://arxiv.org/abs/2309.00941) then found a linear one, by probing for "my colour" against "opponent's colour" instead of black against white. The lesson is that whether a linear probe works depends on asking the question in the model's own terms.

**Space and time.** [Gurnee and Tegmark (2023)](https://arxiv.org/abs/2310.02207) found linear representations of geographic coordinates and dates in Llama-2 models, robust to prompt changes and shared across kinds of entity.

**Truth.** [Marks and Tegmark (2024)](https://arxiv.org/abs/2310.06824) studied simple true and false statements. Probes trained on one dataset transferred to others, and intervening along the direction made the model treat false statements as true and the reverse. They also found that the simplest probe, the **difference of means** between the two groups, generalised as well as fancier ones and was more causally implicated in the model's outputs.

**No labels at all.** [Burns et al. (2023)](https://arxiv.org/abs/2212.03827) proposed Contrast-Consistent Search (CCS). It finds a direction using only a logical constraint: a statement and its negation should get opposite truth values. It needs no labels and no model outputs.

### Probes as monitors

If a model's activations reveal things its text does not, a probe could act as an alarm.

[Goldowsky-Dill et al. (2025)](https://arxiv.org/abs/2502.03407) trained linear probes to detect deception and tested them on realistic scenarios, such as a model concealing insider trading.

- The probes separated honest from deceptive responses with AUROCs between 0.96 and 0.999.
- At a threshold giving 1% false positives on ordinary chat, they caught 95–99% of deceptive responses.
- The authors still conclude that current performance "is insufficient as a robust defence against deception".

Work in 2026 examined what such probes actually respond to:

- [Ni et al. (2026)](https://arxiv.org/abs/2612.36358) point out that the standard training data varies the **instruction** (be honest, be deceptive) while holding the answer fixed. On Qwen3-8B, changing only the instruction moved the probe score 13.7 times more than changing a true answer to a false one. They interpret the direction as mainly an instruction-induced persona, not deception itself.
- [Binkyte et al. (2026)](https://arxiv.org/abs/2612.09097) set up a task where "false" and "says yes" can be pulled apart. In three of four models, changing which answer was the true one reversed the probe's correlation almost perfectly. The probes had been tracking affirmation, not falsity.
- [Nordby et al. (2026)](https://arxiv.org/abs/2604.13386) found single-layer probes fragile, because the best layer varies by model and task and the direction rotates gradually across layers. Combining probes from several layers recovered performance. Across 12 models, accuracy improved by about 5% AUROC for each tenfold increase in parameters.

Anthropic's interpretability team gave a similar assessment of the whole approach in its [December 2026 priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html): white-box monitoring methods "are not yet reliable enough to serve as a primary line of defense", though they may reveal gaps in monitoring based on outputs.

## Patching

### The method

Activation patching is also called **causal tracing** or **interchange intervention** ([Zhang and Nanda, 2024](https://arxiv.org/abs/2309.16042)). The basic experiment, following [Heimersheim and Nanda (2024)](https://arxiv.org/abs/2404.15255):

1. Write two prompts that differ in one key fact. For example, a **clean** prompt whose answer is "Paris" and a **corrupted** prompt whose answer is "Rome" (my example).
2. Run the model on the clean prompt and save every activation.
3. Run the model on the corrupted prompt, but at one chosen place, overwrite the activation with the saved clean one.
4. Let the run continue and measure the output. If the answer moves towards "Paris", that place carries information that matters for the difference between the two prompts.
5. Repeat for every layer, position or component to draw a map.

Patching differs from ablation (zeroing a component out). An ablation can push the model into a state it never sees in normal use. A patch replaces an activation with another real activation, so everything the two prompts share is left intact.

The idea comes from causal mediation analysis. [Vig et al. (2020)](https://arxiv.org/abs/2004.12265) applied it to gender bias in transformers, treating neurons and attention heads as mediators between input and output, and found the effect concentrated in a small part of the network.

![Animation: one activation at a time copied from a clean run into a corrupted run, with the cells that flip the answer staying lit](../../visuals/gifs/theory/06-interpretability/activation-patching-clean-to-corrupted.gif)

Animation: the five steps above on a toy model, not a real network. In the toy, layer 2 copies the country from its own token to the last position. Patching the country token at layer 3 comes too late, and the answer stays "Rome". Patching it at layer 1 flips the answer to "Paris". Sweeping every cell leaves four lit: the country token before the copy, and the last position after it. The size of the grid and the lit cells are illustrative; maps from real models are measured, and their cells are graded, not simply on or off. Source: [probing_patching_and_steering.py](../../visuals/src/theory/06-interpretability/probing_patching_and_steering.py).

### An influential use: locating facts

[Meng et al. (2022)](https://arxiv.org/abs/2202.05262) used causal tracing to ask where a model stores facts. They found that middle-layer feed-forward modules, acting at the subject's tokens, were decisive for factual predictions. They then built ROME, a method that edits a single fact by modifying those feed-forward weights.

This result has an important sequel, covered under pitfalls below.

### Two directions, two meanings

| Direction | What you do | What it tests |
|---|---|---|
| **Denoising** | Patch clean activations into the corrupted run | Is this activation **sufficient** to restore the behaviour? |
| **Noising** | Patch corrupted activations into the clean run | Is this activation **necessary** to keep the behaviour? |

Heimersheim and Nanda stress that the two are not mirror images. Their example:

- If a behaviour needs A **and** B, denoising either one alone restores nothing, while noising either one breaks it.
- If a behaviour needs A **or** B, denoising either one restores it, while noising either one alone changes nothing.

![Diagram: two small circuits, each patched at part A in both directions. When the behaviour needs A and B, making A clean in a corrupted run leaves the behaviour absent, and corrupting A in a clean run loses it. When it needs A or B, making A clean restores the behaviour, and corrupting A leaves it in place](../../visuals/diagrams/theory/06-interpretability/denoising-and-noising.svg)

Diagram: only part A is patched (yellow). The tick or cross says whether the behaviour appears, and the word under it says whether the patch made a difference. With "and", only noising shows that A matters. With "or", only denoising does. So one direction on its own can make a part that matters look idle. By symmetry, patching B gives the same results. Source: [probing_patching_and_steering_diagrams.py](../../visuals/src/theory/06-interpretability/probing_patching_and_steering_diagrams.py).

### Choices that change the answer

- **The metric.** Heimersheim and Nanda recommend looking at several, and trust the **logit difference** between the right and wrong answers most. Probability is non-linear in the logits: in their example, adding 2 to a logit can raise the probability by 1 or by 40 percentage points, depending on the starting point. Accuracy-style metrics only register a change when the top answer changes, so they miss partial effects.
- **The corruption.** Options include a contrasting prompt, added noise, or averaged activations. [Zhang and Nanda (2024)](https://arxiv.org/abs/2309.16042) show that varying these choices "could lead to disparate interpretability results".
- **The granularity.** A patch can target a whole layer, one position, one head, one neuron, a direction, or an SAE latent.

### Refinements

**Path patching.** Ordinary patching changes an activation and lets the effect spread everywhere downstream. [Path patching (Goldowsky-Dill et al., 2023)](https://arxiv.org/abs/2304.05969) restricts the effect to chosen paths, for example "the output of head A, only as read by head B". This tests whether two components interact directly. The authors of the IOI circuit, described in the [circuits note](residual-stream-and-circuits.md), used a version of path patching as their main discovery method.

**Attribution patching.** A full patching sweep needs one forward pass per location. [Attribution patching (Nanda)](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching) approximates all of them at once:

- Estimate each patch's effect as (clean activation − corrupted activation) × (gradient of the metric at the corrupted run).
- This takes two forward passes and one backward pass in total, however many locations there are.
- Nanda estimates a 30,000-fold speed-up in one GPT-2 XL example.
- It is a linear approximation, so it is least reliable for large changes. In his tests it worked poorly for whole residual-stream patches. He presents it as a tool for generating hypotheses, to be confirmed with real patching.
- [Syed et al. (2023)](https://arxiv.org/abs/2310.10348) used it for automated circuit discovery and report that it outperformed earlier methods.

**Patching directions.** Patching a whole head assumes the head is the right unit. [Distributed alignment search (Geiger et al., 2023)](https://arxiv.org/abs/2303.02536) instead uses gradient descent to **find** the direction or subspace whose patching best matches a hypothesised high-level variable. This allows a single neuron to play several roles.

### Pitfalls

**A patched direction can fool you.** [Makelov et al. (2023)](https://arxiv.org/abs/2311.17030) describe an "interpretability illusion". Patching along a learned direction can change the output as if a feature had been changed, when in fact the patch activated a dormant parallel pathway that the model does not normally use. Changing behaviour and finding the feature responsible for it are different goals. The authors do not reject the method. They show what extra evidence is needed.

**Models repair themselves.** [McGrath et al. (2023)](https://arxiv.org/abs/2307.15771) found that ablating one attention layer causes a later layer to compensate. They call this the **Hydra effect**. It occurs even in models trained without dropout. So a small effect from removing a component does not prove the component was unimportant. The backup name-mover heads in the IOI circuit are another instance.

**Knowing where is not knowing how to edit.** [Hase et al. (2023)](https://arxiv.org/abs/2301.04213) tested the assumption behind ROME. They found that a fact can be changed by editing weights at a different location from the one causal tracing points to, and that tracing results do not indicate which layer is best to edit. Their conclusion: better mechanistic understanding "may not always translate to insights about how to best change their behavior". Makelov et al. offer a mechanistic explanation of this mismatch through their illusion.

**Results are local to your prompts.** A patching result describes the difference between the clean and corrupted prompts chosen. Components that both prompts use equally are invisible. Heimersheim and Nanda note that results do not establish behaviour outside the prompt distribution tested.

## Steering

### The method

1. Collect activations for inputs that show a behaviour and inputs that do not.
2. Subtract the average of one group from the average of the other. The result is a **steering vector**.
3. During generation, add a multiple of that vector to the residual stream at a chosen layer.
4. The multiplier sets the strength. A negative multiplier pushes the other way.

![Diagram: two panels showing the same plane. On the left are two clouds of activations, one where the behaviour is absent and one where it is shown, with an arrow from the average of the first to the average of the second. On the right the same arrow starts at a new activation and moves it up and to the right at strength +1, or the opposite way at strength −1](../../visuals/diagrams/theory/06-interpretability/steering-vector.svg)

Diagram: each small dot is the activation of one input, and the two large dots are the averages. The arrow between them is the steering vector (yellow). On the right, the same arrow moves an activation that belongs to neither group, forwards or backwards. The points are made up, and only two of the many dimensions of a real activation are shown. Source: [probing_patching_and_steering_diagrams.py](../../visuals/src/theory/06-interpretability/probing_patching_and_steering_diagrams.py).

No weights change. The intervention happens at inference time and can be switched off.

### Main variants

| Method | How the vector is made | Notes |
|---|---|---|
| [Activation Addition (Turner et al., 2023)](https://arxiv.org/abs/2308.10248) | Difference in activations for one pair of prompts, such as "Love" and "Hate" | Needs a single pair and no optimisation |
| [Contrastive Activation Addition (Panickssery et al., 2023)](https://arxiv.org/abs/2312.06681) | Average difference over many positive and negative examples | Added at every token position after the user's prompt; reported to work on top of fine-tuning and system prompts |
| [Representation engineering (Zou et al., 2023)](https://arxiv.org/abs/2310.01405) | A family of methods for reading and controlling population-level representations | Applied to honesty, harmlessness and power-seeking |
| [Function vectors (Todd et al., 2024)](https://arxiv.org/abs/2310.15213) | Extracted from the attention heads that carry a task demonstrated in context | Adding one triggers the task with no examples in the prompt |
| [Persona vectors (Chen et al., 2025)](https://arxiv.org/abs/2507.21509) | Directions for character traits such as sycophancy, from a natural-language description of the trait | Used to monitor and to counteract personality shifts during fine-tuning |
| SAE latent clamping | Fix one sparse autoencoder latent at a high value | The basis of the Golden Gate Claude demonstration |

### Two well-known cases

**The refusal direction.** [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717) studied 13 open-weight chat models of up to 72 billion parameters.

- In each, a single difference-of-means direction, computed from harmful and harmless instructions, mediates refusal.
- Removing that direction stops the model refusing harmful requests.
- Adding it makes the model refuse harmless ones.
- The paper's own caveats: it is an existence proof, the extraction relies on heuristics, the name "refusal direction" is a functional label whose meaning is uncertain, and the result may not carry over to untested models.

The authors draw the safety conclusion themselves: current safety fine-tuning is brittle. [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md) returns to this.

**Golden Gate Claude.** In May 2024, [Anthropic](https://www.anthropic.com/news/golden-gate-claude) turned up one SAE latent for the Golden Gate Bridge in Claude 3 Sonnet and made the result public for 24 hours.

- The model brought the bridge into answers where it was not relevant. Asked what it imagined it looked like, it was likely to say the Golden Gate Bridge.
- Anthropic stressed that this was not a system prompt or fine-tuning. It was a precise change to the model's internal activations.

**A practical use.** [Google DeepMind's interpretability team](https://www.lesswrong.com/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability) recounts a case from Anthropic's testing of Claude Sonnet 4.5. Alignment tests showed 0% misalignment, but the model was recognising that it was being tested. Subtracting an evaluation-awareness steering vector partly removed that effect and revealed a rate of roughly 8%. The best vector came from a single contrastive pair of prompts.

### Limits

**Reliability.** [Tan et al. (2024)](https://arxiv.org/abs/2407.12404) measured how steering vectors behave across many inputs:

- Within the training distribution, the effect varies a great deal from one input to the next.
- For some concepts, spurious biases in the data largely determine whether steering works on a given input.
- Vectors often generalise to new distributions, but for several concepts reasonable changes to the prompt make them fail.

**Simple baselines win.** [AxBench (Wu et al., 2025)](https://arxiv.org/abs/2501.17148) compared control methods on Gemma 2 models across 500 concepts.

| Task | Best | Then | Not competitive |
|---|---|---|---|
| Steering the output | Prompting | Fine-tuning | Sparse autoencoders |
| Detecting a concept | Difference of means, linear probe, ReFT-r1 (no significant difference) | | Sparse autoencoders |

So if the aim is only to make a model write about something, asking it to in the prompt works better than steering. Steering's distinctive uses are different:

- Changing behaviours the model will not change on request (as in the evaluation-awareness case).
- Testing a hypothesis about what a direction means.
- Acting in settings where the prompt cannot be trusted or edited.

**Side effects.** Steering scores in AxBench combine three ratings: whether the concept appears, whether the answer still follows the instruction, and whether it is fluent. Strong steering raises the first and lowers the other two. The refusal paper likewise found that removing the refusal direction consistently lowered accuracy on one benchmark (TruthfulQA), while most others were unaffected.

## All three on one small network

The script trains a small network on a task where everything is known, then applies each tool in turn.

- **The task:** given three numbers (a, b, c), answer whether a > b. The third number is irrelevant.
- **The question:** what do probing, patching and steering each say about "a > b" and about "c > 0"?

```python
import numpy as np

rng = np.random.default_rng(0)

# 1. A toy task. Inputs are three numbers (a, b, c). The label is "a > b". c is irrelevant.
def data(n):
    x = rng.uniform(-1, 1, size=(n, 3))
    return x, (x[:, 0] > x[:, 1]).astype(float)

# 2. A small network, 3 -> 16 -> 16 -> 1, trained by hand-written backpropagation.
sizes = [3, 16, 16, 1]
Ws = [rng.normal(size=(i, o)) * np.sqrt(2 / i) for i, o in zip(sizes, sizes[1:])]
bs = [np.zeros(o) for o in sizes[1:]]

def forward(x, edit=None):
    """Returns the output logit and the first hidden layer. `edit` can change that layer mid-run."""
    h1 = np.maximum(x @ Ws[0] + bs[0], 0)
    if edit is not None:
        h1 = edit(h1)
    h2 = np.maximum(h1 @ Ws[1] + bs[1], 0)
    return (h2 @ Ws[2] + bs[2])[:, 0], h1, h2

for step in range(3000):
    x, y = data(256)
    logit, h1, h2 = forward(x)
    g = ((1 / (1 + np.exp(-logit))) - y)[:, None] / len(x)       # gradient of the cross-entropy loss
    g2 = (g @ Ws[2].T) * (h2 > 0)
    g1 = (g2 @ Ws[1].T) * (h1 > 0)
    for W, b, inp, grad in zip(Ws, bs, (x, h1, h2), (g1, g2, g)):
        W -= 0.5 * inp.T @ grad
        b -= 0.5 * grad.sum(0)

x, y = data(4000)
logit, h1, _ = forward(x)
print(f"model accuracy: {((logit > 0) == y).mean():.1%}")

# 3. PROBING: can a linear readout of the hidden layer predict a property? Fit on half, test on the other half.
def probe_accuracy(acts, target):
    A = np.c_[acts, np.ones(len(acts))]
    w = np.linalg.lstsq(A[:2000], 2 * target[:2000] - 1, rcond=None)[0]
    return ((A[2000:] @ w > 0) == target[2000:]).mean()

print("\nlinear probe on hidden layer 1, held-out accuracy")
print(f"  is a > b (the task):          {probe_accuracy(h1, y):.1%}")
print(f"  is c > 0 (irrelevant):        {probe_accuracy(h1, (x[:, 2] > 0).astype(float)):.1%}")
print(f"  shuffled labels (control):    {probe_accuracy(h1, rng.permutation(y)):.1%}")

# 4. Two candidate directions in the hidden layer: mean difference between the two groups of each property.
def mean_difference(acts, target):
    return acts[target == 1].mean(0) - acts[target == 0].mean(0)

task_dir = mean_difference(h1, y)
c_dir = mean_difference(h1, (x[:, 2] > 0).astype(float))

# 5. PATCHING: run a "corrupted" input (a < b, c < 0) but copy in part of layer 1 from a "clean" run (a > b, c > 0).
clean = x[(y == 1) & (x[:, 2] > 0)][:400]
corrupt = x[(y == 0) & (x[:, 2] < 0)][:400]
clean_logit, clean_h1, _ = forward(clean)
corrupt_logit, _, _ = forward(corrupt)

def restored(edit):
    patched_logit, _, _ = forward(corrupt, edit)
    return ((patched_logit - corrupt_logit).mean() / (clean_logit - corrupt_logit).mean())

def patch_direction(direction):
    u = direction / np.linalg.norm(direction)
    return lambda h: h + ((clean_h1 - h) @ u)[:, None] * u      # swap only the component along u

print("\nactivation patching, share of the clean-vs-corrupted logit gap restored")
print(f"  patch all of layer 1:           {restored(lambda h: clean_h1):.0%}")
print(f"  patch only the task direction:  {restored(patch_direction(task_dir)):.0%}")
print(f"  patch only the c direction:     {restored(patch_direction(c_dir)):.0%}")

# 6. STEERING: add a multiple of the task direction to layer 1 on inputs where a < b. Does the answer change?
losing = x[y == 0][:1000]
random_dir = rng.normal(size=16)
random_dir *= np.linalg.norm(task_dir) / np.linalg.norm(random_dir)
print("\nsteering inputs where a < b: share of answers that say 'a > b'")
print("  strength   task direction   random direction")
for strength in (0, 1, 2, 4):
    share = [(forward(losing, lambda h: h + strength * v)[0] > 0).mean() for v in (task_dir, random_dir)]
    print(f"  {strength:8d}   {share[0]:14.0%}   {share[1]:16.0%}")
```

Output:

```
model accuracy: 99.5%

linear probe on hidden layer 1, held-out accuracy
  is a > b (the task):          96.7%
  is c > 0 (irrelevant):        96.3%
  shuffled labels (control):    50.2%

activation patching, share of the clean-vs-corrupted logit gap restored
  patch all of layer 1:           100%
  patch only the task direction:  97%
  patch only the c direction:     -1%

steering inputs where a < b: share of answers that say 'a > b'
  strength   task direction   random direction
         0               1%                 1%
         1              99%                 0%
         2             100%                 0%
         4             100%                 0%
```

Walking through it:

1. **Data and model.** The label depends only on a and b. The network has two hidden layers of 16 units and is trained by hand-written backpropagation to 99.5% accuracy.
2. **`forward` with an `edit` hook.** The function can pause after the first hidden layer, let a caller change the activations, and carry on. Patching and steering are both just edits at this point.
3. **Probing.** A linear readout of layer 1 predicts "a > b" at 96.7% on held-out data. It also predicts "c > 0" at 96.3%, although c has nothing to do with the task. With shuffled labels it scores 50.2%, so the probe is not simply memorising.
4. **What the probe result means.** The layer encodes c because the first layer's random initial weights pass it through, and training had no reason to delete it. On probing evidence alone, c looks as important as the task.
5. **Directions.** For each property, the difference between the mean activation of the two groups gives one direction in layer 1.
6. **Patching.** Each corrupted input (a < b, c < 0) is run with part of layer 1 copied from a clean input (a > b, c > 0). Copying the whole layer restores 100% of the logit gap, as it must. Copying only the component along the task direction restores 97%. Copying only the component along the c direction restores −1%, which is nothing.
7. **What the patching result means.** The model uses the task direction and ignores the c direction. This is the distinction that probing could not make.
8. **Steering.** Adding the task direction to layer 1 on inputs where a < b makes the model answer "a > b" on 99% of them at strength 1. A random direction of the same length does nothing. The 1% at strength 0 is the model's own error rate.

![Diagram: bars for two facts in the small network. A probe reads a > b with 96.7% accuracy and c > 0 with 96.3%, both far above the 50% of guessing. Patching the direction for a > b restores 97% of the logit gap, and patching the direction for c > 0 restores −1%](../../visuals/diagrams/theory/06-interpretability/represented-is-not-used.svg)

Diagram: the probe cannot tell the two facts apart, and patching can. Copying in the c direction restores nothing (yellow), so the network carries c but does not use it. Both pairs of bars are drawn on the same scale from 0 to 100%, but they measure different things. A probe gets 50% by guessing, and a useless patch gets 0%. Source: [probing_patching_and_steering_diagrams.py](../../visuals/src/theory/06-interpretability/probing_patching_and_steering_diagrams.py).

What the toy leaves out:

- Its one hidden direction really is the mechanism. In a real model, a direction that steers well may work through a side route (the illusion described earlier).
- It has no redundancy, so there is no self-repair to hide a component's importance.
- "Steering" here flips a yes-or-no answer. In a language model, strong steering also damages fluency.

## Summary of trade-offs

| Tool | Strength | Weakness |
|---|---|---|
| Linear probe | Cheap; strong at detection; gives a direction | Shows availability, not use; can latch on to a correlated property |
| Non-linear probe | Finds information stored in complicated forms | May compute the answer itself; needs control tasks |
| Activation patching | Causal; controlled; works at any granularity | One forward pass per location; specific to the prompt pair |
| Path patching | Separates direct from indirect effects | Many more experiments to run |
| Attribution patching | Whole-model map from three passes | An approximation; poor for large patches |
| Direction search (DAS) | Does not assume neurons or heads are the right unit | Can find directions that work through unused pathways |
| Steering vector | No training; reversible; one line at inference | Unreliable across inputs; loses to prompting for plain control |
| SAE latent steering | Concept chosen from an unsupervised dictionary | Not competitive on AxBench |

## Common confusions

- **"The probe is accurate, so the model uses this information."** Accuracy shows the information is available. The toy model encodes c at 96% and ignores it.
- **"The probe is accurate, so it detects the concept I labelled."** It detects whatever best separates the two groups of training examples. For deception probes, that turned out to be largely the instruction, or whether the answer was affirmative.
- **"Patching and ablation are the same."** Ablation deletes. Patching substitutes a real activation from another run, which keeps everything the two runs share.
- **"Denoising and noising give the same map."** One tests sufficiency and the other necessity. They disagree whenever there is redundancy.
- **"Removing it changed nothing, so it does nothing."** Later layers can compensate.
- **"Causal tracing found where the fact is, so that is where to edit it."** Localisation and editing success turned out to be largely unrelated.
- **"A steering vector that works proves the model has that concept as a direction."** It proves the output can be moved that way. The route may not be the one the model normally uses.
- **"Steering is a stronger form of prompting."** For getting a concept into the output, prompting currently does better.
- **"The logit lens is a probe."** It is a fixed readout through the model's own unembedding, with nothing trained. The tuned lens, which trains a small map per layer, is closer to a probe. Both are covered in [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md).

## Related concepts

- [Residual stream and circuits](residual-stream-and-circuits.md): the stream these tools act on, and the circuits that patching is used to find.
- [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md): the unsupervised alternative to supervised directions, and the linear representation hypothesis.
- [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md): the logit lens and tuned lens.
- [Feed-forward and activations](../02-architecture/feed-forward-and-activations.md): the MLP blocks that causal tracing implicated in factual recall.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): why written reasoning is not a reliable window on a model, which is the case for looking at activations.
- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md): the training-time route to changing behaviour that steering is compared with.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): the prompting baseline, and the in-context tasks that function vectors capture.
- [Attention head roles](attention-head-roles.md): what ablation and patching have established about individual heads.
- [Attribution graphs](attribution-graphs.md): graphs as hypotheses that interventions then test.
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): what the refusal direction means for jailbreak defences
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): the behaviours that probes and steering vectors are used to look for

## Sources

- [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644) (Alain and Bengio, 2016)
- [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368) (Hewitt and Liang, 2019)
- [Information-Theoretic Probing with Minimum Description Length](https://arxiv.org/abs/2003.12298) (Voita and Titov, 2020)
- [Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals](https://arxiv.org/abs/2006.00995) (Elazar et al., 2020)
- [Probing Classifiers: Promises, Shortcomings, and Advances](https://arxiv.org/abs/2102.12452) (Belinkov, 2021)
- [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382) (Li et al., 2023)
- [Emergent Linear Representations in World Models of Self-Supervised Sequence Models](https://arxiv.org/abs/2309.00941) (Nanda, Lee and Wattenberg, 2023)
- [Language Models Represent Space and Time](https://arxiv.org/abs/2310.02207) (Gurnee and Tegmark, 2023)
- [The Geometry of Truth](https://arxiv.org/abs/2310.06824) (Marks and Tegmark, 2024)
- [Discovering Latent Knowledge in Language Models Without Supervision](https://arxiv.org/abs/2212.03827) (Burns et al., 2023)
- [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407) (Goldowsky-Dill et al., 2025)
- [What Do Linear Deception Probes Actually Detect?](https://arxiv.org/abs/2612.36358) (Ni et al., 2026)
- [Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation](https://arxiv.org/abs/2612.09097) (Binkyte et al., 2026)
- [Linear Probe Accuracy Scales with Model Size and Benefits from Multi-Layer Ensembling](https://arxiv.org/abs/2604.13386) (Nordby, Pais and Parrack, 2026)
- [Interpretability team priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) (Lindsey, Anthropic, 2026)
- [Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias](https://arxiv.org/abs/2004.12265) (Vig et al., 2020)
- [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) (Meng et al., 2022)
- [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042) (Zhang and Nanda, 2024)
- [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255) (Heimersheim and Nanda, 2024)
- [Localizing Model Behavior with Path Patching](https://arxiv.org/abs/2304.05969) (Goldowsky-Dill et al., 2023)
- [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small](https://arxiv.org/abs/2211.00593) (Wang et al., 2022)
- [Attribution Patching: Activation Patching At Industrial Scale](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching) (Nanda; blog write-up of work done in 2022)
- [Attribution Patching Outperforms Automated Circuit Discovery](https://arxiv.org/abs/2310.10348) (Syed, Rager and Conmy, 2023)
- [Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations](https://arxiv.org/abs/2303.02536) (Geiger et al., 2023)
- [Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching](https://arxiv.org/abs/2311.17030) (Makelov, Lange and Nanda, 2023)
- [The Hydra Effect: Emergent Self-repair in Language Model Computations](https://arxiv.org/abs/2307.15771) (McGrath et al., 2023)
- [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) (Hase et al., 2023)
- [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248) (Turner et al., 2023)
- [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Panickssery et al., 2023)
- [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405) (Zou et al., 2023)
- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024)
- [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213) (Todd et al., 2024)
- [Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://arxiv.org/abs/2507.21509) (Chen et al., 2025)
- [Golden Gate Claude](https://www.anthropic.com/news/golden-gate-claude) (Anthropic, 2024)
- [A Pragmatic Vision for Interpretability](https://www.lesswrong.com/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability) (Nanda et al., Google DeepMind, 2025)
- [Analyzing the Generalization and Reliability of Steering Vectors](https://arxiv.org/abs/2407.12404) (Tan et al., 2024)
- [AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders](https://arxiv.org/abs/2501.17148) (Wu et al., 2025)
