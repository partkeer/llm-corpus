# Superposition and sparse autoencoders

## In one sentence

Models appear to pack more concepts into a layer than it has dimensions (superposition), which makes individual neurons hard to read, and a sparse autoencoder is a second, small network trained to unpack a layer's activations into a longer list of parts that each fire rarely and, with luck, each mean one thing.

## Why it matters

- It explains why the obvious approach to interpretability, reading one neuron at a time, mostly fails in language models.
- Sparse autoencoders (SAEs) were the central tool of interpretability research from 2023 to 2025, and they sit behind most "we found a feature for X" results.
- The picture has since become more complicated. Several careful evaluations found that SAEs lose to simple baselines on practical tasks, and two of the labs that built them have reduced their emphasis on them. A corpus note has to carry both halves.

## The problem: neurons that mean several things

The simplest hope for interpretability is that each neuron detects one thing. Sometimes that holds. Often it does not.

- A neuron that responds to several unrelated things is called **polysemantic**. A neuron with one meaning is **monosemantic**.
- [Zoom In (Olah et al., 2020)](https://distill.pub/2020/circuits/zoom-in/) gives a vision example: one InceptionV1 neuron responds to cat faces, fronts of cars and cat legs.
- [Towards Monosemanticity (Bricken et al., 2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html) reports the same in language models: neurons that activate on mixtures of seemingly unrelated inputs.

Polysemantic neurons break circuit analysis. Zoom In puts it as arithmetic: a neuron with five meanings connected to another with five meanings is effectively 25 connections that cannot be considered one at a time.

## The explanation: superposition

### The hypothesis

[Toy Models of Superposition (Elhage et al., 2022)](https://transformer-circuits.pub/2022/toy-model/index.html) proposes a cause. The steps:

1. A model would benefit from tracking a very large number of features (properties of the input).
2. A layer has a fixed number of dimensions, far fewer than the number of useful features.
3. Each feature is represented as a **direction** in the layer's activation space. Several features can be active together, and their directions add up.
4. If each feature needed its own perpendicular direction, a layer with $n$ dimensions could hold only $n$ features.
5. But a high-dimensional space has room for many more directions that are **almost** perpendicular. The model can use those, and hold more features than it has dimensions. This is **superposition**.

The paper's summary is that networks "want to represent more features than they have neurons". It hypothesises that real networks are "noisily simulating larger, highly sparse networks".

### The cost, and why sparsity pays for it

Directions that are only almost perpendicular overlap slightly. So when one feature is active, a little of it leaks into the readout of others. The paper calls this **interference**.

Interference only hurts when two overlapping features are active at once. That depends on how often features fire:

- **Dense** features (active on most inputs) collide constantly. Superposition is not worth it.
- **Sparse** features (active on few inputs) rarely collide. The occasional error is a good price for representing many more of them.

Most features of language are sparse. "This text is about the Golden Gate Bridge" is false of almost every sentence.

### What the toy models showed

The experiments train tiny networks to squeeze synthetic features through a narrow layer and reconstruct them. The features vary in **importance** (how much the loss cares) and **sparsity**.

| Setting | What the model learned |
|---|---|
| No non-linearity | Only the most important features, one per dimension. No superposition. |
| ReLU output, dense features | The same: top features only |
| ReLU output, sparse features | More features than dimensions, on non-perpendicular directions |

The paper opens with the smallest version of this: five features and a layer with two dimensions. With dense features the model keeps the two most important ones, one per axis, and the other three are not represented. As the features become sparser it fits in more: first four, as two pairs pointing in opposite directions, and then all five, as five directions 72° apart (a pentagon).

![Animation: five feature directions in a plane, two on the axes when dense and all five in a pentagon when sparse](../../visuals/gifs/theory/06-interpretability/superposition-five-features-two-dims.gif)

Animation: the five-features-in-two-dimensions case. Dense features: two get an axis each and three are dropped. Sparse features: all five fit, as a pentagon (the step with two opposite pairs is skipped). Switching one feature on leaves a shadow on each neighbour, because their directions are not perpendicular to it; the shadow is the active arrow projected onto the neighbour, about 0.31 of its length. When two neighbours are on together, each one reads too high (the red extensions). That collision is rare when features are sparse. The two far features would get a negative reading, which the ReLU removes, so it is not drawn. Source: [superposition_and_sparse_autoencoders.py](../../visuals/src/theory/06-interpretability/superposition_and_sparse_autoencoders.py).

Further findings:

- The switch between "not represented", "in superposition" and "given its own dimension" is abrupt. The paper describes it as a phase change.
- Features arrange themselves into regular shapes: opposite pairs, triangles, pentagons, tetrahedrons.
- A second experiment showed that a model can also **compute** in superposition, not only store.

The authors caution against carrying the toy results over to real networks. They say it is "very unclear what to generalize".

### Polysemanticity and superposition are not the same thing

- Superposition is a hypothesis about the whole layer: more features than dimensions.
- Polysemanticity is an observation about single neurons.
- [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) notes that superposition implies polysemantic neurons, "but **not** the other way round". There could be an interpretable set of directions that simply is not the neuron axes, which gives polysemantic neurons without superposition.

## The assumption underneath: features are directions

Everything above assumes the **linear representation hypothesis**: that high-level concepts are represented as directions in activation space.

- [Park et al. (2024)](https://arxiv.org/abs/2311.03658) give the idea formal definitions and show how it connects to both linear probing and steering.
- It is a hypothesis, and it has known exceptions. [Engels et al. (2025)](https://arxiv.org/abs/2405.14860) found features that are irreducibly multi-dimensional: days of the week and months of the year are laid out on **circles**, and the models use those circles to do modular arithmetic on dates.
- [Bhalla et al. (2026)](https://arxiv.org/abs/2604.28119) study such curved structures (manifolds) directly. They find that SAEs recover them suboptimally, in a fragmented mix the authors call "dilution", and argue that future methods "should treat geometric objects, not just individual directions, as the basic units of interpretability".

## Sparse autoencoders

### The idea

If activations are sums of a few feature directions drawn from a large hidden set, the task is to recover that set from the activations alone. This is an old problem called **dictionary learning** or sparse coding. A sparse autoencoder is one way to do it at scale.

[Cunningham et al. (2023)](https://arxiv.org/abs/2309.08600) and [Bricken et al. (2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html) introduced the approach to language models at about the same time.

### The architecture

An SAE is a network with one hidden layer, trained on activations collected from one place in a language model (say, the residual stream after layer 12).

1. **Input:** an activation vector $x$ with $d$ dimensions.
2. **Encoder:** a linear map into a much wider layer, followed by ReLU. The result is a vector $f$ of **latents**, all zero or positive.
3. **Decoder:** a linear map back to $d$ dimensions, giving the reconstruction $\hat{x}$.

$$f = \text{ReLU}\big(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\big), \qquad \hat{x} = W_{\text{dec}}\, f + b_{\text{dec}}$$

The training loss has two terms that pull against each other:

$$\mathcal{L} = \underbrace{\lVert x - \hat{x} \rVert^2}_{\text{reconstruct well}} + \underbrace{\lambda \lVert f \rVert_1}_{\text{use few latents}}$$

![Diagram: an input vector of 8 cells, all shaded, widens through the encoder into a column of 24 latents, of which three are lit. The decoder narrows it again into a rebuilt vector of 8 cells that looks almost the same as the input. One loss term sits on the column of latents and asks for few of them. The other joins the two ends and asks them to match](../../visuals/diagrams/theory/06-interpretability/sparse-autoencoder.svg)

Diagram: the input uses every one of its cells, and the wide layer uses only a few (yellow). The rebuilt vector is made from those few and nothing else. The two loss terms (violet) act at different places. The sizes and values are made up: 8 cells, 24 latents and 3 of them on. Brighter means larger, and the constant offsets are left out. Source: [superposition_and_sparse_autoencoders_diagrams.py](../../visuals/src/theory/06-interpretability/superposition_and_sparse_autoencoders_diagrams.py).

How to read the result:

- Each column of $W_{\text{dec}}$ is one **dictionary direction**: a candidate feature direction in the model's activation space.
- Each entry of $f$ says how strongly that candidate is present in this activation.
- The coefficient $\lambda$ sets the balance. Higher means sparser and less accurate.

A note on words: the SAE's units are often called "features". Many authors now say **latents** for the SAE's units and keep "features" for whatever the model truly uses, because whether the two coincide is exactly what is in question. This note follows that usage.

### How a latent gets its label

1. Collect the text snippets on which the latent fires most strongly.
2. Look for the common thread and write a short description.
3. Check it. Does the latent fire on new examples that fit the description, and stay quiet on those that do not?
4. Intervene. Force the latent on or off and see whether the model's output changes in the expected way.

Steps 1 to 3 are now automated with LLMs. [Bills et al. (2023)](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) introduced the approach for neurons: one model writes an explanation, a second model uses it to predict activations, and the match is the score. [Paulo et al. (2024)](https://arxiv.org/abs/2410.13928) built an open pipeline for SAE latents and found them more interpretable than neurons on these scores.

## A sparse autoencoder on a toy problem

The script below builds a case where the truth is known, which is never true of a real model.

- 40 hidden features are packed into 20 dimensions, so the layer is in superposition by construction.
- Each feature is active 5% of the time.
- An SAE with 60 latents is trained on the resulting activations, at two settings of the sparsity penalty. Gradients are written by hand so that every step is visible.

```python
import numpy as np

D, F, K = 20, 40, 60        # activation width, number of true features, dictionary size
rng = np.random.default_rng(0)

# 1. Ground truth: 40 feature directions packed into 20 dimensions (superposition).
true_dirs = rng.normal(size=(F, D))
true_dirs /= np.linalg.norm(true_dirs, axis=1, keepdims=True)

def sample(n):
    """Each feature is on 5% of the time, with a random strength between 0.5 and 1.5."""
    strength = rng.uniform(0.5, 1.5, size=(n, F)) * (rng.random((n, F)) < 0.05)
    return strength @ true_dirs, strength              # the activations, and the hidden truth

# 2. The neurons (the 20 coordinate axes) are polysemantic.
print("features that move neuron 0 by more than 0.3:", int((np.abs(true_dirs[:, 0]) > 0.3).sum()), "of", F)
print(f"best match between a true feature and any single neuron: {np.abs(true_dirs).max(axis=1).mean():.2f}")

# 3. A sparse autoencoder: encode into 60 non-negative codes, decode back, penalise the codes.
def train(l1, steps=6000, lr=0.003):
    W_enc = rng.normal(size=(D, K)) * 0.1
    W_dec = W_enc.T.copy()
    b_enc, b_dec = np.zeros(K), np.zeros(D)
    params = [W_enc, W_dec, b_enc, b_dec]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        x, _ = sample(1024)
        pre = (x - b_dec) @ W_enc + b_enc
        codes = np.maximum(pre, 0)                     # ReLU: a code is zero or positive
        err = codes @ W_dec + b_dec - x
        # Gradients of (squared error + l1 * sum of codes), averaged over the batch, by hand.
        g_out = 2 * err / len(x)
        g_codes = (g_out @ W_dec.T + l1 / len(x)) * (pre > 0)
        grads = [(x - b_dec).T @ g_codes, codes.T @ g_out, g_codes.sum(0), g_out.sum(0) - (g_codes @ W_enc.T).sum(0)]
        for p, g, mi, vi in zip(params, grads, m, v):  # Adam update
            mi[:] = 0.9 * mi + 0.1 * g
            vi[:] = 0.999 * vi + 0.001 * g * g
            p -= lr * (mi / (1 - 0.9 ** step)) / (np.sqrt(vi / (1 - 0.999 ** step)) + 1e-8)
        W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)   # keep each dictionary direction at length 1
    return W_enc, W_dec, b_enc, b_dec

# 4. Did it find the true features? Match each true direction to its closest dictionary direction.
x, strength = sample(20000)
print("\nl1 penalty   variance explained   codes active per input   true features found (cosine > 0.9)")
for l1 in (0.03, 0.4):
    W_enc, W_dec, b_enc, b_dec = train(l1)
    codes = np.maximum((x - b_dec) @ W_enc + b_enc, 0)
    x_hat = codes @ W_dec + b_dec
    explained = 1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    cos = true_dirs @ W_dec.T                          # (40 true features, 60 dictionary directions)
    print(f"{l1:10.2f}   {explained:18.3f}   {(codes > 0).sum(1).mean():22.2f}   {(cos.max(1) > 0.9).sum():10d} of {F}")

print(f"\ntrue features active per input: {(strength > 0).sum(1).mean():.2f}")
j = cos[0].argmax()                                    # the code that best matches true feature 0
on = strength[:, 0] > 0
print(f"code {j}: cosine {cos[0, j]:.2f} with true feature 0; fires on {(codes[on, j] > 0).mean():.0%} of inputs "
      f"where that feature is on and {(codes[~on, j] > 0).mean():.0%} where it is off")
```

Output:

```
features that move neuron 0 by more than 0.3: 5 of 40
best match between a true feature and any single neuron: 0.50

l1 penalty   variance explained   codes active per input   true features found (cosine > 0.9)
      0.03                0.997                    20.78            3 of 40
      0.40                0.870                     4.65           39 of 40

true features active per input: 2.01
code 5: cosine 0.93 with true feature 0; fires on 91% of inputs where that feature is on and 1% where it is off
```

Walking through it:

1. **Ground truth.** `true_dirs` holds 40 unit-length directions in 20 dimensions. Forty directions cannot all be perpendicular in 20 dimensions, so they overlap.
2. **`sample`.** Each input switches on about two features (5% of 40) and adds up their directions. The SAE only ever sees the sum.
3. **Neurons are polysemantic.** Five different features move neuron 0 noticeably. The best single neuron for a feature has cosine similarity 0.50 with it on average. No neuron is a clean detector.
4. **`train`.** The forward pass is three lines: encode, ReLU, decode. The middle block computes the gradient of the two-term loss by hand. The last line of the loop rescales each dictionary direction to length 1, which stops the SAE cheating the penalty by shrinking latents and growing decoder weights.
5. **Low penalty (0.03).** Reconstruction is nearly perfect (0.997 of variance explained), but about 21 latents fire per input and only 3 of the 40 true features are recovered. The SAE has found a dense code that reconstructs well and means nothing.
6. **High penalty (0.4).** Reconstruction is worse (0.870), about 4.7 latents fire per input, and 39 of 40 true features are recovered with cosine above 0.9.
7. **One latent up close.** Latent 5 has cosine 0.93 with true feature 0. It fires on 91% of the inputs where that feature is on and 1% where it is off.

![Diagram: two runs of the same sparse autoencoder. With penalty 0.03 a bar for variance explained is almost full at 0.997, and 3 of 40 squares are lit. With penalty 0.40 the bar is shorter at 0.870, and 39 of 40 squares are lit](../../visuals/diagrams/theory/06-interpretability/rebuilt-but-not-found.svg)

Diagram: the two runs from the code above, with the same 40 true features to find. The run that rebuilds its input best finds almost none of the true features (yellow). The run that rebuilds it less well finds all but one. A full bar would be a perfect rebuild. A feature counts as found when a dictionary direction matches it with cosine above 0.9. Source: [superposition_and_sparse_autoencoders_diagrams.py](../../visuals/src/theory/06-interpretability/superposition_and_sparse_autoencoders_diagrams.py).

Three lessons carry over to real SAEs:

- **Good reconstruction is not evidence of good features.** The better reconstruction here belongs to the worse dictionary.
- **The right sparsity is not known in advance.** Here the answer can be checked. On a real model it cannot.
- **Even the good run is imperfect.** It uses more than twice as many latents as there are true features active (4.65 against 2.01), loses 13% of the variance, and misses one feature.

One caution about the toy itself. It is easy: few features, equal importance, clean linear sums. [Korznikov et al. (2026)](https://arxiv.org/abs/2602.14111) ran a harder synthetic test with known ground truth and report that SAEs "recover only 9% of true features despite achieving 71% explained variance".

## Variants

Most architecture work since 2023 targets one flaw in the basic design. The L1 penalty punishes large activations as well as numerous ones, so the SAE systematically underestimates how active its latents are. This is called **shrinkage**.

| Variant | Change | Claimed benefit |
|---|---|---|
| [Gated (Rajamanoharan et al., 2024)](https://arxiv.org/abs/2404.16014) | Separates "is this latent on?" from "how strongly?", and penalises only the first | Solves shrinkage; needs half as many firing latents for comparable fidelity |
| [TopK (Gao et al., 2024)](https://arxiv.org/abs/2406.04093) | Keeps the $k$ largest latents and zeroes the rest; no L1 term | Sets sparsity directly, which simplifies tuning |
| [JumpReLU (Rajamanoharan et al., 2024)](https://arxiv.org/abs/2407.14435) | Each latent has a learned threshold below which it outputs zero | Best reconstruction at a given sparsity on Gemma 2 9B, against Gated and TopK |
| [Matryoshka (Bussmann et al., 2025)](https://arxiv.org/abs/2503.17547) | Trains nested dictionaries of growing size; each smaller one must reconstruct on its own | General concepts in small dictionaries, specific ones in large; less feature absorption |

Gao et al. note a limitation of TopK: it forces every token to use exactly $k$ latents, when some tokens surely need more than others.

## Relatives: transcoders and crosscoders

An SAE describes what is **in** one layer. Two relatives describe what happens **between** layers.

| Tool | Reads from | Writes to | Purpose |
|---|---|---|---|
| Sparse autoencoder | One layer | The same layer | What is represented here? |
| [Transcoder (Dunefsky et al., 2024)](https://arxiv.org/abs/2406.11944) | The input of an MLP block | The output of that block | What computation does this block do? |
| [Crosscoder (Lindsey et al., 2024)](https://transformer-circuits.pub/2024/crosscoders/index.html) | Several layers, or several models | Several layers, or several models | What persists across layers, or differs between models? |

**Transcoders.** MLP blocks are hard to analyse because one interpretable feature can involve many neurons, each with its own non-linearity. A transcoder replaces the dense block with a wider, sparsely active one that imitates it. The authors report that transcoders do at least as well as SAEs on sparsity, faithfulness and human interpretability.

**Crosscoders.** A feature that sits in the residual stream for ten layers shows up as ten separate latents in ten per-layer SAEs. A crosscoder represents it once. The same tool can compare two models: trained on a base model and its fine-tuned version together, it finds latents present in one and absent in the other. In Anthropic's experiment with one million latents, roughly four to five thousand were specific to each model, and most of those were not immediately interpretable.

Both are the building blocks for feature-level circuit diagrams, which [Attribution graphs](attribution-graphs.md) covers.

## Scaling up

| Work | Model studied | Dictionary size | Notable numbers |
|---|---|---|---|
| [Towards Monosemanticity (2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html) | One-layer transformer, 512-neuron MLP | 512 to 131,072 | Trained on 8 billion activation samples |
| [Scaling Monosemanticity (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) | Claude 3 Sonnet, middle layer | About 1M, 4M and 34M | Fewer than 300 latents active per token; at least 65% of variance explained |
| [Gao et al. (2024)](https://arxiv.org/abs/2406.04093) | GPT-4 | 16 million | Trained on 40 billion tokens |
| [Gemma Scope (2024)](https://arxiv.org/abs/2408.05147) | Gemma 2 2B and 9B (all layers), 27B (selected layers) | Open suite of JumpReLU SAEs | Released openly, because training cost is a barrier outside industry |

What these runs showed:

- **Latents can be specific.** In the one-layer model, a latent for Arabic script fires on tokens that are 81% Arabic, although Arabic is 0.13% of the training data.
- **Latents can be abstract.** In Claude 3 Sonnet, many respond to the same concept across languages, and some respond to images although the SAE was trained on text only.
- **Latents can be causal.** Clamping one to a high value changes the output in line with its label. The best-known case is a Golden Gate Bridge latent.
- **They are not neurons renamed.** For 82% of sampled Sonnet latents, the best-correlated neuron had a correlation of 0.3 or less.
- **Larger dictionaries split latents.** One latent in a small SAE becomes a family of more specific ones in a larger SAE (**feature splitting**).

And what they did not show, in the authors' own words:

- Coverage is incomplete. Sonnet's SAEs had latents for only about 60% of the London boroughs examined. The authors read this as a sign that the model contains many more features than they found, even in the one layer studied.
- Dead latents grow with size: roughly 2%, 35% and 65% of the 1M, 4M and 34M dictionaries never fired on a sample of ten million tokens.
- Substituting the reconstruction for the real activations costs performance. Gao et al. report that GPT-4 with their 16-million-latent SAE spliced in performs like a model trained with 10% of GPT-4's pretraining compute.
- The Sonnet paper found latents related to safety topics, and cautions that the study does not establish their usefulness for safety.

## Problems

### Practical problems

| Problem | What it is |
|---|---|
| Dead latents | Latents that never fire. Wasted capacity. Handled by resampling ([Bricken et al.](https://transformer-circuits.pub/2023/monosemantic-features/index.html)) or an auxiliary loss ([Gao et al.](https://arxiv.org/abs/2406.04093)). |
| Dense latents | Latents that fire on a large share of tokens and are hard to interpret |
| Shrinkage | Activations systematically underestimated because of the L1 penalty |
| Reconstruction error | The part of the activation the SAE does not explain |

On the last row, [Engels et al. (2025)](https://arxiv.org/abs/2410.14670) studied the unexplained part, which they call **dark matter**. About half of the error vector, and over 90% of its size, can be predicted linearly from the original activation. Larger SAEs mostly struggle on the same contexts as smaller ones. So the error is structured, not random noise, and more latents alone do not remove it.

### Conceptual problems

**Latents are not stable units.** [Leask et al. (2025)](https://arxiv.org/abs/2502.04878) tested whether SAEs find a "canonical" set of features: unique, complete and indivisible. They found neither completeness nor indivisibility.

- Larger SAEs contain latents carrying information that smaller ones lack, so the smaller ones are incomplete.
- Latents in larger SAEs often decompose into combinations of latents from smaller ones. Their example: an "Einstein" latent breaks down into "scientist", "Germany" and "famous person".
- Their advice is to pursue other ways of finding units, or to "pragmatically choose the SAE size suited to their task".

**Feature absorption.** [Chanin et al. (2025)](https://arxiv.org/abs/2409.14507) found that a latent which looks monosemantic can fail to fire where it should, because a more specific latent has taken over those cases. They show that this follows from optimising for sparsity whenever features form a hierarchy, and that varying SAE size or sparsity does not fix it.

**Different seeds give different dictionaries.** The [2026 survey by Barez et al.](https://arxiv.org/abs/2611.08438) reports that often fewer than half of latents remain the same across random seeds, although broader semantic clusters are more consistent.

### Do the metrics measure anything?

SAEs are usually scored on reconstruction quality, sparsity and automated interpretability. Three results question those scores.

- [Heap et al. (2025)](https://arxiv.org/abs/2501.17727) trained SAEs on transformers with **random weights**. In many settings the interpretability and reconstruction scores were similar to those from trained models. High scores therefore do not show that learned computation has been recovered.
- [Korznikov et al. (2026)](https://arxiv.org/abs/2602.14111) froze SAE directions or activation patterns at random values. These baselines matched fully trained SAEs on interpretability (0.87 against 0.90), sparse probing (0.69 against 0.72) and causal editing (0.73 against 0.72).
- [SAEBench (Karvonen et al., 2025)](https://arxiv.org/abs/2503.09532) compared over 200 SAEs on eight metrics and found that "gains on proxy metrics do not reliably translate to better practical performance". A later audit of the benchmark itself ([Chanin, 2026](https://arxiv.org/abs/2605.18229)) found two of its metrics unreliable and the rest noisier than assumed.

### Do they help on real tasks?

- [Kantamneni et al. (2025)](https://arxiv.org/abs/2502.16681) tested SAE latents as inputs to probes under four hard conditions: scarce data, class imbalance, label noise and distribution shift. SAEs occasionally won on single datasets, but no SAE-based ensemble consistently beat ensembles of plain baselines.
- [Google DeepMind's interpretability team (2025)](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks) tried to detect harmful intent in prompts, including unseen jailbreaks. Plain linear probes on the residual stream were near-perfect. Probes on SAE latents were distinctly worse out of distribution. Probes on the SAE's reconstruction were also worse, which suggests the SAE discards relevant information.
- The same post records one thing SAEs did well: inspecting the top latents exposed a spurious pattern in the dataset (a question-mark latent separating the two classes).

## Where the field stands (December 2026)

Positions have shifted since the 2023 and 2024 papers. All three items below are statements from the teams that built the largest SAEs.

**Google DeepMind.** The 2025 post above ends by "deprioritising fundamental SAE research for the moment", while not calling SAEs useless. A later post from the same team, [A Pragmatic Vision for Interpretability](https://www.lesswrong.com/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability), describes a pivot away from "the ambitious goal of complete reverse-engineering". Its verdict on SAEs: they are "a powerful tool for unsupervised discovery, but when there is a clear thing to study, you are better served by constructing a dataset to help you investigate it".

**Anthropic.** The interpretability team's [priorities update of 3 December 2026](https://transformer-circuits.pub/2026/priorities-update/index.html) says the team is "mostly studying the model's native components, such as neurons and attention heads, rather than training sparse replacement models to stand in for them". Two reasons are given:

- With AI models as interpretability assistants, "the benefit of working with the sparsest possible decomposition is significantly reduced".
- Native components allow hypotheses to be tested "directly on the original model, without worrying about what a replacement model fails to capture".

**A second look at neurons.** [Shone and Dunlap (2026)](https://alignment.anthropic.com/2026/neuron-basis-theory/), from the Anthropic Fellows programme, re-examine the case against neurons in models of 8 to 32 billion parameters. They separate three kinds of polysemanticity and find that the damaging kind, where a single activation adds two unrelated concepts at once, is rare: at most 0.4 to 1.1% of the signed directions that had a measurable effect. The authors note that their method rests on one particular lens, and that readability under one lens "is only a proxy for interpretability".

My reading of where this leaves things: superposition is still the standard explanation for polysemantic neurons, and SAEs are still a useful way to look for things nobody thought to ask about. What has weakened is the stronger claim, that an SAE's latents are **the** units a model computes with.

## Alternatives

**Decompose the weights, not the activations.** SAEs work on activations, which reflect the data as well as the model. Parameter decomposition splits the model's weights into components instead.

- [Attribution-based Parameter Decomposition (Braun et al., 2025)](https://arxiv.org/abs/2501.14926) looks for components that add up to the original weights, are needed in small numbers on any one input, and are as simple as possible. It worked on toy models, and the authors say scaling it remains a challenge.
- [Stochastic Parameter Decomposition (Bushnaq et al., 2025)](https://arxiv.org/abs/2506.20790) is a more scalable successor, demonstrated on models "slightly larger and more complex".

**Supervised directions.** When the concept is known in advance, a direction can be found directly from labelled examples. That is the subject of [probing, patching and steering](probing-patching-and-steering.md).

## Summary of trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Higher sparsity penalty | Latents closer to single concepts | Worse reconstruction; more shrinkage |
| Larger dictionary | Finer and rarer concepts | More dead latents, splitting and absorption; more compute |
| TopK or JumpReLU over L1 | No shrinkage; easier tuning | TopK fixes the count per token; JumpReLU needs special gradient tricks |
| SAE over neurons | Units that are more often interpretable | A replacement model with its own errors, between you and the real one |
| SAE over a supervised probe | Finds concepts nobody labelled | Loses to the probe when the concept is known |
| Transcoder or crosscoder over SAE | Describes computation across layers | Its description may differ from the model's actual mechanism |

## Common confusions

- **"Superposition is proven."** It is demonstrated in toy models and is the leading hypothesis for real ones. The toy-model authors themselves warn against generalising.
- **"Polysemantic means in superposition."** Superposition implies polysemantic neurons, not the reverse.
- **"An SAE latent is a feature of the model."** It is a feature of the SAE. Whether it matches something the model uses has to be tested by intervention.
- **"High variance explained means the SAE is good."** In the toy above, the better reconstruction came from the worse dictionary. Random-baseline studies make the same point on real models.
- **"A latent labelled X fires whenever X is present."** Absorption means it can go silent in cases covered by a more specific latent.
- **"A bigger SAE gives the true features at higher resolution."** Different sizes give different, overlapping decompositions. None is canonical.
- **"SAEs were abandoned."** They were demoted from the main route to understanding to one tool among several, valued mostly for open-ended discovery.
- **"Features are always single directions."** Days of the week sit on a circle.

## Related concepts

- [Residual stream and circuits](residual-stream-and-circuits.md): the stream that most SAEs are trained on, and why it has no privileged basis.
- [Probing, patching and steering](probing-patching-and-steering.md): supervised ways to find and test directions, and the baselines that SAEs are compared with.
- [Feed-forward and activations](../02-architecture/feed-forward-and-activations.md): the MLP neurons whose polysemanticity started this line of work.
- [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md): directions in a vector space, in their simplest setting.
- [Backpropagation](../03-training/backpropagation.md): the hand-written gradients in the toy SAE are a small instance of it.
- [Optimisers and schedules](../03-training/optimisers-and-schedules.md): the Adam update used in the toy SAE.
- [Attribution graphs](attribution-graphs.md): transcoder features wired into a diagram of one forward pass.

## Sources

- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy-model/index.html) (Elhage et al., 2022; [arXiv version](https://arxiv.org/abs/2209.10652))
- [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) (Olah et al., 2020)
- [A Comprehensive Mechanistic Interpretability Explainer & Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) (Nanda, read December 2026)
- [The Linear Representation Hypothesis and the Geometry of Large Language Models](https://arxiv.org/abs/2311.03658) (Park, Choe and Veitch, 2024)
- [Not All Language Model Features Are One-Dimensionally Linear](https://arxiv.org/abs/2405.14860) (Engels et al., 2025)
- [Do Sparse Autoencoders Capture Concept Manifolds?](https://arxiv.org/abs/2604.28119) (Bhalla et al., 2026)
- [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600) (Cunningham et al., 2023)
- [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html) (Bricken et al., 2023)
- [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) (Templeton et al., 2024)
- [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) (Gao et al., 2024)
- [Improving Dictionary Learning with Gated Sparse Autoencoders](https://arxiv.org/abs/2404.16014) (Rajamanoharan et al., 2024)
- [Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders](https://arxiv.org/abs/2407.14435) (Rajamanoharan et al., 2024)
- [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147) (Lieberum et al., 2024)
- [Learning Multi-Level Features with Matryoshka Sparse Autoencoders](https://arxiv.org/abs/2503.17547) (Bussmann et al., 2025)
- [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (Dunefsky, Chlenski and Nanda, 2024)
- [Sparse Crosscoders for Cross-Layer Features and Model Diffing](https://transformer-circuits.pub/2024/crosscoders/index.html) (Lindsey et al., 2024)
- [Language models can explain neurons in language models](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html) (Bills et al., 2023)
- [Automatically Interpreting Millions of Features in Large Language Models](https://arxiv.org/abs/2410.13928) (Paulo et al., 2024)
- [Decomposing The Dark Matter of Sparse Autoencoders](https://arxiv.org/abs/2410.14670) (Engels, Riggs and Tegmark, 2025)
- [Sparse Autoencoders Do Not Find Canonical Units of Analysis](https://arxiv.org/abs/2502.04878) (Leask et al., 2025)
- [A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders](https://arxiv.org/abs/2409.14507) (Chanin et al., 2025)
- [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) (Heap et al., 2025)
- [Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?](https://arxiv.org/abs/2602.14111) (Korznikov et al., 2026)
- [SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability](https://arxiv.org/abs/2503.09532) (Karvonen et al., 2025)
- [Are Sparse Autoencoder Benchmarks Reliable?](https://arxiv.org/abs/2605.18229) (Chanin, 2026)
- [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](https://arxiv.org/abs/2502.16681) (Kantamneni et al., 2025)
- [Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research](https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks) (Smith et al., Google DeepMind, 2025)
- [A Pragmatic Vision for Interpretability](https://www.lesswrong.com/posts/StENzDcD3kpfGJssR/a-pragmatic-vision-for-interpretability) (Nanda et al., Google DeepMind, 2025)
- [Interpretability team priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) (Lindsey, Anthropic, 2026)
- [Returning to the neuron basis for interpretability, part 1](https://alignment.anthropic.com/2026/neuron-basis-theory/) (Shone and Dunlap, 2026)
- [Attribution-based Parameter Decomposition](https://arxiv.org/abs/2501.14926) (Braun et al., 2025)
- [Stochastic Parameter Decomposition](https://arxiv.org/abs/2506.20790) (Bushnaq, Braun and Sharkey, 2025)
- [A Survey on Sparse Autoencoders](https://arxiv.org/abs/2503.05613) (Shu et al., 2025)
- [Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety](https://arxiv.org/abs/2611.08438) (Barez et al., 2026)
