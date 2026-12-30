# Attention head roles

## In one sentence

An attention head's "role" is a short description of the job it does (for example "look one token back" or "copy a name to the output"), and a role is only earned when where the head looks, what it writes, and what breaks when it is removed all tell the same story.

## Why it matters

- Heads are the most natural unit to name in a transformer. Each has its own attention pattern that can be drawn, and each writes separately into the [residual stream](residual-stream-and-circuits.md).
- Most published circuits are described as casts of named heads: induction heads, name movers, successor heads. Reading that literature needs the vocabulary.
- Named heads have practical uses. Heads have been pruned to shrink models, edited to repair behaviour, and monitored to predict when a model will ignore its context.
- The names are easy to over-trust. A tidy attention pattern is the cheapest evidence there is, and on its own it says little about what a head does.

## Where this note fits

- [Self-attention](../02-architecture/self-attention.md) explains how a head computes its output.
- [Residual stream and circuits](residual-stream-and-circuits.md) splits a head into a QK circuit (where it looks) and an OV circuit (what it moves), and builds an induction circuit by hand.
- [Probing, patching and steering](probing-patching-and-steering.md) covers the interventions used to test a claimed role.
- This note is the catalogue: which roles have been found, how each was established, and how far the labels can be trusted.

## What a role is made of

A head does two things, so a description of its role has two halves, plus a test.

| Evidence | Question | How it is measured | What it cannot tell you |
|---|---|---|---|
| Attention pattern (QK) | Where does the head look? | Average attention on chosen position pairs, often on synthetic prompts | What is moved, or whether it matters |
| Output (OV) | What does it write once it looks there? | Project the head's output onto the unembedding, or onto the inputs of later heads | Whether the model relies on it |
| Intervention | Does behaviour change without it? | Ablation, activation patching, path patching | What the head would do on other inputs |

A convention used throughout this note: heads are named `layer.head`. In GPT-2 small, which has 12 layers of 12 heads, "head 9.9" is head 9 of layer 9, both counted from zero.

Two terms come up repeatedly:

- **Direct effect:** the change in the output logits caused by what the head itself writes, read straight through the unembedding.
- **Indirect effect:** the change caused by later components reading what the head wrote. A head early in the model usually matters only this way.

## A catalogue of named heads

The table lists the roles that appear most often. Each is described in more detail below.

| Role | Looks at | Writes | First described in |
|---|---|---|---|
| Previous-token head | The position one back | "The token before me was X" | Small attention-only models |
| Duplicate-token head | An earlier copy of the current token | "This token has appeared before" | GPT-2 small (IOI) |
| Induction head | The token after an earlier copy of the current token | A vote for that token as the next one | Small attention-only models |
| Copying head / name mover | A candidate answer in the context | A vote for the token it looks at | One-layer models; GPT-2 small (IOI) |
| S-inhibition head | The repeated name | An instruction to later heads not to look there | GPT-2 small (IOI) |
| Negative / copy-suppression head | A token the model is already predicting | A vote against that token | GPT-2 small |
| Backup head | Same as the head it backs up | The same thing, but only when the main head is missing | GPT-2 small (IOI) |
| Successor head | A token with a natural order | The next item (Monday → Tuesday) | GPT-2, Pythia, Llama-2 |
| Syntactic and coreference heads | A word's grammatical partner | Not established; defined by pattern only | BERT |
| "Correct letter" head | The label of the right answer | That label (A, B, C…) | Chinchilla 70B |
| Retrieval head | The relevant passage in a long context | The retrieved tokens | Long-context models |
| Function-vector head | The examples in a few-shot prompt | A compact code for the task | Several open models |

### Heads that move information around

These heads do not vote for an answer themselves. They leave notes in the residual stream that later heads read.

- **Previous-token heads** copy information about the preceding token into the current position. [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) describe one as a head "which copies information from the previous token into the next token".
- **Duplicate-token heads** attend to earlier copies of the current token. [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) points out that this is harder than it sounds: matching on token identity alone would make the head attend to its own position, so the head has to be skewed towards positions that are not the current one.
- **Induction heads** complete repeated patterns. The [abstract of Olsson et al.](https://arxiv.org/abs/2209.11895) defines them as heads that "complete token sequences like [A][B] ... [A] -> [B]". The paper defines them by two measurable properties on repeated random sequences:
  - **Prefix matching:** "The head attends back to previous tokens that were followed by the current and/or recent tokens."
  - **Copying:** "The head's output increases the logit corresponding to the attended-to token."
- An induction head needs a previous-token head in an earlier layer. The same paper notes that they do not occur in one-layer models, "because they require a composition of attention heads in different layers".
- Larger models have looser versions. Olsson et al. hypothesise heads that do a "fuzzy" match, completing `[A*][B*] … [A] → [B]` where `A*` is merely similar to `A`. [Ren et al. (2024)](https://arxiv.org/abs/2402.13055) report **semantic induction heads**, which attend to one end of a syntactic or knowledge-graph relation and raise the logits of the other end.

### Heads that write the answer

- **Copying heads.** The [framework paper](https://transformer-circuits.pub/2021/framework/index.html) found that "most attention heads in one layer models dedicate an enormous fraction of their capacity to copying": if the head attends to a token, that token becomes more likely as the next one.
- **Name mover heads** are the copying heads of the indirect object identification (IOI) circuit in GPT-2 small. In the words of [Wang et al. (2022)](https://arxiv.org/abs/2211.00593), they "attend to previous names in the sentence, and copy the names they attend to".
- **Successor heads** increment. [Gould et al. (2023)](https://arxiv.org/abs/2312.09230) describe "attention heads that increment tokens with a natural ordering, such as numbers, months, and days", turning "Monday" into "Tuesday". They report these in models "with as few as 31 million parameters, and at least as many as 12 billion parameters".
- **"Correct letter" heads.** In the 70-billion-parameter Chinchilla model answering multiple-choice questions, [Lieberum et al. (2023)](https://arxiv.org/abs/2307.09458) identified a small set of components that write the answer, including a category of heads they call "correct letter" heads.

### Heads that regulate other heads

The IOI paper is the main source for these. Its circuit has 26 heads in seven classes, listed here with the head numbers from the paper's circuit diagram.

| Class | Heads in GPT-2 small | Job |
|---|---|---|
| Previous-token | 2.2, 4.11 | Mark the token after the first mention of the subject |
| Duplicate-token | 0.1, 3.0 (and 0.10) | Notice the subject's name is repeated |
| Induction | 5.5, 6.9 (and 5.8, 5.9) | Notice the same thing by a second route |
| S-inhibition | 7.3, 7.9, 8.6, 8.10 | Stop the name movers looking at the subject |
| Name mover | 9.6, 9.9, 10.0 | Copy the remaining name to the output |
| Negative name mover | 10.7, 11.10 | Vote against the name the movers chose |
| Backup name mover | 9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9 | Step in when the name movers are removed |

![Diagram: the IOI circuit in GPT-2 small, with layers 0 to 11 running upwards. Previous-token heads feed induction heads. Induction and duplicate-token heads tell the S-inhibition heads that John is repeated, and those tell the name movers to skip John. The name movers push for Mary, the negative heads push against her, and the backup heads are dashed](../../visuals/diagrams/theory/06-interpretability/ioi-circuit.svg)

Diagram: how 26 of GPT-2 small's heads complete the sentence at the bottom, each drawn at its own layer. Follow the message (yellow) up to the name movers, which copy out the name that is left. Green heads favour the right name and red ones vote against it. The wording of the messages is mine, the MLPs are left out, and the order from left to right means nothing. Source: [attention_head_roles_diagrams.py](../../visuals/src/theory/06-interpretability/attention_head_roles_diagrams.py).

Three of these classes are worth a closer look, because each breaks a simple intuition.

- **S-inhibition heads** have no direct effect on the answer. The paper says they "write in the query of the Name Mover Heads, inhibiting their attention" to the repeated name. Their whole effect runs through another head's attention pattern.
- **Negative heads** push the wrong way. The IOI authors speculated that they help the model "hedge". [McDougall et al. (2023)](https://arxiv.org/abs/2310.04625) later gave a fuller account of head 10.7, which they call **copy suppression**: "If components in earlier layers predict a certain token, and this token appears earlier in the context, the head suppresses it." They report that this "improves overall model calibration", and that the mechanism accounts for 76.9% of the head's impact.
- **Backup heads** do nothing visible until something upstream breaks. Copy suppression explains part of this too. If an over-confident copier is ablated, "there is nothing to suppress", so the negative head goes quiet and the output recovers. McDougall et al. find that this accounts for 39% of the self-repair in a narrow task.

### Heads that track grammar

These were found in BERT before the QK and OV vocabulary existed, and they are defined by attention pattern alone.

- [Clark et al. (2019)](https://arxiv.org/abs/1906.04341) found heads that attend "to the direct objects of verbs, determiners of nouns, objects of prepositions, and coreferent mentions with remarkably high accuracy".
- The same paper found many heads with simpler habits: "attending to delimiter tokens, specific positional offsets, or broadly attending over the whole sentence", with heads in the same layer often behaving alike.
- [Voita et al. (2019)](https://arxiv.org/abs/1905.09418) found comparable heads in a translation model: "the most important and confident heads play consistent and often linguistically-interpretable roles."

### Heads defined by a whole task

More recent work defines roles by what the head contributes to a task, with less attention to the exact pattern.

- **Function-vector heads.** [Todd et al. (2023)](https://arxiv.org/abs/2310.15213) find that "a small number attention heads transport a compact representation of the demonstrated task" in a few-shot prompt. [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md) covers what that vector does.
- **Retrieval heads.** [Wu et al. (2024)](https://arxiv.org/abs/2404.15574) study how models find a fact in a long context. They report that the heads responsible are sparse ("less than 5%" of heads), present in every long-context model they examined, and causal: pruning them "leads to failure in retrieving relevant information and results in hallucination", while pruning random other heads does not.
- **A four-stage map.** A survey by [Zheng et al. (2024)](https://arxiv.org/abs/2409.03752) sorts the published heads into four stages borrowed from human problem solving: Knowledge Recalling, In-Context Identification, Latent Reasoning and Expression Preparation. It is a filing system for the literature more than a finding about models.

## Worked example: scoring six heads

The script below builds a two-layer, attention-only model by hand, in the same style as the induction circuit in [Residual stream and circuits](residual-stream-and-circuits.md#worked-example-an-induction-circuit-built-by-hand), which has an animation of the two heads at work. This time there are three heads per layer:

- two that form a working induction circuit (1.0 and 2.0);
- one that works against it (2.1);
- three with clean attention patterns and nothing to say (1.1, 1.2 and 2.2).

It then scores every head the way papers do: on sequences made of random tokens repeated twice, so that the only way to predict the second half is to look back at the first.

```python
import numpy as np

rng = np.random.default_rng(0)
V, N = 11, 6                                   # 11 tokens (token 0 is <bos>), 6 random tokens per half
T = 1 + 2 * N                                  # <bos> + a random half + the same half again
# Residual stream regions, as in the hand-built circuit of the previous note.
TOK, POS, PREV, OUT = slice(0, V), slice(V, V + T), slice(V + T, 2 * V + T), slice(2 * V + T, 3 * V + T)
d = 3 * V + T
ident = np.diag([0.0] + [1.0] * (V - 1))       # token identity, ignoring <bos>

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def make_head(qk_blocks, ov_blocks):
    QK, OV = np.zeros((d, d)), np.zeros((d, d))
    for q, k, m in qk_blocks: QK[q, k] = m
    for r, w, m in ov_blocks: OV[r, w] = m
    return QK, OV

to_bos = (TOK, TOK.start, 10)                  # "if nothing better matches, rest on <bos>"
match_prev_note = (TOK, PREV, 20 * np.eye(V))  # query: my token; key: the note a previous-token head left
layers = [{                                    # layer 1
    "1.0": make_head([(POS, POS, 20 * np.eye(T, k=-1))], [(TOK, PREV, ident)]),
    "1.1": make_head([(TOK, TOK, 20 * ident), (POS, POS, -40 * np.eye(T)), to_bos], []),
    "1.2": make_head([(TOK, TOK.start, 20)], []),
}, {                                           # layer 2
    "2.0": make_head([match_prev_note, to_bos], [(TOK, OUT, ident)]),
    "2.1": make_head([match_prev_note, to_bos], [(TOK, OUT, -0.4 * ident)]),
    "2.2": make_head([(POS, POS, 20 * np.eye(T, k=-1))], []),
}]
names = [n for layer in layers for n in layer]
W_U = np.zeros((d, V)); W_U[OUT] = 5 * np.eye(V)

def run(ids, removed=None):
    stream = np.zeros((T, d))
    stream[np.arange(T), ids] = 1                              # token identity
    stream[np.arange(T), V + np.arange(T)] = 1                 # position
    patterns, outputs = {}, {}
    for layer in layers:
        added = np.zeros_like(stream)
        for name, (QK, OV) in layer.items():
            scores = stream @ QK @ stream.T                    # scores[destination, source]
            scores[np.triu_indices(T, k=1)] = -np.inf          # causal mask
            patterns[name] = softmax(scores)
            outputs[name] = patterns[name] @ stream @ OV if name != removed else np.zeros_like(stream)
            added += outputs[name]
        stream = stream + added                                # all heads in a layer write at once
    return patterns, outputs, stream @ W_U

second = np.arange(N + 1, T)                   # positions in the repeated half
ask = second[:-1]                              # positions where the next token can be predicted
samples = [np.concatenate([[0], h, h]) for h in (rng.permutation(np.arange(1, V))[:N] for _ in range(200))]

def loss(removed=None):
    total = 0.0
    for ids in samples:
        logp = np.log(softmax(run(ids, removed)[2]))
        total -= logp[ask, ids[ask + 1]].mean()
    return total / len(samples)

score = {n: np.zeros(5) for n in names}        # previous, duplicate, induction, <bos>, direct effect
for ids in samples:
    patterns, outputs, _ = run(ids)
    for n in names:
        p, direct = patterns[n], outputs[n] @ W_U
        right = direct[ask, ids[ask + 1]]
        score[n] += [p[np.arange(1, T), np.arange(T - 1)].mean(),     # looks one position back
                     p[second, second - N].mean(),                    # looks at the earlier copy of its token
                     p[second, second - N + 1].mean(),                # looks at what followed that copy
                     p[:, 0].mean(),                                  # looks at <bos>
                     (right - (direct[ask].sum(1) - right) / (V - 1)).mean()]

base = loss()
print(f"loss on the repeated half: {base:.2f}\n")
print("        share of attention going to ...            direct effect   loss change")
print("head    previous  duplicate  induction  <bos>      on right token  if removed")
for n in names:
    s = score[n] / len(samples)
    print(f"{n:<8}{s[0]:8.2f}{s[1]:11.2f}{s[2]:11.2f}{s[3]:7.2f}{s[4]:17.2f}{loss(n) - base:13.2f}")
```

Output:

```
loss on the repeated half: 0.40

        share of attention going to ...            direct effect   loss change
head    previous  duplicate  induction  <bos>      on right token  if removed
1.0         1.00       0.00       0.00   0.15             0.00         1.99
1.1         0.08       1.00       0.00   0.54             0.00         0.00
1.2         0.08       0.00       0.00   1.00             0.00         0.00
2.0         0.08       0.00       1.00   0.54             5.00         3.91
2.1         0.08       0.00       1.00   0.54            -2.00        -0.34
2.2         1.00       0.00       0.00   0.15             0.00         0.00
```

Walking through it:

1. **The stream.** As in the earlier note, the residual stream has four labelled regions: token identity (`TOK`), position (`POS`), a note about the previous token (`PREV`) and a vote for the next token (`OUT`). Only `OUT` is read by the unembedding `W_U`.
2. **`make_head`.** Each head is two matrices. `QK` says which region of the destination (the query) is compared with which region of the source (the key). `OV` says which region is read at the source and which is written at the destination. An empty list for the OV blocks means the head writes nothing.
3. **Layer 1.** Head 1.0 looks one position back and writes that token's identity into `PREV`. Head 1.1 looks for an earlier copy of its own token, with a penalty on its own position (the trick Nanda's glossary describes). Head 1.2 always looks at `<bos>`. Heads 1.1 and 1.2 have no OV circuit.
4. **Layer 2.** Heads 2.0 and 2.1 share one QK circuit: "find a position whose `PREV` note matches my token". Head 2.0 writes the token it finds into `OUT`. Head 2.1 writes the same token with a negative sign, at 40% of the strength. Head 2.2 has the same QK circuit as head 1.0 and no OV circuit.
5. **`run`.** All heads in a layer read the same stream and their outputs are added together. Passing `removed` zeroes one head's output, which is a zero ablation.
6. **The pattern scores.** For each head the script averages its attention on four kinds of position: one back ("previous"), the earlier copy of the current token ("duplicate"), the token after that copy ("induction"), and `<bos>`. The last two are measured in the repeated half only.
7. **The direct effect.** `outputs[n] @ W_U` is what the head alone adds to the logits. The score is the logit it adds to the correct next token minus the average it adds to the others.
8. **The loss change.** The cross-entropy loss on the repeated half is recomputed with each head removed in turn.

What the table shows:

- **Heads 1.0 and 2.2 have identical attention patterns** (1.00 on the previous token). Removing 1.0 costs 1.99 in loss. Removing 2.2 costs nothing, because it moves nothing. The pattern is the same and the role is not.
- **Head 1.1 is a perfect duplicate-token head by its pattern**, and it is equally irrelevant here. In the IOI circuit the same pattern belongs to a head that matters. Whether a pattern is a role depends on what the head writes and who reads it.
- **Head 1.0 has a direct effect of 0.00 and still matters.** Its entire contribution is indirect: it writes the note that head 2.0's keys read. Direct logit attribution alone would have ranked it with the idle heads.
- **Heads 2.0 and 2.1 have identical patterns and opposite jobs.** Both score 1.00 on induction. One adds 5.00 to the correct logit, the other subtracts 2.00. Only the OV circuit tells them apart.
- **Removing head 2.1 improves the loss** by 0.34. That is an artefact of the toy, in which copying is always right, so a head that votes against the copy can only hurt. In a real model the copier is sometimes over-confident, which is the case McDougall et al. make for copy suppression helping calibration.
- **The small stray numbers are bookkeeping.** The 0.08 in the "previous" column is the one position (out of twelve) whose previous token is `<bos>`. The 0.54 in the `<bos>` column is the first seven positions, where there is nothing to match yet and the head rests on `<bos>`.

![Diagram: six attention grids on the sequence A to F repeated twice. Heads 1.0 and 2.2 show the same stripe one place back, 1.1 a stripe on the earlier copy, 1.2 a single column on the start token. Heads 2.0 and 2.1 show the same induction stripe, but 2.0 adds 5.00 to the right token and 2.1 takes away 2.00](../../visuals/diagrams/theory/06-interpretability/head-pattern-thumbnails.svg)

Diagram: where each of the six heads looks. Each row is the token doing the looking, each column is a token it can look at, and the dot is `<bos>`. The stripes tell the roles apart, but 2.0 and 2.1 have the same one and opposite effects (yellow). The letters stand for the random tokens, and the effects are the direct effects in the table. Source: [attention_head_roles_diagrams.py](../../visuals/src/theory/06-interpretability/attention_head_roles_diagrams.py).

## How roles are found in practice

The methods fall into the same three groups as the evidence table. The survey by [Zheng et al. (2024)](https://arxiv.org/abs/2409.03752) splits them slightly differently, into "Modeling-Free" methods (which only run and perturb the model) and "Modeling-Required" methods (which train something extra, such as a probe or a gate).

1. **Look at the pattern.** Tools such as BertViz ([Vig, 2019](https://arxiv.org/abs/1906.05714)) draw attention at several scales, and one of the tool's stated uses is "locating relevant attention heads". Pattern scores like those in the code above automate the search.
2. **Read the weights.** Multiply the OV circuit by the embedding and unembedding and see which tokens map to which. A copying head has a strongly positive diagonal: token X in, more of token X out. The framework paper notes the opposite sign too: heads with "large negative eigenvalues" in their OV matrix that mostly attend to the current token, "potentially serving as a mechanism to delete information".
3. **Measure the direct effect.** Project each head's output onto the logit of the correct answer. This is how the name movers and negative name movers were found: they were "the heads that have the strongest direct effect" on the IOI logit difference.
4. **Trace backwards with patching.** Once the output heads are known, path patching asks which earlier heads change their queries, keys or values. This is how the S-inhibition heads were found, and it is the only way to find heads whose effect is purely indirect.
5. **Learn a gate per head.** Instead of testing heads one at a time, train a set of switches. [Voita et al. (2019)](https://arxiv.org/abs/1905.09418) did this to prune heads. Causal head gating ([Nam et al., 2025](https://dl.acm.org/doi/abs/10.52202/085713-3856)) learns "soft gates over heads" and sorts them into "facilitating, interfering, or irrelevant" for a task, without needing prompt templates.

## Most heads can be removed

Two 2019 papers tested how many heads a trained model needs.

- [Michel, Levy and Neubig (2019)](https://arxiv.org/abs/1905.10650) found that "a large percentage of attention heads can be removed at test time without significantly impacting performance", and that "some layers can even be reduced to a single head".
- [Voita et al. (2019)](https://arxiv.org/abs/1905.09418) pruned an English–Russian translation model from 48 encoder heads to 10 for "a drop of only 0.15 BLEU". They observed that "specialized heads are last to be pruned".

What this does and does not show:

- It shows that, for one task, most of the work is done by a minority of heads. That is the same picture as the IOI circuit, which uses 26 of GPT-2 small's 144 heads.
- It does not show the other heads are useless. They may serve other tasks. A head that looks idle on translation benchmarks may be essential for something the benchmark does not test.
- It does not show a removed head had no role. Backup heads exist precisely to make removals look harmless. In the IOI paper, removing the name movers reduced the logit difference by only 5%.

## Is the attention pattern an explanation?

There is an older debate, from before circuit analysis, about whether attention weights explain a model's prediction. It is worth knowing because the same mistake keeps being made.

| Paper | Claim |
|---|---|
| [Jain and Wallace (2019)](https://arxiv.org/abs/1902.10186), "Attention is not Explanation" | Attention weights "are frequently uncorrelated with gradient-based measures of feature importance", and "very different attention distributions" can give the same prediction |
| [Wiegreffe and Pinter (2019)](https://arxiv.org/abs/1908.04626), "Attention is not not Explanation" | The verdict "depends on one's definition of explanation"; they propose four tests for when attention can be used this way |
| [Kobayashi et al. (2020)](https://arxiv.org/abs/2004.10102) | Attention weights "are only one of the two factors that determine the output of attention"; the other is the size of the vector being moved |
| [Abnar and Zuidema (2020)](https://arxiv.org/abs/2005.00928) | Information from different tokens gets mixed across layers, so raw weights become unreliable as explanations; "attention rollout" and "attention flow" trace the mixing |

The debate began in a different setting (Wiegreffe and Pinter's tests are framed for recurrent networks, not transformers). The lessons carry over directly:

- **A weight is not a contribution.** A head can put all its attention on a token and move a vector of nearly zero size. Kobayashi et al. found that once vector norms are counted, BERT pays "poor attention to special tokens", the reverse of what the raw weights suggested.
- **Position is not identity.** By the upper layers, the vector at a position is no longer just "that token". Attending to position 7 means reading whatever earlier layers have written there.
- **Resting positions exist.** A head with nothing to do has to put its attention somewhere, because the weights must sum to one. Heads 2.0 and 2.1 in the code do this on `<bos>` for the first half of every sequence. Attention on a delimiter is often this and nothing more. (My reading, consistent with the Clark et al. and Kobayashi et al. findings.)

The QK and OV split is the modern answer. The pattern is half the story, and it is only claimed to be half.

## How stable is a role?

A role label quietly implies three things: the head does this job everywhere, it does only this job, and it always will. Each has been tested.

### One head, several jobs

- **Sometimes the label holds widely.** Copy suppression is presented as "one main role across the entire training distribution" for head 10.7, and still explains 76.9% of its impact, not all of it.
- **Sometimes it does not.** Gould et al. report "interpretable polysemanticity" in a successor head of a Pythia model: on natural language data it does other identifiable things as well as incrementing.
- **Explanations found on a narrow task can fail on a wider one.** Lieberum et al. compressed the "correct letter" heads to a small subspace representing an "Nth item in an enumeration" feature. When they randomised the answer labels, they found it was "only a partial explanation".
- **The same head can help on one task and hurt on another.** [Wang (2026)](https://arxiv.org/abs/2606.07560) splits candidate function-vector heads in three Pythia models into "writers", which support the correct answer, and "cancellers", which suppress it. Removing the cancellers improved accuracy by 2.4 to 6.8 percentage points in all six settings tested, yet "the same components can support correct predictions in another task".

### Roles depend on the other heads

- The causal head gating paper reports "that individual head roles depend on interactions with others (low modularity)" and that models "contain multiple sparse task-sufficient sub-circuits".
- That fits the backup-head story. Whether a head is "the name mover" or "a backup" depends on which other heads are present.

### Roles move during training

- [Tigges et al. (2024)](https://arxiv.org/abs/2407.10827) followed circuits across 300 billion tokens of training in models from 70 million to 2.8 billion parameters. Components "may be implemented by different attention heads over time", while "the overarching algorithm that they implement remains".
- [Yin and Steinhardt (2025)](https://arxiv.org/abs/2502.14010) found that "many FV heads start as induction heads during training before transitioning to the FV mechanism".
- [Singh et al. (2024)](https://arxiv.org/abs/2404.07129) studied why induction heads appear suddenly. In a controlled setting they identify "three underlying subcircuits that interact to drive IH formation".

The practical conclusion is to treat a role as a property of an algorithm more than of a particular head. "This model has a previous-token step" is more durable than "head 4.11 is the previous-token head". (My reading of the three papers above.)

### Roles recur across tasks and models

The better news is that the same roles turn up repeatedly.

- [Merullo et al. (2023)](https://arxiv.org/abs/2310.08744) showed that the IOI circuit reproduces in a larger GPT-2 and is mostly reused for a different task (Colored Objects), with "about a 78% overlap in in-circuit attention heads". Adjusting four middle-layer heads raised accuracy on that task from 49.6% to 93.7%.
- Tigges et al. found that algorithms and component types "can replicate across model scale".
- Successor heads and retrieval heads were each reported across several model families.

## Which heads drive in-context learning?

This is the best example of a role claim being revised as evidence accumulated.

1. **2022: induction heads.** Olsson et al. showed that induction heads form at "precisely the same point as a sudden sharp increase in in-context learning ability". They were explicit about the strength of the evidence: "strong, causal" for small attention-only models and "correlational" for larger models with MLPs.
2. **2024: causal evidence in larger models.** [Crosbie and Shutova (2024)](https://arxiv.org/abs/2407.07011) ablated induction heads in Llama-3-8B and InternLM2-20B. Performance on abstract pattern tasks fell by up to about 32%, "bringing the performance close to random".
3. **2025: a competing head type.** Yin and Steinhardt compared induction heads with function-vector heads in 12 models and concluded that "few-shot ICL performance depends primarily on FV heads, especially in larger models". Their suggested reconciliation is that induction comes first in training and helps the model learn the function-vector mechanism.

The second and third results are not directly contradictory. They use different models, tasks and ways of selecting and ablating heads, and the outcome of an ablation depends heavily on those choices (see [Probing, patching and steering](probing-patching-and-steering.md)). What is settled is narrower: both kinds of head exist, both matter for some few-shot tasks, and their relative weight depends on the model and the task.

## Limits of the head as a unit

- **Heads are not guaranteed to be the right pieces.** A head can carry several unrelated signals in superposition, and one signal can be spread over several heads. [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md) covers the same problem for neurons.
- **Heads are half the model.** The MLP layers hold roughly two thirds of a transformer's parameters, and the IOI authors noted that the role of the MLPs in their circuit was not explained.
- **A role says what, not always how.** "This head attends to the correct answer" leaves open how the query came to encode which answer was correct. [Attribution graphs](attribution-graphs.md) are one attempt to describe the same computations in terms of features instead of heads, and they have the opposite weakness: they describe the MLPs well and attention patterns poorly.
- **Named heads are a small sample.** The roles in this note were found on tasks chosen because they were tractable. Most heads in most models have no published description.

## Summary of trade-offs

| Way of assigning a role | Cost | What it establishes | Main risk |
|---|---|---|---|
| Attention pattern | One forward pass | Where the head looks | Idle heads with tidy patterns; attention on resting positions |
| OV / weights analysis | No data needed | What the head would move | Ignores what earlier layers have put in the stream |
| Direct logit attribution | One forward pass | Which heads write the answer | Blind to indirect effects (previous-token, S-inhibition) |
| Ablation | One pass per head | Whether the task needs the head | Backup heads hide importance; result depends on the ablation used |
| Path patching | Many passes | Which head feeds which, through which input | Slow; needs a clean and a corrupted prompt |
| Learned gates | A training run | A sufficient subset of heads for a dataset | Several different subsets can be sufficient |

## Common confusions

- **"A head attends to X, so it uses X."** The pattern shows where the head looks. Whether anything is moved, and whether anyone reads it, are separate questions. Heads 1.1 and 2.2 in the code are the counterexample.
- **"Induction head" names one head.** An induction head only works with a previous-token head feeding its keys. The pair is the circuit.
- **"If removing a head changes nothing, it has no role."** Backup heads and self-repair can hide the damage. The IOI name movers are the standard example.
- **"If removing a head improves performance, it is a bug."** Negative heads lower confidence. On a narrow test that looks like harm, and over the whole distribution it can improve calibration.
- **"Head 9.9 is a name mover" is a fact about GPT-2.** It is a fact about GPT-2 small on IOI-style sentences. The same head will be doing other things on other text, and a retrained model would probably put the role elsewhere.
- **"Attention is not explanation" means patterns are worthless.** The claim is that weights alone are not a reliable account of a prediction. Combined with the OV circuit and an intervention, they are one of the three legs of a role.
- **"Every head has a role."** Many heads can be pruned for a given task, and most have never been described. Absence of a label is the normal state.

## Related concepts

- [Self-attention](../02-architecture/self-attention.md): queries, keys, values and how several heads share a layer.
- [Residual stream and circuits](residual-stream-and-circuits.md): QK and OV circuits, composition between heads, and the IOI circuit as a whole.
- [Probing, patching and steering](probing-patching-and-steering.md): ablation and patching, and why the result depends on how they are done.
- [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md): why any fixed unit (neuron or head) may mix several signals.
- [Attribution graphs](attribution-graphs.md): circuits drawn from features instead of heads.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): induction heads and function vectors from the point of view of what a prompt can do.

## Sources

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Elhage et al., 2021)
- [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Olsson et al., 2022); [arXiv abstract](https://arxiv.org/abs/2209.11895)
- [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (Wang et al., 2022)
- [Copy Suppression: Comprehensively Understanding an Attention Head](https://arxiv.org/abs/2310.04625) (McDougall et al., 2023)
- [Successor Heads: Recurring, Interpretable Attention Heads In The Wild](https://arxiv.org/abs/2312.09230) (Gould et al., 2023)
- [Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla](https://arxiv.org/abs/2307.09458) (Lieberum et al., 2023)
- [What Does BERT Look At? An Analysis of BERT's Attention](https://arxiv.org/abs/1906.04341) (Clark et al., 2019)
- [Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned](https://arxiv.org/abs/1905.09418) (Voita et al., 2019)
- [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) (Michel, Levy and Neubig, 2019)
- [Attention is not Explanation](https://arxiv.org/abs/1902.10186) (Jain and Wallace, 2019)
- [Attention is not not Explanation](https://arxiv.org/abs/1908.04626) (Wiegreffe and Pinter, 2019)
- [Attention is Not Only a Weight: Analyzing Transformers with Vector Norms](https://arxiv.org/abs/2004.10102) (Kobayashi et al., 2020)
- [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928) (Abnar and Zuidema, 2020)
- [A Multiscale Visualization of Attention in the Transformer Model](https://arxiv.org/abs/1906.05714) (Vig, 2019)
- [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213) (Todd et al., 2023)
- [Retrieval Head Mechanistically Explains Long-Context Factuality](https://arxiv.org/abs/2404.15574) (Wu et al., 2024)
- [Identifying Semantic Induction Heads to Understand In-Context Learning](https://arxiv.org/abs/2402.13055) (Ren et al., 2024)
- [Attention Heads of Large Language Models: A Survey](https://arxiv.org/abs/2409.03752) (Zheng et al., 2024)
- [Circuit Component Reuse Across Tasks in Transformer Language Models](https://arxiv.org/abs/2310.08744) (Merullo, Eickhoff and Pavlick, 2023)
- [LLM Circuit Analyses Are Consistent Across Training and Scale](https://arxiv.org/abs/2407.10827) (Tigges et al., 2024)
- [What needs to go right for an induction head? A mechanistic study of in-context learning circuits and their formation](https://arxiv.org/abs/2404.07129) (Singh et al., 2024)
- [Induction Heads as an Essential Mechanism for Pattern Matching in In-context Learning](https://arxiv.org/abs/2407.07011) (Crosbie and Shutova, 2024)
- [Which Attention Heads Matter for In-Context Learning?](https://arxiv.org/abs/2502.14010) (Yin and Steinhardt, 2025)
- [Causal head gating: a framework for interpreting roles of attention heads in transformers](https://dl.acm.org/doi/abs/10.52202/085713-3856) (Nam et al., NeurIPS 2025)
- [Function-Vector Heads Are Two Populations: Writers and Cancellers in In-Context Learning](https://arxiv.org/abs/2606.07560) (Wang, 2026)
- [A Comprehensive Mechanistic Interpretability Explainer & Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) (Nanda, read December 2026)
