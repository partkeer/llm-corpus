# Residual stream and circuits

## In one sentence

A transformer can be read as a set of small components that all read from and write to one shared running vector (the residual stream), and a **circuit** is a small group of those components that together carry out one identifiable job.

## Why it matters

- It is the basic vocabulary of **mechanistic interpretability**: the attempt to reverse-engineer a trained network into an algorithm a person can follow.
- It turns "what is this model doing?" into smaller questions: which components matter for this behaviour, what does each read, and what does each write?
- Every later technique in this folder (sparse autoencoders, probing, patching, steering) operates on the residual stream, so the picture has to be clear first.
- The limits are just as important. Fully worked circuits exist only for narrow tasks in small models, and the way they are scored is contested.

## Where this note fits

Two earlier notes introduce pieces of this picture. This note builds on them and does not repeat them.

- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md) explains why residual connections exist and introduces the read-and-write view.
- [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md) covers the logit lens: applying the output layer to an intermediate layer.

The two notes that follow this one cover what the stream contains ([superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md)) and how to test claims about it ([probing, patching and steering](probing-patching-and-steering.md)).

## Vocabulary

Four words carry most of the weight. The definitions below follow [Neel Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) and the article that introduced the circuits research programme, [Zoom In (Olah et al., 2020)](https://distill.pub/2020/circuits/zoom-in/).

| Term | Plain meaning |
|---|---|
| Component | A piece of the architecture: one attention head, one feed-forward (MLP) block, the embedding, the unembedding |
| Feature | A property of the input that the model represents internally, for example "this token is a name" |
| Circuit | The subset of weights and non-linearities that computes later features from earlier ones |
| Residual stream | The running vector at each token position that every component reads from and adds to |

Zoom In made three claims about vision networks, which the field then carried over to language models:

1. Features are the fundamental unit of a network, and they correspond to directions in a layer's activation space.
2. Features are connected by weights into circuits.
3. Analogous features and circuits form across different models and tasks ("universality").

The authors were candid about the third claim. They called their evidence for it anecdotal.

## The residual stream as a shared channel

[A Mathematical Framework for Transformer Circuits (Elhage et al., 2021)](https://transformer-circuits.pub/2021/framework/index.html) is the standard reference for this view. Its starting observation is simple:

> "The residual stream is simply the sum of the output of all the previous layers and the original embedding."

The architecture note has an animation of blocks reading from the stream and adding back to it, under [The residual stream view](../02-architecture/normalisation-and-residuals.md#the-residual-stream-view).

In symbols, for a model with components $c_1, \dots, c_n$ (heads and MLP blocks), the vector at one position after the last layer is:

$$x_{\text{final}} = x_{\text{embed}} + \sum_{i=1}^{n} \text{out}_i$$

Four consequences follow.

### 1. Components talk only through the stream

- Each component reads its input with a linear projection of the stream and writes its output by adding a linear projection back.
- The stream does no computation itself. It is a communication channel.
- [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) describes it as the model's shared memory, and the only way information moves between layers.

### 2. Any later component can read any earlier one

- A head in layer 9 does not only see layer 8. It sees the sum of everything written so far.
- The framework paper calls the product of one component's output weights and a later component's input weights **virtual weights**. They describe how strongly the two are wired together, even when many layers apart.

### 3. Different information can live in different subspaces

- The stream is wide (hundreds to thousands of dimensions). A single head reads and writes a much smaller subspace, often 64 or 128 dimensions according to the framework paper.
- So two components can use the stream at the same time without disturbing each other, by writing to directions that do not overlap.
- The paper also reports "hints" that some heads and MLP neurons do a kind of memory management: they read a piece of information and write its negative, which clears that subspace for other uses.

### 4. The stream has no privileged basis

This is the least intuitive point, so it is worth taking slowly.

1. A **basis** is a choice of axes. The stream's default axes are its numbered dimensions (dimension 0, dimension 1, and so on).
2. A basis is **privileged** when the architecture gives those particular axes a special role. The main example is the neurons just after an element-wise non-linearity such as ReLU, because the non-linearity acts on each axis separately.
3. Nothing acts on the stream's axes separately. Components only apply linear maps to it. If every reader and writer were rotated in the same way, the model would compute exactly the same function.
4. So "dimension 412 of the residual stream" has no reason to mean anything. Meaningful directions exist, but they need not line up with the axes.

The framework paper states it directly: it does not really make sense to look at the "neurons" of the residual stream. This is why the methods in the next two notes search for directions rather than inspecting coordinates.

## Paths through the model

Because the stream is a sum, the model's output can be rewritten as a sum over **paths**.

The idea predates transformers. [Veit et al. (2016)](https://arxiv.org/abs/1605.06431) rewrote residual networks as "a collection of many paths of differing length":

- At each block, a signal can go through the block or take the skip connection around it.
- With $n$ blocks, that gives $2^n$ routes from input to output (my arithmetic: two choices at each of $n$ blocks).
- Their lesion experiments showed the paths behave like an ensemble: they "do not strongly depend on each other".

The framework paper applies the same expansion to small attention-only transformers and gets a clean ladder:

| Model | What it can compute | Why |
|---|---|---|
| Zero layers | Bigram statistics: the next token given only the current one | The only path is embedding straight to unembedding (the **direct path**) |
| One attention layer | Bigrams plus "skip-trigrams" of the form `A … B C` | Each head adds one path: look back at `A` from `B`, and adjust the prediction for `C` |
| Two attention layers | Much richer algorithms | Heads in layer 2 can read what heads in layer 1 wrote (**composition**) |

![Diagram: three small models, each drawn as the set of separate routes from the embedding to the unembedding. With no layers there is one route, the direct path. With one layer there are two, around the head or through it. With two layers there are four, and the last one passes through both heads. The routes are added before the unembedding](../../visuals/diagrams/theory/06-interpretability/paths-through-the-model.svg)

Diagram: every line is one route, and the output is the sum of them all. Each layer doubles the number, because a route can go through its head or around it. Only the last route (yellow) passes through both heads. Each layer is drawn with one head, and more heads give more routes. The sum is exact once the attention patterns are held fixed. Source: [residual_stream_and_circuits_diagrams.py](../../visuals/src/theory/06-interpretability/residual_stream_and_circuits_diagrams.py).

The paper's authors are explicit that this is a first step. They studied models with no MLP blocks and called that omission "a major weakness" of the work.

## Inside one attention head: QK and OV

[Self-attention](../02-architecture/self-attention.md) describes a head with four weight matrices: query, key, value and output. The framework paper regroups them into two.

| Circuit | Matrices | Question it answers |
|---|---|---|
| **QK circuit** | $W_Q^\top W_K$ | Where does this head look? It scores every (destination, source) pair of positions. |
| **OV circuit** | $W_O W_V$ | What does it move? It maps what is found at the source into what is written at the destination. |

![Diagram: one attention head as two lanes. In the first, the query and key matrices join into the QK circuit, which gives a grid of destination positions against source positions with one lit cell in each row. In the second, the value and output matrices join into the OV circuit, drawn as arrows from source tokens to destination tokens. The cell for destination sat and source dog matches the arrow from dog to sat](../../visuals/diagrams/theory/06-interpretability/qk-and-ov.svg)

Diagram: each lit cell in the grid says where one position looks, and each arrow says what is carried there. One pair is marked in both (yellow): "sat" looks at "dog", so what it reads at "dog" is written at "sat". The example is head 1 of the worked example below, which looks one position back. Two positions look at `<bos>` and get no arrow, because this head copies nothing from it. Source: [residual_stream_and_circuits_diagrams.py](../../visuals/src/theory/06-interpretability/residual_stream_and_circuits_diagrams.py).

Three points make this regrouping useful.

- Queries, keys and values are intermediate products. Only the two combined matrices affect the output.
- The two jobs are separate. Changing the QK circuit changes where the head looks without changing what it would copy from each place.
- If the attention pattern is held fixed, the rest of an attention-only model is linear. The paper notes that this gives "a function where the logits are a linear function of the tokens".

### Three ways heads compose

A later head has three inputs that an earlier head's output can feed into.

| Type | The earlier output changes… | Effect |
|---|---|---|
| Q-composition | the later head's query | Changes what the later head searches for |
| K-composition | the later head's key | Changes how source positions advertise themselves |
| V-composition | the later head's value | Changes what gets moved; the two heads chain into a "virtual attention head" |

![Diagram: the same pair of heads three times. In Q-composition the earlier head's output reaches the later head's query and changes what it searches for. In K-composition it reaches the key and changes how source positions advertise themselves, as in the induction head. In V-composition it reaches the value and changes what gets moved](../../visuals/diagrams/theory/06-interpretability/three-compositions.svg)

Diagram: only one thing differs between the three pictures, which is the input that picks up the earlier head's output (yellow). The other two inputs read whatever else is in the stream. This is a simplification. The earlier output travels through the stream as well, and one later head can pick it up through two or three of its inputs at once. Source: [residual_stream_and_circuits_diagrams.py](../../visuals/src/theory/06-interpretability/residual_stream_and_circuits_diagrams.py).

The best-known example of K-composition is the **induction head**, the circuit behind simple pattern copying (`A B … A` → `B`). [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md) explains what it does. The code in this note builds one by hand to show how.

## Reading contributions off the stream

Two techniques follow directly from the sum.

### Direct logit attribution

The unembedding is a linear map, so it can be applied to each term of the sum separately:

$$\text{logits} = W_U \, x_{\text{final}} = W_U \, x_{\text{embed}} + \sum_{i=1}^{n} W_U \, \text{out}_i$$

Each term is that component's **direct** contribution to every token's score. This is direct logit attribution (DLA).

- It answers "which components pushed the answer up, and by how much?" with one forward pass.
- It is usually applied to a **logit difference** between the right answer and a plausible wrong one. [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) notes that this controls for irrelevant effects, such as the model working out that the answer should be a name at all.
- One practical wrinkle: real models apply a final normalisation before the unembedding, and that step is not linear. The framework paper sets layer normalisation aside in its analysis, noting that up to a variable scaling it can be merged into adjacent weights. In practice the scale is treated as fixed when splitting up the logits.

DLA has one large blind spot. It sees only what a component writes **straight to the output**. A component that matters by feeding a later component gets a score of zero. The code below shows exactly this.

### The logit lens

The logit lens applies the unembedding to the stream part-way through the model, to see what the model would predict if it stopped there. It is covered in [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md#reading-the-models-mind-the-logit-lens).

The connection to this note: the logit lens is DLA applied to a partial sum. It reads everything written up to layer $k$ at once, instead of one component at a time.

## Worked example: an induction circuit built by hand

The script below builds a two-layer, attention-only transformer with hand-chosen weights. Nothing is trained. It is a deliberately clean toy:

- The residual stream is divided into four labelled regions, so it is visible who writes where. A trained model uses overlapping directions instead.
- There is one head per layer, no MLP and no normalisation, which is the setting of the framework paper.
- A weak bigram habit is wired into the direct path ("the" tends to be followed by "cat"), so there is something for the circuit to override.

![Animation: two attention heads passing a note through the residual stream to predict a repeated token](../../visuals/gifs/theory/06-interpretability/induction-circuit-two-heads.gif)

Animation: the model built by the script below, on the prompt `<bos> the dog sat on the`. Head 1 writes each token's previous token into `PREV` (nothing is written for `<bos>`). Head 2, at the last "the", looks for the position whose `PREV` note is "the", finds "dog" with weight 1.0 and copies "dog" into `OUT`. The logits are 5.00 for "dog" against 2.00 for "cat", so the prediction is "dog". With head 1 switched off there are no notes, head 2 rests on `<bos>`, the "dog" logit falls to 0.00 and the prediction reverts to "cat". Source: [residual_stream_and_circuits.py](../../visuals/src/theory/06-interpretability/residual_stream_and_circuits.py).

```python
import numpy as np

vocab = ["<bos>", "the", "dog", "cat", "sat", "on"]
V, T = len(vocab), 8                          # vocabulary size, maximum sequence length
# The residual stream has 4 labelled regions. Every component reads some regions and writes to others.
TOK, POS, PREV, OUT = slice(0, V), slice(V, V + T), slice(V + T, 2 * V + T), slice(2 * V + T, 3 * V + T)
d = 3 * V + T

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def head(stream, W_QK, W_OV):
    """One attention head: W_QK decides where to look, W_OV decides what to move."""
    scores = stream @ W_QK @ stream.T                        # scores[destination, source]
    scores[np.triu_indices(len(stream), k=1)] = -np.inf      # causal mask: no looking ahead
    pattern = softmax(scores)
    return pattern @ stream @ W_OV, pattern

# Head 1 (layer 1), "previous token": position p looks at position p-1 and notes down the token it finds there.
QK1, OV1 = np.zeros((d, d)), np.zeros((d, d))
QK1[POS, POS] = 20 * np.eye(T, k=-1)                         # query: my position; key: the position before
OV1[TOK, PREV] = np.diag([0, 1, 1, 1, 1, 1])                 # read token identity, write it to PREV

# Head 2 (layer 2), "induction": look for a place whose PREV note equals my own token, and copy the token there.
QK2, OV2 = np.zeros((d, d)), np.zeros((d, d))
QK2[TOK, PREV] = 20 * np.eye(V)                              # query: my token; key: the PREV note left by head 1
QK2[TOK, TOK.start] = 10                                     # no match anywhere? rest on <bos>
OV2[TOK, OUT] = np.diag([0, 1, 1, 1, 1, 1])                  # read token identity, write it to OUT

# Unembedding: read OUT strongly, plus a weak bigram habit straight from the token ("the" is followed by "cat").
W_U = np.zeros((d, V))
W_U[OUT] = 5 * np.eye(V)
W_U[TOK.start + vocab.index("the"), vocab.index("cat")] = 2

def run(words, ablate_head1=False):
    ids = [vocab.index(w) for w in words]
    embed = np.zeros((len(ids), d))
    embed[np.arange(len(ids)), ids] = 1                      # token identity
    embed[np.arange(len(ids)), V + np.arange(len(ids))] = 1  # position
    out1, pat1 = head(embed, QK1, OV1)
    if ablate_head1:
        out1 = np.zeros_like(out1)
    out2, pat2 = head(embed + out1, QK2, OV2)                # head 2 reads what head 1 wrote
    return embed, out1, out2, pat1, pat2

words = ["<bos>", "the", "dog", "sat", "on", "the"]
embed, out1, out2, pat1, pat2 = run(words)
final = embed + out1 + out2                                  # the residual stream is just a running sum
logits = final[-1] @ W_U

print("head 1, each position looks at:", [words[i] for i in pat1.argmax(1)])
print("head 2, last position looks at:", {f"{i}:{w}": round(float(p), 2) for i, (w, p) in enumerate(zip(words, pat2[-1]))})
print("prediction after '... on the':", vocab[logits.argmax()])

print("\ncontribution to the final logits     dog    cat")
parts = {"embedding (direct path)": embed, "head 1 (previous token)": out1, "head 2 (induction)": out2}
for name, part in parts.items():
    contrib = part[-1] @ W_U                                 # the unembedding is linear, so logits split up exactly
    print(f"  {name:<32} {contrib[2]:6.2f} {contrib[3]:6.2f}")
total = sum(part[-1] @ W_U for part in parts.values())
print(f"  {'sum of the three rows':<32} {total[2]:6.2f} {total[3]:6.2f}")
print(f"  {'actual logits of the model':<32} {logits[2]:6.2f} {logits[3]:6.2f}")

embed, out1, out2, pat1, pat2 = run(words, ablate_head1=True)
logits = (embed + out1 + out2)[-1] @ W_U
print("\nwith head 1 switched off:")
print("head 2, last position looks at:", {f"{i}:{w}": round(float(p), 2) for i, (w, p) in enumerate(zip(words, pat2[-1]))})
print("prediction:", vocab[logits.argmax()], f"(dog {logits[2]:.2f}, cat {logits[3]:.2f})")
```

Output:

```
head 1, each position looks at: ['<bos>', '<bos>', 'the', 'dog', 'sat', 'on']
head 2, last position looks at: {'0:<bos>': 0.0, '1:the': 0.0, '2:dog': 1.0, '3:sat': 0.0, '4:on': 0.0, '5:the': 0.0}
prediction after '... on the': dog

contribution to the final logits     dog    cat
  embedding (direct path)            0.00   2.00
  head 1 (previous token)            0.00   0.00
  head 2 (induction)                 5.00   0.00
  sum of the three rows              5.00   2.00
  actual logits of the model         5.00   2.00

with head 1 switched off:
head 2, last position looks at: {'0:<bos>': 1.0, '1:the': 0.0, '2:dog': 0.0, '3:sat': 0.0, '4:on': 0.0, '5:the': 0.0}
prediction: cat (dog 0.00, cat 2.00)
```

Walking through it:

1. **Regions of the stream.** `TOK` holds the token's identity, `POS` its position, `PREV` a note of the previous token, and `OUT` the prediction. The embedding fills in `TOK` and `POS`. The other two start empty.
2. **`head`.** One line computes the QK scores for every (destination, source) pair, the mask stops positions looking ahead, and the last line moves information through the OV matrix. Where to look and what to move are two separate matrices.
3. **Head 1, the previous-token head.** Its QK circuit reads only `POS` and prefers the position one step back. Its OV circuit reads `TOK` and writes to `PREV`. The first output line confirms that each position looks at the one before it.
4. **Head 2, the induction head.** Its query reads the current token from `TOK`. Its key reads `PREV`, which only exists because head 1 wrote it. This is K-composition. The final "the" finds the position whose previous token was "the", which is "dog", and puts all its attention there.
5. **The fallback.** When nothing matches, head 2 rests on `<bos>`, and its OV circuit writes nothing for that token. The framework paper describes the same behaviour in its trained models.
6. **The stream is a sum.** `final = embed + out1 + out2`. Because the unembedding is linear, the logits split into three rows that add up exactly to the model's logits (5.00 and 2.00).
7. **Reading the attribution table.** The direct path votes for "cat" (the bigram habit, 2.00). Head 2 votes for "dog" (5.00). Evidence from the context wins, so the model predicts "dog".
8. **The blind spot.** Head 1's row is all zeros: it writes nothing to `OUT`. Yet switching it off breaks the model. Head 2 can no longer find a match, falls back to `<bos>`, and the prediction reverts to "cat". Head 1 matters entirely through head 2.

The last step is the general lesson. Direct attribution finds the components that write the answer. Finding the components that set them up needs an intervention, which is the subject of [probing, patching and steering](probing-patching-and-steering.md).

## Circuits found in trained models

A handful of circuits have been worked out in real, trained models. Each is narrow, and the papers are careful about what was left unexplained.

### Induction heads

- **Where:** first described in small attention-only models in the framework paper, then studied in depth by [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
- **Mechanism:** as in the code above. The framework paper describes the minimal version as using "K-composition with a previous token head to shift the key vector forward one token".
- **Reach:** [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) reports that they occur in every model above one layer that has been examined, "up to at least 13 billion parameters".
- **Caveat:** real ones are messier than the toy. A correction to the framework paper notes that two of its induction heads also rely on a head attending to the last several tokens, not just the previous one.

### Indirect object identification (IOI)

[Wang et al. (2022)](https://arxiv.org/abs/2211.00593) studied how GPT-2 small completes sentences such as "When Mary and John went to the store, John gave a drink to" with "Mary".

The algorithm they propose has three steps:

1. Identify all the names in the sentence.
2. Remove the names that are duplicated (John).
3. Output the remaining name (Mary).

The circuit that implements it:

| Head class | Job |
|---|---|
| Duplicate token and induction heads | Detect that "John" has appeared twice |
| S-inhibition heads | Tell the name movers not to attend to the repeated name |
| Name mover heads | Attend to the remaining name and copy it to the output |
| Negative name mover heads | Write in the opposite direction, lowering confidence |
| Backup name mover heads | Take over if the name movers are knocked out |

![Diagram: the IOI circuit in GPT-2 small, with layers 0 to 11 running upwards. Previous-token heads feed induction heads. Induction and duplicate-token heads tell the S-inhibition heads that John is repeated, and those tell the name movers to skip John. The name movers push for Mary, the negative heads push against her, and the backup heads are dashed](../../visuals/diagrams/theory/06-interpretability/ioi-circuit.svg)

Diagram: the head classes in the table, with each head at its own layer. Follow the message (yellow) upwards: John is repeated, so skip John. The name movers then copy out the name that is left. The previous-token heads, which the table leaves out, only feed the induction heads. The wording of the messages is mine, the MLPs are left out, and the order from left to right means nothing. Source: [attention_head_roles_diagrams.py](../../visuals/src/theory/06-interpretability/attention_head_roles_diagrams.py).

The numbers, from the paper:

- 26 attention heads in 7 classes. That is 1.1% of all (head, token position) pairs.
- The circuit alone achieves 87% of the full model's performance on the paper's faithfulness measure.
- When the main name movers were removed, the logit difference dropped by only 5%, because backup heads compensated.

The authors list what remains open. A greedy search found sets of heads whose removal made the circuit and the full model disagree by up to 3.09 in logit difference (87% of the original). The role of the MLPs and layer norms was not explained. And when the indirect object appeared an extra time, the model preferred the wrong name 23.4% of the time, against 0.7% on the standard task.

### Greater-than

[Hanna et al. (2023)](https://arxiv.org/abs/2305.00586) studied GPT-2 small on prompts such as "The war lasted from the year 1732 to the year 17", where valid completions are years above 32.

- They identify a circuit and explain each component's role.
- The final MLP blocks "boost the probability of end years greater than the start year".
- The same circuit activates on related tasks, which the authors read as a general mechanism, not a memorised one.
- This is a case where MLPs, not only attention heads, do the central computation.

### Modular addition and grokking

[Nanda et al. (2023)](https://arxiv.org/abs/2301.05217) fully reverse-engineered small transformers trained to add two numbers modulo a prime.

- The learned algorithm "uses discrete Fourier transforms and trigonometric identities to convert addition to rotation about a circle". No one designed it. Training found it.
- The task shows **grokking**: the model first memorises the training set, and only much later generalises.
- Knowing the algorithm let the authors define progress measures and split training into three phases: memorisation, circuit formation and cleanup.
- Their conclusion is that grokking is not sudden. It "arises from the gradual amplification of structured mechanisms encoded in the weights, followed by the later removal of memorizing components".

### Factual recall

[Geva et al. (2023)](https://arxiv.org/abs/2304.14767) traced how a model answers a prompt made of a subject and a relation, such as "The capital of France is" (my example), with the right attribute. They describe three steps:

1. Early MLP blocks enrich the representation at the last subject token with many attributes of that subject.
2. Information about the relation propagates to the final position.
3. The final position "queries" the enriched subject, and attention heads extract the one attribute that the relation asks for.

This links to an older result on what MLP blocks do. [Geva et al. (2021)](https://arxiv.org/abs/2012.14913) describe feed-forward layers as key-value memories: each key matches a textual pattern, and each value pushes probability towards tokens likely to follow it. See [Feed-forward and activations](../02-architecture/feed-forward-and-activations.md).

## What happens at which depth

Circuits are specific to a task. There is also a coarser, model-wide picture.

**Layers refine, they do not restart.** [Jastrzębski et al. (2018)](https://arxiv.org/abs/1710.04773) argued that residual networks do representation learning in the first few layers and iterative refinement of features in the later ones. The [tuned lens paper (Belrose et al., 2023)](https://arxiv.org/abs/2303.08112) analyses transformers from the same angle, looking at how predictions are refined layer by layer.

**Middle layers are surprisingly interchangeable.** [Lad et al. (2024)](https://arxiv.org/abs/2406.19384) deleted and swapped adjacent layers at inference time:

- Models kept 72–95% of their original top-1 prediction accuracy with no fine-tuning.
- Damage was not uniform. Interventions on the early and final layers hurt most, and the models were "remarkably robust to dropping middle layers".

From this they hypothesise four stages of inference:

| Stage | What happens |
|---|---|
| 1. Detokenisation | Local context is integrated, lifting raw token embeddings into higher-level representations |
| 2. Feature engineering | Task-specific and entity-specific features are refined step by step |
| 3. Prediction ensembling | Hidden states are aggregated into plausible next-token predictions |
| 4. Residual sharpening | Irrelevant features are suppressed to finalise the output distribution |

The authors present this as a hypothesis. The robustness result itself fits the path view from earlier: if the output is a sum over many paths, removing one block removes some paths and leaves the rest.

## Finding circuits automatically

The circuits above took months of manual work each. [Conmy et al. (2023)](https://arxiv.org/abs/2304.14997) describe the usual workflow and automate one step of it.

The workflow:

1. Choose a dataset and a metric that elicit the behaviour.
2. Use activation patching to find which units are involved.
3. Vary the dataset, metric and units to work out what each one does.

Their algorithm, **ACDC** (Automatic Circuit DisCovery), automates step 2:

- Treat the model as a graph. Nodes are components and edges are the connections between them through the stream.
- Work backwards from the output. For each edge, replace what flows along it with activations from a corrupted input.
- If the metric barely changes, delete the edge. What survives is the circuit.

On the greater-than task it "rediscovered 5/5 of the component types" from the manual analysis, selecting 68 of the 32,000 edges in GPT-2 small.

Two newer directions sit outside this note's scope:

- The [2026 survey by Barez et al.](https://arxiv.org/abs/2611.08438) separates **capability circuits** (components sufficient for a behaviour across a whole dataset, as above) from **query-level circuits** (how features interact to produce the answer to one particular input). The second kind is usually built from sparse features, not from heads and MLP blocks.
- That feature-level approach depends on the dictionary-learning tools in [superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md).

## Limits and open problems

### The score depends on how you ablate

A circuit is judged by removing everything outside it and checking that the behaviour survives. "Removing" hides several choices: set activations to zero, to their average, or to values from a different input?

[Miller et al. (2024)](https://arxiv.org/abs/2407.08734) tested how much these choices matter. They found that existing methods are "highly sensitive to seemingly insignificant changes in the ablation methodology", and conclude that published faithfulness scores "reflect both the methodological choices of researchers as well as the actual components of the circuit".

### Backups hide importance

The IOI backup heads show that a model can compensate when a component is removed. Knocking a component out and seeing little change therefore does not prove it was unimportant. The patching note returns to this.

### The tasks are hand-picked

- Every worked circuit above is a narrow task with a clear right answer, and most are in GPT-2 small or smaller.
- [Nanda's glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) says of IOI that it "is a cherry-picked task", and that he expects others to be notably harder.
- The framework paper says of its own approach that "we can probably only understand a small portion of large language models this way".

### Components are the wrong unit

Heads and neurons are convenient because the architecture hands them over. They are not guaranteed to be the units the model computes with.

- A single neuron often responds to several unrelated things (polysemanticity). Zoom In gives the arithmetic: a neuron with five meanings connected to another with five meanings is effectively 25 connections that cannot be considered individually.
- [Mueller et al. (2024)](https://arxiv.org/abs/2408.01416) organise the whole field by this choice of unit, and observe that the basic causal units "are often not explicitly defined".

The next note covers the main attempt to find better units.

### Explanation is not control

The [2026 survey](https://arxiv.org/abs/2611.08438) cautions that mechanistic explanations "may be incomplete or non-causal, difficult to scale to large models or complex behaviours, and sensitive to modelling assumptions". It adds that validating a mechanism "does not automatically mean we can reliably control the corresponding behaviour".

[Open Problems in Mechanistic Interpretability (Sharkey et al., 2025)](https://arxiv.org/abs/2501.16496) makes the same point at the level of the field: methods need "both conceptual and practical improvements" before many of the hoped-for benefits can be realised.

## Summary of trade-offs

| Tool | What it gives | What it misses |
|---|---|---|
| Residual stream decomposition | An exact split of the final vector into per-component writes | Says nothing about what each write means |
| Direct logit attribution | Each component's direct push on each token, in one pass | Indirect effects through later components; needs the final normalisation frozen |
| Logit lens | A running prediction at each depth | Often brittle; the tuned lens was built to fix this |
| QK and OV analysis | Where a head looks and what it moves, from weights alone | Hard to read once inputs are no longer clean token embeddings |
| Manual circuit analysis | A human-readable algorithm for one task | Months of work; narrow tasks; small models |
| Automated circuit discovery | The same search at scale | Inherits the sensitivity to ablation choices |

## Common confusions

- **"The residual stream is a layer."** It is not a component. It is the running sum that components read and write.
- **"Each dimension of the stream means something."** The stream has no privileged basis. Meaning lives in directions, which need not align with the axes.
- **"A circuit is a fixed part of the model, like a module."** A circuit is defined relative to a task, a dataset and an ablation method. The same head can take part in several circuits.
- **"Zero direct attribution means the component is irrelevant."** The toy above shows a head with zero direct effect that the behaviour cannot work without.
- **"Removing a component and seeing no change means it was unused."** Backup mechanisms can compensate.
- **"Finding a circuit means the model is understood."** The best-studied circuit, IOI, covers one sentence template in a 12-layer model, and its authors list several things it does not explain.
- **"Induction heads explain in-context learning."** They explain literal and near-literal copying. The evidence that they drive in-context learning in large models is mainly correlational, as the ICL note records.

## Related concepts

- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md): why residual connections exist, and the read-and-write view in brief.
- [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md): the logit lens and the tuned lens.
- [Self-attention](../02-architecture/self-attention.md): queries, keys, values and heads, which this note regroups into QK and OV circuits.
- [Feed-forward and activations](../02-architecture/feed-forward-and-activations.md): the MLP blocks that most circuit work has found hardest to analyse.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): what induction heads do and why they matter for few-shot prompts.
- [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md): why neurons are a poor unit of analysis, and the search for better ones.
- [Probing, patching and steering](probing-patching-and-steering.md): the interventions used to test whether a proposed circuit is real.
- [Attention head roles](attention-head-roles.md): a catalogue of the named heads, and how each role was established.
- [Attribution graphs](attribution-graphs.md): circuits traced through features instead of heads and layers.

## Sources

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Elhage et al., 2021)
- [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) (Olah et al., 2020)
- [A Comprehensive Mechanistic Interpretability Explainer & Glossary](https://www.neelnanda.io/mechanistic-interpretability/glossary) (Nanda, read December 2026)
- [Residual Networks Behave Like Ensembles of Relatively Shallow Networks](https://arxiv.org/abs/1605.06431) (Veit, Wilber and Belongie, 2016)
- [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Olsson et al., 2022)
- [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593) (Wang et al., 2022)
- [How does GPT-2 compute greater-than?](https://arxiv.org/abs/2305.00586) (Hanna, Liu and Variengien, 2023)
- [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (Nanda et al., 2023)
- [Dissecting Recall of Factual Associations in Auto-Regressive Language Models](https://arxiv.org/abs/2304.14767) (Geva et al., 2023)
- [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913) (Geva et al., 2021)
- [Residual Connections Encourage Iterative Inference](https://arxiv.org/abs/1710.04773) (Jastrzębski et al., 2018)
- [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023)
- [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384) (Lad, Gurnee and Tegmark, 2024)
- [Towards Automated Circuit Discovery for Mechanistic Interpretability](https://arxiv.org/abs/2304.14997) (Conmy et al., 2023)
- [Transformer Circuit Faithfulness Metrics are not Robust](https://arxiv.org/abs/2407.08734) (Miller, Chughtai and Saunders, 2024)
- [The Quest for the Right Mediator](https://arxiv.org/abs/2408.01416) (Mueller et al., 2024)
- [Mechanistic Interpretability for AI Safety: A Review](https://arxiv.org/abs/2404.14082) (Bereska and Gavves, 2024)
- [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) (Sharkey et al., 2025)
- [Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety](https://arxiv.org/abs/2611.08438) (Barez et al., 2026)
