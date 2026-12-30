# Attribution graphs

## In one sentence

An attribution graph is a diagram, built for one prompt and one output token, whose nodes are interpretable features and whose edges say how much each feature pushed on the next, so that the route from the input words to the answer can be read step by step.

## Why it matters

- It is the most complete attempt so far to show the intermediate steps of a large model's computation in terms a person can read: "Dallas" activates "Texas", which together with "capital" activates "say Austin".
- It joins up the earlier notes in this folder. [Sparse dictionaries](superposition-and-sparse-autoencoders.md) supply the nodes, the [residual stream](residual-stream-and-circuits.md) view supplies the paths, and [patching and steering](probing-patching-and-steering.md) supply the tests.
- The headline findings about models "planning ahead" or reasoning in two hops, widely reported in 2025, come from this method. Knowing how the graphs are made is the only way to judge those claims.
- Its limits are unusually well documented by its own authors, which makes it a good case study in what interpretability can and cannot currently deliver.

## Where this note fits

| Note | Unit of analysis | Scope |
|---|---|---|
| [Residual stream and circuits](residual-stream-and-circuits.md) | Heads and MLP layers | A task, across many prompts |
| [Attention head roles](attention-head-roles.md) | Individual heads | A task, across many prompts |
| [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md) | Features in one layer | The whole dataset |
| This note | Features in every layer, wired together | One prompt, one output token |

The method was introduced by Anthropic in two companion papers in March 2025: a methods paper, [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al.), and a results paper, [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) (Lindsey et al.). Most of this note follows those two.

## The problem it solves

The circuits in earlier notes were found in terms of heads and MLP layers. That leaves two gaps.

- **MLPs are opaque.** A circuit diagram can say "MLP 9 matters" without saying what it computes. Its neurons are polysemantic, and a feature found by a sparse autoencoder is, in the words of [Dunefsky et al. (2024)](https://arxiv.org/abs/2406.11944), typically a linear combination "of extremely many neurons, each with its own nonlinearity to account for".
- **Features found by an autoencoder are not connected to each other.** A sparse autoencoder describes what is present at one layer. Between a feature at layer 5 and a feature at layer 9 sit four MLPs' worth of non-linear computation, so there is no simple "weight" from one to the other.

Attribution graphs close both gaps by swapping the MLPs for something sparse and interpretable, and then arranging matters so that every feature-to-feature connection is linear.

## The recipe in five steps

1. Train a **replacement model** in which the MLP layers are replaced by sparse, labelled features.
2. For one prompt, **freeze** the remaining non-linear parts and patch in the leftover error, so the replacement reproduces the real model exactly on that prompt.
3. Compute an **edge** between every pair of active nodes: how much the source contributed to the target.
4. **Prune** the graph to the part that matters for the chosen output, then label and group the survivors.
5. **Test** what the graph suggests by intervening on the real model.

The sections below take these one at a time.

## Step 1: a replacement model

### From autoencoder to transcoder

| Dictionary | Reads | Is trained to reproduce | Used for |
|---|---|---|---|
| Sparse autoencoder (SAE) | Activations at one point | The same activations | Describing what is represented |
| Transcoder | The input to an MLP layer | The output of that MLP layer | Standing in for the MLP |
| Cross-layer transcoder (CLT) | The residual stream at one layer | The outputs of that MLP and all later ones | Standing in for all MLPs at once |

- A transcoder has the same shape as an SAE (a wide, sparse hidden layer) but a different job. Dunefsky et al. describe it as approximating "a densely activating MLP layer with a wider, sparsely-activating MLP layer".
- Because a transcoder is a drop-in substitute for the MLP, its features have both an input side (what makes them fire) and an output side (what they write). That is what allows them to be wired together.
- [Paulo, Shabalin and Belrose (2025)](https://arxiv.org/abs/2501.18823) compared the two kinds of dictionary on the same model and data and found "that transcoder features are significantly more interpretable".

### Why cross-layer

In a cross-layer transcoder, the methods paper explains, "each feature reads from the residual stream at one layer and contributes to the outputs of all subsequent MLP layers".

![Diagram: the same three-layer model drawn three times. A sparse autoencoder reads one point of the residual stream and rebuilds that point. A transcoder reads the input of one MLP and reproduces its output. A cross-layer transcoder reads at layer 1 and reproduces parts of the outputs of the MLPs in layers 1, 2 and 3](../../visuals/diagrams/theory/06-interpretability/replacement-layers.svg)

Diagram: the three dictionaries side by side. All of them turn what they read into sparse features, and they differ in what those features must reproduce (yellow). Only the features that read at one place are drawn. A full cross-layer transcoder has a set at every layer, and each MLP's output is rebuilt from all the sets at or below it. Attention is left out. Source: [attribution_graphs_diagrams.py](../../visuals/src/theory/06-interpretability/attribution_graphs_diagrams.py).

The motive is shorter paths. A real model often carries one idea through many layers, each layer re-amplifying it. With one transcoder per layer, that shows up as a long chain of near-identical features. A cross-layer feature can do the whole chain in one step.

| Replacement model (10M features) | Average path length | Completeness score | Replacement score |
|---|---|---|---|
| Cross-layer transcoder | 2.3 | 0.80 | 0.61 |
| Per-layer transcoders | 3.7 | 0.78 | 0.37 |

(Figures from the methods paper. Each is for a single example prompt, and the path lengths come from a different prompt than the scores. The two scores are explained under "How good is the replacement?" below.)

The paper is candid about the cost: "the CLT has a different causal structure than the underlying model, which increases the risk that the replacement model's mechanisms diverge from the underlying model's."

### Scale

- The authors trained CLTs on a small 18-layer research model and on Claude 3.5 Haiku. Sizes "ranged from 300K to 10M features (for 18L) and from 300K to 30M features (for Haiku)".
- The **replacement model** is the original model with CLT features substituted for the MLP neurons. Attention layers are kept as they are.

## Step 2: making one prompt linear

The replacement model is imperfect, and its errors compound from layer to layer. So for each prompt under study, the authors build a **local replacement model** with three changes:

1. The CLT stands in for the MLP layers.
2. The attention patterns and the normalisation denominators are fixed to the values they took when the real model ran on this prompt.
3. An **error adjustment** is added at every (token position, layer) pair, equal to the difference between the true MLP output and the CLT's output.

Two consequences follow.

- **It is exact on this prompt.** After these changes, "all of the error-corrected replacement model's activations and logit outputs exactly match those of the underlying model".
- **It is linear between features.** The only non-linearities left are the features' own on/off thresholds. With attention and normalisation frozen, the effect of one feature's activation on a later feature's input is a plain weighted sum.

![Diagram: three columns of three layers. The real model has attention and MLPs. In the second column the MLPs are replaced by features, an error beside the stream widens after each layer, and the output is different. In the third the attention is fixed, an error node is added after every set of features, and the output is identical](../../visuals/diagrams/theory/06-interpretability/local-replacement-model.svg)

Diagram: how the stand-in is made exact for one prompt. Without help its error (red, not to scale) builds up from layer to layer. Adding back what each layer missed (yellow) keeps the stream on the real model's values. The same is done at every token position. The fixed normalisation and the features' writes to later layers are left out. Source: [attribution_graphs_diagrams.py](../../visuals/src/theory/06-interpretability/attribution_graphs_diagrams.py).

Freezing the attention pattern is the same trick as in [Residual stream and circuits](residual-stream-and-circuits.md), where it made an attention-only model linear. Here it is extended to a model with MLPs.

The paper's own analogy is "a Taylor approximation of a function": the local model agrees with the real one at this prompt and drifts away as the input changes. Exact agreement on outputs "does not guarantee that the local replacement model and underlying model use the same mechanisms".

## Step 3: nodes and edges

### Four kinds of node

| Node | What it is | Role in the graph |
|---|---|---|
| Output node | A candidate next token | Where tracing starts. Enough tokens to cover 95% of the probability, up to 10 |
| Feature node | One CLT feature active at one token position | The intermediate steps |
| Embedding node | The embedding of one prompt token | The inputs |
| Error node | The part of an MLP's output the CLT failed to reproduce | Inputs with no explanation |

A feature that is active at three token positions appears as three nodes. A feature that is not active on this prompt does not appear at all.

### Edge weights

The weight of the edge from a source node $s$ to a target node $t$ is

$$A_{s \to t} = a_s \, w_{s \to t}$$

- $a_s$ is how strongly the source is active on this prompt.
- $w_{s \to t}$ is the **virtual weight**: how much one unit of the source changes the target's input, summed over every linear route between them (straight along the residual stream, or carried across positions by attention heads with their patterns frozen).

"Virtual" because, as the paper puts it, these weights "are not instantiated in the underlying model". No single matrix in the network holds them. They are computed by a backward pass with gradients stopped at every non-linearity.

Because everything is linear, the bookkeeping is exact: a feature's input equals the sum of its incoming edges. This is the property that makes the graph an accounting of the output and not just a heat map.

## Step 4: pruning, labelling, grouping

A raw graph is far too large to read. Three reductions make it usable.

- **Pruning.** Nodes and edges that carry little influence to the output are dropped. The paper reports that it can "generally reduce the number of nodes by an order of magnitude while reducing completeness by only 20%". For one example prompt:

| Pruning threshold | Completeness score | Nodes |
|---|---|---|
| 0.95 | 0.87 | 236 |
| 0.9 | 0.83 | 137 |
| 0.8 (default) | 0.70 | 55 |
| 0.7 | 0.58 | 27 |

- **Labelling.** Each surviving feature is given a name by looking at the text that activates it most and the tokens it promotes, as in [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md).
- **Supernodes.** Several features often play the same part on a given prompt (for instance, several features that all relate to Texas). These are grouped by hand into one box. The authors call this a "not-very-principled abstraction", and note that no automated grouping method they tried was adequate.

Even then the result is not small. After pruning, on fairly short prompts, "the graphs typically contain hundreds of features and thousands of edges". The neat diagrams in the papers are a further, hand-drawn simplification.

## Step 5: testing with interventions

The graph describes the replacement model. The claim of interest is about the real model. So the papers treat a graph as a source of hypotheses that "must be validated with perturbation experiments".

- A typical hypothesis is a small piece of the graph: "Feature A activates Feature B, which increases the likelihood of Token X".
- The test is to change feature A in the real model's forward pass (switch it off, flip its sign, or swap in a different feature) and check that B and the output move as predicted.
- As an aggregate check, the authors compared the influence between pairs of features in the graph with the measured effect of ablating the upstream one. They report "a Spearman correlation of 0.72".

## Worked example

The script below is a toy replacement model for the papers' introductory example, the prompt "Fact: the capital of the state containing Dallas is". It is hand-wired, with one node per concept. A real graph has no attention-free shortcut like this, and its nodes are learned features, but the arithmetic of building and reading the graph is the same.

```python
import numpy as np

# A tiny "replacement model": every node is a labelled feature, and later nodes read earlier ones.
nodes = ["tok:capital", "tok:Dallas", "tok:Oakland",                    # input tokens (1 if in the prompt)
         "Texas", "California", "say a capital",                        # layer 1 features
         "say Austin", "say Sacramento",                                # layer 2 features
         "logit:Austin", "logit:Sacramento", "logit:Texas"]             # outputs
ix = {n: i for i, n in enumerate(nodes)}
n_in, n_out = 3, 3
W, b = np.zeros((len(nodes), len(nodes))), np.zeros(len(nodes))         # W[target, source]
for target, source, w in [
        ("Texas", "tok:Dallas", 1.0), ("California", "tok:Oakland", 1.0), ("say a capital", "tok:capital", 1.0),
        ("say Austin", "Texas", 1.0), ("say Austin", "say a capital", 1.0),
        ("say Sacramento", "California", 1.0), ("say Sacramento", "say a capital", 1.0),
        ("logit:Austin", "say Austin", 4.0), ("logit:Austin", "Texas", 1.0),          # the second is a shortcut
        ("logit:Sacramento", "say Sacramento", 4.0), ("logit:Sacramento", "California", 1.0),
        ("logit:Texas", "Texas", 3.0), ("logit:Texas", "say a capital", -2.0)]:
    W[ix[target], ix[source]] = w
b[ix["say Austin"]] = b[ix["say Sacramento"]] = -1.0                    # needs both inputs to switch on

def run(prompt, clamp=None):
    a = np.zeros(len(nodes))
    pre = np.zeros(len(nodes))
    for i, n in enumerate(nodes):                                       # nodes are listed in order of depth
        if i < n_in:
            a[i] = float(n[4:] in prompt)
        else:
            pre[i] = W[i] @ a + b[i]
            a[i] = pre[i] if i >= len(nodes) - n_out else max(pre[i], 0.0)   # ReLU on features, none on logits
        if clamp and n in clamp:
            a[i] = clamp[n]                                             # an intervention: overwrite the feature
    return a, pre

def show(a):
    return "   ".join(f"{n[6:]} {v:4.0f}" for n, v in zip(nodes[-n_out:], a[-n_out:]))

prompt = ["capital", "Dallas"]                 # stands for "the capital of the state containing Dallas is"
a, pre = run(prompt)
A = W * a[None, :]                             # edge s -> t carries (activation of s) x (weight from s to t)

target = ix["logit:Austin"]
gate = (a > 0).astype(float); gate[-n_out:] = 1.0     # freeze each ReLU as it was on this prompt
grad = np.zeros(len(nodes)); grad[target] = 1.0
from_bias = 0.0
for i in reversed(range(len(nodes))):                 # backward pass through the frozen, now linear, network
    from_bias += grad[i] * gate[i] * b[i]
    grad += grad[i] * gate[i] * W[i]
influence = a * grad                                  # all paths from a node to the target, summed

print("active nodes:", ", ".join(n for n, v in zip(nodes, a) if v > 0))
print("check: incoming edges + bias = pre-activation for 'say Austin':",
      f"{A[ix['say Austin']].sum():.0f} + {b[ix['say Austin']]:.0f} = {pre[ix['say Austin']]:.0f}")

print("\nattribution graph for logit:Austin (edges with |weight| >= 0.5 on paths to the target)")
keep = [i for i in range(len(nodes)) if abs(influence[i]) >= 0.5 or i == target]
for t in keep:
    for s in keep:
        if abs(A[t, s]) >= 0.5:
            print(f"  {nodes[s]:<14} -> {nodes[t]:<14} {A[t, s]:5.1f}")
print("total influence on logit:Austin:", ", ".join(f"{nodes[i]} {influence[i]:.0f}" for i in keep if i != target))
print(f"check: inputs {influence[:n_in].sum():.0f} + biases {from_bias:.0f} = logit {a[target]:.0f}")

print("\ninterventions on the model itself      output logits")
print(f"  none                                 {show(a)}")
print(f"  'Texas' off                          {show(run(prompt, {'Texas': 0.0})[0])}")
print(f"  'Texas' off, 'California' on         {show(run(prompt, {'Texas': 0.0, 'California': 1.0})[0])}")
print(f"  'say a capital' off                  {show(run(prompt, {'say a capital': 0.0})[0])}")
```

Output:

```
active nodes: tok:capital, tok:Dallas, Texas, say a capital, say Austin, logit:Austin, logit:Texas
check: incoming edges + bias = pre-activation for 'say Austin': 2 + -1 = 1

attribution graph for logit:Austin (edges with |weight| >= 0.5 on paths to the target)
  tok:Dallas     -> Texas            1.0
  tok:capital    -> say a capital    1.0
  Texas          -> say Austin       1.0
  say a capital  -> say Austin       1.0
  Texas          -> logit:Austin     1.0
  say Austin     -> logit:Austin     4.0
total influence on logit:Austin: tok:capital 4, tok:Dallas 5, Texas 5, say a capital 4, say Austin 4
check: inputs 9 + biases -4 = logit 5

interventions on the model itself      output logits
  none                                 Austin    5   Sacramento    0   Texas    1
  'Texas' off                          Austin    0   Sacramento    0   Texas   -2
  'Texas' off, 'California' on         Austin    0   Sacramento    5   Texas   -2
  'say a capital' off                  Austin    1   Sacramento    0   Texas    3
```

Walking through it:

1. **The network.** `nodes` lists eleven labelled units in order of depth: three input tokens, three layer-1 features, two layer-2 features and three output logits. `W[target, source]` holds the weights. The "say Austin" feature has a bias of −1, so it needs both "Texas" and "say a capital" to switch on. There is also a direct shortcut from "Texas" to the Austin logit.
2. **`run`.** A forward pass. Features use a ReLU, logits do not. The optional `clamp` overwrites a feature's activation, which is how interventions are done.
3. **Edges.** `A = W * a[None, :]` multiplies every weight by its source's activation. That one line is the formula $A_{s \to t} = a_s w_{s \to t}$.
4. **The first check.** The edges into "say Austin" sum to 2, and with the bias of −1 that gives its pre-activation of 1. The graph accounts for the feature's input exactly.
5. **Freezing the gates.** `gate` records which ReLUs were open on this prompt. With the gates fixed, the network is linear, and the backward loop accumulates, for each node, the total effect of that node on the Austin logit over all paths. Multiplying by the activation gives `influence`.
6. **Pruning.** Only nodes whose influence on the target is at least 0.5 are kept. "California", "say Sacramento" and "tok:Oakland" are inactive, so they never appear. The "Texas" logit is active but is not on a path to the target.
7. **Reading the graph.** Two routes reach the Austin logit. The two-step route goes Dallas → Texas → say Austin → Austin, with "capital" → "say a capital" joining at the middle. The shortcut goes Texas → Austin directly. The first carries 4 of the 5 logits and the second carries 1.
8. **The second check.** Influence from the inputs (9) plus the bias terms (−4) equals the logit (5). Nothing is unaccounted for, because this toy has no error nodes.
9. **Interventions.** These run the model itself, not the graph.
   - Switching "Texas" off removes all 5 logits from Austin, as the graph's influence figure of 5 predicted.
   - Switching "Texas" off and "California" on makes Sacramento the answer. The graph could not have predicted this: California was inactive, so it is not in the graph.
   - Switching "say a capital" off makes the model answer "Texas". The graph for the Austin logit shows only that Austin loses 4. That "say a capital" was also holding the Texas logit down is an inhibitory edge into a different output, visible only if that output is traced too.

The second intervention mirrors one in the biology paper. There, the authors swap "Texas" for "California" by "inhibiting the activations of the Texas cluster and activating the California features identified from the 'Oakland' prompt", and "the model outputs 'Sacramento'".

![Animation: the toy graph for the Austin answer, then the Texas feature switched off so the logit falls to 0, and California switched on so Sacramento rises to 5](../../visuals/gifs/theory/06-interpretability/attribution-graph-intervention.gif)

Animation: the toy graph and its first two interventions. Two routes reach the Austin logit: one through "say Austin" carrying 4, and a shortcut from "Texas" carrying 1. Switching "Texas" off leaves "say Austin" with one of the two inputs it needs, and the logit falls from 5 to 0. Switching "California" on as well turns "say Sacramento" on, and Sacramento rises to 5. "California" and "say Sacramento" appear only at that point, because they are inactive on this prompt and so are not in the graph. The "Texas" logit and the third intervention are left out of the drawing. Source: [attribution_graphs.py](../../visuals/src/theory/06-interpretability/attribution_graphs.py).

## What the graphs have shown

The biology paper applies the method to Claude 3.5 Haiku. A selection of its case studies:

| Case | What the graph suggested | How it was tested |
|---|---|---|
| Two-hop reasoning | For the Dallas prompt, an intermediate "Texas" step is used, and it "coexists alongside 'shortcut' reasoning" | Swapping in other states, provinces and countries changes the capital that is output |
| Planning in poems | Before writing a rhyming line, candidate end words (such as "rabbit") are active on the newline token | Steering those features changes the final word, and only has an effect at the newline token |
| Entity recognition | "Default" circuits decline to answer; features for known entities inhibit them | Some hallucinations are traced to a "misfire" of this inhibition |
| Chain-of-thought faithfulness | Cases where the model performs the steps it states are distinguished from cases where it works backwards from a suggested answer | Graphs for the different cases compared |
| Refusals | A general "harmful requests" feature, built up during fine-tuning from more specific ones | Evidence from graphs and interventions |

The authors frame these carefully.

- They are "existence proofs", which the paper glosses as "concrete evidence that specific mechanisms operate in certain contexts". The paper adds that the cases chosen are "undoubtedly a biased sample shaped by the limitations of our tools".
- The method worked on a minority of prompts: the graphs gave "satisfying insight for about a quarter of the prompts we've tried".
- Even in the successes, "the discoveries we highlight here only capture a small fraction of the mechanisms of the model".

## How good is the replacement?

Four numbers from the methods paper give a sense of the gap between the replacement and the real model.

| Measure | Result |
|---|---|
| Replacement model's top prediction matches the real model's | About 50% of cases |
| Normalised reconstruction error, largest 18-layer CLT (10M features) | About 11.5%, with 88 features active per token on average |
| Normalised reconstruction error, largest Haiku CLT (30M features) | 21.7%, with 235 features active per token on average |
| Replacement score on an example prompt (10M CLT) | 0.61 |

Two scores are used to rate individual graphs:

- **Completeness score:** of the inputs to the important nodes, the fraction that comes from features or embeddings and not from error nodes. It gives partial credit.
- **Replacement score:** of the end-to-end paths from input to output, the fraction that runs through features all the way and never touches an error node. In the paper's words, it "rewards complete explanations".

A replacement score of 0.61 means that on that prompt, weighted by strength, about four in ten complete paths pass through something unexplained. (My arithmetic.)

## Limits

The methods paper has a long limitations section. The main entries, with the later ones added by follow-up work:

### Attention is taken as given

The graph says what was moved once a head attended somewhere. It does not say why the head attended there, because attention patterns are frozen inputs.

- For an induction prompt ("…Aunt Sally. …Aunt" → "Sally") the graph "would simply tell us that the model predicted 'Sally', because there was a token 'Sally' earlier in the context". The authors say this "might even be seen as a kind of regression" compared with the head-level analysis in [Attention head roles](attention-head-roles.md).
- For a multiple-choice question, the graph shows the model answered "B" because of a feature for the correct option, and "'skips over' the interesting part of the computation, which is how the model knew that 1945 was the correct answer".
- In cases like these the authors say the limitation "renders our attribution graphs essentially useless".

A follow-up in July 2025, [Tracing Attention Computation Through Feature Interactions](https://transformer-circuits.pub/2025/attention-qk/index.html) (Kamath et al.), addresses this.

- It adds "QK attributions", which describe a head's attention score as a product of features at the query position and features at the key position.
- For the induction case, it finds query-side "X" features interacting with key-side "preceded by X" features.
- The authors note one remaining gap: explaining why a head attended to one position can require understanding "why it didn't attend to other positions".

### Error nodes and dark matter

- Error nodes "provide input to other nodes but receive no input themselves" and "are not interpretable".
- Sometimes they dominate. The paper gives an obfuscated jailbreak prompt for which "error nodes completely obscure what the model is doing".

### Inactive features

Only active features appear. Yet a model's behaviour often depends on something being held off. In the hallucination case, explaining a wrong answer means explaining why the "can't answer" features did not fire. "By default, our attribution graphs do not allow us to answer such questions". The toy example's California swap shows the same blind spot.

### One prompt at a time

- A graph explains one output on one prompt. The [Circuits Research Landscape](https://www.neuronpedia.org/graph/info) report of August 2025 calls graphs "'execution traces' rather than general algorithms": they "can show how the model computes 57 + 39, but not (directly) how it computes x + y".
- The alternative is to study the virtual weights directly, without a prompt. The methods paper finds these "global weights" are "often less interpretable than attribution graphs due to weight interference": large weights between features that never fire together.

### Features at the wrong grain

- Feature splitting and absorption (see [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md)) carry over. The authors looked for a general "say 'during'" feature across twelve prompts and found that "any individual feature fires for only a subset of the prompts".
- The landscape report adds that transcoders "can 'shatter' geometric structures". Models appear to represent numbers on a helix and add with trigonometry, but graphs of addition instead show "lookup table features" for particular input combinations.

### Faithfulness

The replacement matches the real model's outputs on the prompt by construction. Whether it gets there the same way is an empirical question, and the interventions in step 5 are the only evidence. A graph that has not been tested is a hypothesis.

## How it relates to earlier attribution methods

"Attribution" is an old idea: divide the credit for an output among the things that caused it.

| Method | Credit is divided among | Kind of answer |
|---|---|---|
| Gradient-based saliency, [integrated gradients](https://arxiv.org/abs/1703.01365) (Sundararajan, Taly and Yan, 2017) | Input tokens or pixels | Which inputs mattered; nothing about the steps between |
| Direct logit attribution | Heads and MLP layers | Which components wrote the answer |
| [Attribution patching](https://arxiv.org/abs/2310.10348) and EAP-IG ([Hanna, Pezzelle and Belinkov, 2024](https://arxiv.org/abs/2403.17806)) | Edges between components | A gradient-based estimate of what patching each edge would do |
| [Sparse feature circuits](https://arxiv.org/abs/2403.19647) (Marks et al., 2024) | SAE features and their connections | Feature-level circuits for a task, estimated with gradients |
| [Transcoder circuits](https://arxiv.org/abs/2406.11944) (Dunefsky, Chlenski and Nanda, 2024) | Transcoder features | Feature-to-feature weights that split into an input-dependent and an input-invariant part |
| Attribution graphs | CLT features, embeddings, errors | An exact linear decomposition for one prompt |

Two differences are worth noting.

- Gradient-based methods approximate a non-linear model with a straight line, and the approximation can be poor. Attribution graphs first change the model (freeze, replace, add errors) so that it is exactly linear, then decompose it. The approximation has moved from the attribution into the replacement.
- Hanna et al. make a point that applies here too: two circuits can overlap heavily in their nodes and differ in how well they reproduce the model's behaviour, so faithfulness has to be measured directly.

## Since the original papers

- **Open tools.** In May 2025 Anthropic [open-sourced a circuit-tracing library](https://www.anthropic.com/research/open-source-circuit-tracing), with an interactive front end hosted by Neuronpedia. It supports open-weights models, and the first demonstrations were on Gemma-2-2b and Llama-3.2-1b.
- **Replications.** The landscape report, written jointly by researchers from Anthropic, Decode, EleutherAI, Goodfire and Google DeepMind, says independent implementations "have reproduced many of the findings of the original attribution graph paper", including the two-hop "Texas" step in Gemma-2 (2B). It also notes that on small models the mechanisms found are often less striking than on Haiku. By then "over 7,000 attribution graphs" had been generated on Neuronpedia.
- **Training the dictionaries.** [CLT-Forge](https://arxiv.org/abs/2603.21014) (Draye et al., 2026) is an open library for training cross-layer transcoders, motivated by the observation that they "remain difficult to train and analyze at scale".
- **Automating the reading.** [ADAG](https://arxiv.org/abs/2604.07615) (Arora et al., 2026) notes that "all prior circuit tracing work has relied on ad-hoc human interpretation" of each feature's role, and replaces the labelling and grouping steps with an automated pipeline.
- **Other targets.** Graphs normally trace back from an output token. [Palit et al. (2026)](https://arxiv.org/abs/2608.27510) trace back from a linear probe's direction instead, to ask why an internal concept is represented whether or not it is expressed in the output.
- **A change of emphasis at Anthropic.** The team's [December 2026 priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) reports that "global mechanistic understanding has proven difficult", naming interference weights among the obstacles. It says the team is now "mostly studying the model's native components, such as neurons and attention heads, rather than training sparse replacement models to stand in for them", because this "lets us test hypotheses directly on the original model, without worrying about what a replacement model fails to capture".

My reading: attribution graphs remain the clearest demonstration that multi-step internal computation can be made legible for individual cases. As a route to explaining a whole model, their own developers now treat them as one tool among several.

## Summary of trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Features instead of heads and neurons | Nodes that can be labelled; MLPs opened up | Depends on a trained dictionary with its own errors and artefacts |
| Cross-layer instead of per-layer transcoders | Shorter paths, higher replacement score | Causal structure differs more from the real model; harder to train |
| Freezing attention and normalisation | Exact linear attribution | No account of why attention went where it did |
| Adding error nodes | Graph matches the real output exactly | Part of the computation is an unexplained input |
| One prompt at a time | A concrete, checkable story | Not a general algorithm; many prompts needed to generalise |
| Heavy pruning and supernodes | A diagram a person can read | Hand-made simplification of an already approximate picture |
| Graph alone, without interventions | Cheap to produce | A hypothesis about the replacement, not a finding about the model |

## Common confusions

- **"The graph shows what the model did."** It shows what the local replacement model did. The two agree on outputs for that prompt by construction, and agree on mechanism only to the extent interventions confirm.
- **"Attribution graph" and "circuit" are the same thing.** A circuit in the earlier sense is a claim about a task across many prompts. A graph is a trace of one run.
- **"An edge is a weight in the network."** An edge is an activation multiplied by a virtual weight, and the virtual weight is a sum over many paths through frozen attention. It exists only for this prompt.
- **"If a feature is not in the graph, it was not involved."** Inactive features are left out, and a suppressed feature can be the whole explanation. So can whatever sits inside the error nodes.
- **"Transcoders are just sparse autoencoders."** An SAE reproduces its own input. A transcoder reproduces a layer's output from its input, which is what lets it replace the layer.
- **"The published diagrams are the graphs."** They are simplified summaries of pruned graphs with hand-made supernodes. The papers link to the full interactive versions.
- **"The method works on any prompt."** Its authors report satisfying insight on about a quarter of the prompts they tried, and list cases where it reveals almost nothing.

## Related concepts

- [Residual stream and circuits](residual-stream-and-circuits.md): paths through the model, and why freezing attention makes things linear.
- [Superposition and sparse autoencoders](superposition-and-sparse-autoencoders.md): where the features come from, including transcoders, splitting, absorption and dark matter.
- [Probing, patching and steering](probing-patching-and-steering.md): the interventions used to test a graph, and attribution patching.
- [Attention head roles](attention-head-roles.md): head-level analysis, which explains the attention patterns that graphs take as given.
- [Feed-forward and activations](../02-architecture/feed-forward-and-activations.md): the MLP layers that transcoders replace.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): chain-of-thought, whose faithfulness is one of the questions graphs have been used to study.

## Sources

- [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Ameisen et al., Anthropic, 2025)
- [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) (Lindsey et al., Anthropic, 2025)
- [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model) (Anthropic, March 2025)
- [Tracing Attention Computation Through Feature Interactions](https://transformer-circuits.pub/2025/attention-qk/index.html) (Kamath et al., Anthropic, 2025)
- [Open-sourcing circuit tracing tools](https://www.anthropic.com/research/open-source-circuit-tracing) (Anthropic, May 2025)
- [The Circuits Research Landscape: Results and Perspectives](https://www.neuronpedia.org/graph/info) (Lindsey et al., August 2025)
- [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (Dunefsky, Chlenski and Nanda, 2024)
- [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (Paulo, Shabalin and Belrose, 2025)
- [Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models](https://arxiv.org/abs/2403.19647) (Marks et al., 2024)
- [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365) (Sundararajan, Taly and Yan, 2017)
- [Attribution Patching Outperforms Automated Circuit Discovery](https://arxiv.org/abs/2310.10348) (Syed, Rager and Conmy, 2023)
- [Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms](https://arxiv.org/abs/2403.17806) (Hanna, Pezzelle and Belinkov, 2024)
- [CLT-Forge: A Scalable Library for Cross-Layer Transcoders and Attribution Graphs](https://arxiv.org/abs/2603.21014) (Draye et al., 2026)
- [ADAG: Automatically Describing Attribution Graphs](https://arxiv.org/abs/2604.07615) (Arora et al., 2026)
- [How Do Linear Probes Emerge? A Circuit-Tracing Framework with Concept-Targeted Attribution](https://arxiv.org/abs/2608.27510) (Palit et al., 2026)
- [Interpretability team priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) (Anthropic, December 2026)
