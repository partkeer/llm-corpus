# Mixture of experts (MoE)

## In one sentence

A mixture-of-experts model replaces each feed-forward block with many alternative blocks, called experts, and a small router sends each token to only a few of them, so the model can hold far more parameters than it uses for any one token.

## Why it matters

- It separates two things that normally grow together: how much a model can store (total parameters) and how much it costs to run (parameters used per token).
- Several prominent open models are built this way, including Mixtral and DeepSeek-V3.
- It introduces problems that dense models do not have: unbalanced experts, unstable routers and heavy communication between GPUs.

## The problem it solves

In a standard transformer every token passes through every weight. Doubling the parameters doubles the compute per token.

But not every token needs every weight. A token of Python indentation and a token of French poetry plausibly need different knowledge.

MoE acts on this: keep many sets of feed-forward weights, and use only a few per token. [Shazeer et al. (2017)](https://arxiv.org/pdf/1701.06538), who introduced the sparsely-gated form, report more than a 1,000-fold increase in model capacity with only minor losses in computational efficiency.

The idea of a mixture of experts is much older, going back to Jacobs et al. in 1991. What is new is making it sparse and applying it inside deep networks.

## Where it sits in the transformer

- [Self-attention](self-attention.md) is unchanged.
- The [feed-forward block](feed-forward-and-activations.md) in each layer is replaced by $N$ experts and a router. Each expert is itself an ordinary feed-forward block.

The feed-forward blocks are a natural target: they hold about two thirds of a dense transformer's parameters, and they treat each token independently.

## How one MoE layer works, step by step

For the vector $x$ at one token position:

1. **Score.** The router, a single matrix $W_g$, produces one score per expert: $x \cdot W_g$.
2. **Select.** Keep the $K$ highest-scoring experts. The models below use $K$ of 1, 2 or 8.
3. **Weight.** Apply a softmax over just those $K$ scores, giving gate values that sum to 1.
4. **Compute.** Run only the $K$ selected experts on $x$.
5. **Combine.** Add up their outputs, weighted by the gate values.

As a formula, with gate $G(x)_i$ equal to zero for every expert that was not selected:

$$y = \sum_{i=1}^{N} G(x)_i \, E_i(x)$$

This is how [Mixtral](https://arxiv.org/pdf/2401.04088) describes it, with $G(x) = \text{Softmax}(\text{TopK}(x \cdot W_g))$. Wherever the gate is zero, the expert need not be computed. That is the entire saving.

Routing is decided separately for every token and in every layer. A single sentence spreads across many experts.

![Animation: a router scoring eight experts for each token and running only the top two](../../visuals/gifs/theory/02-architecture/moe-top-k-routing.gif)

Animation: the layer from the code below, with 8 experts and 2 used per token. The router scores all eight, the top two run, and a softmax over those two scores gives the gates that blend their outputs. Each token gets its own pair, and over 1,000 tokens the experts are used 212 to 310 times each. The scores and gates for single tokens are not printed by the code; they are read from the same run. Source: [mixture_of_experts.py](../../visuals/src/theory/02-architecture/mixture_of_experts.py).

## A runnable version

```python
import numpy as np
rng = np.random.default_rng(0)
d, d_ff, E, K, T = 16, 32, 8, 2, 1000                 # width, expert hidden size, experts, experts per token, tokens

# Each expert is a small feed-forward block; the router is one matrix
W1 = rng.normal(size=(E, d, d_ff)) / np.sqrt(d)
W2 = rng.normal(size=(E, d_ff, d)) / np.sqrt(d_ff)
Wg = rng.normal(size=(d, E)) / np.sqrt(d)
expert = lambda i, x: np.maximum(x @ W1[i], 0) @ W2[i]

def moe(x, Wg):
    logits = x @ Wg                                   # (T, E): one score per expert, per token
    top = np.argsort(-logits, axis=1)[:, :K]          # the K best experts for each token
    picked = np.take_along_axis(logits, top, axis=1)
    gate = np.exp(picked - picked.max(1, keepdims=True)); gate /= gate.sum(1, keepdims=True)   # softmax over the K
    y = np.zeros_like(x)
    for i in range(E):                                # each expert runs only on the tokens routed to it
        rows, slot = np.nonzero(top == i)
        y[rows] += gate[rows, slot][:, None] * expert(i, x[rows])
    return y, logits, top

x = rng.normal(size=(T, d))
y, logits, top = moe(x, Wg)
print(y.shape, "tokens per expert:", np.bincount(top.ravel(), minlength=E))

# Check against the definition: sum over ALL experts of gate * output, with gate = 0 outside the top K
masked = np.full_like(logits, -np.inf); np.put_along_axis(masked, top, np.take_along_axis(logits, top, 1), 1)
g = np.exp(masked - masked.max(1, keepdims=True)); g /= g.sum(1, keepdims=True)
print(np.allclose(y, sum(g[:, [i]] * expert(i, x) for i in range(E))))

# Load-balancing loss from Switch Transformer: N * sum_i f_i * P_i  (1.0 when perfectly balanced)
def balance_loss(logits):
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    f = np.bincount(p.argmax(1), minlength=E) / len(p)       # fraction of tokens sent to each expert
    return E * (f * p.mean(0)).sum()
skew = logits.copy(); skew[:, 0] += 3                         # a router that favours expert 0
print(f"random router {balance_loss(logits):.2f}   skewed router {balance_loss(skew):.2f}")

# Total vs active parameters for Mixtral 8x7B, from the sizes in its paper
dim, hidden, layers, experts, top_k, vocab = 4096, 14336, 32, 8, 2, 32000
per_expert = 3 * dim * hidden                                 # SwiGLU block: three matrices
attn = 2 * dim * dim + 2 * dim * (8 * 128)                    # query, output; key, value with 8 KV heads of size 128
other = layers * attn + 2 * vocab * dim                       # attention in every layer + embedding and unembedding
total  = layers * experts * per_expert + other
active = layers * top_k  * per_expert + other
print(f"per expert {per_expert/1e6:.0f}M  total {total/1e9:.1f}B  active {active/1e9:.1f}B")
```

Output:

```
(1000, 16) tokens per expert: [212 227 227 252 263 310 225 284]
True
random router 1.02   skewed router 4.97
per expert 176M  total 46.7B  active 12.9B
```

Walking through it:

1. **Setup.** Eight experts, each a small two-matrix block, and a router matrix `Wg`. Each token will use two experts.
2. **`moe`** follows the five steps above. The loop runs each expert only on the rows routed to it, which is how real implementations save compute.
3. **Load.** With random weights, the 2,000 expert slots (1,000 tokens, two each) are spread fairly evenly, between 212 and 310 per expert.
4. **The check** recomputes the layer the slow way, running all eight experts on every token and multiplying by a gate that is zero outside the top two. The answers match.
5. **Balance loss.** This is the Switch Transformer loss described below. It is about 1 for the even router and nearly 5 when the router is pushed towards one expert.
6. **Mixtral's sizes.** Using the dimensions in the Mixtral paper, each expert has 176 million parameters. The totals come to 46.7 billion, of which 12.9 billion are used per token. The paper states 47 billion and 13 billion.

The last block is a worked estimate (my arithmetic). It assumes three matrices per expert and counts attention, embedding and unembedding as the only other weights.

## Total versus active parameters

| Model | Experts per layer | Used per token | Total parameters | Active per token |
|---|---|---|---|---|
| [Mixtral 8x7B](https://arxiv.org/pdf/2401.04088) | 8 | 2 | 47 billion | 13 billion |
| [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) | 256 routed + 1 shared | 8 routed + 1 shared | 671 billion | 37 billion |

How to read the two numbers:

- **Active parameters** set the compute per token, and so the speed.
- **Total parameters** set the memory. All experts must be loaded, because any of them might be chosen next.

So an MoE model is cheap to compute for its size, and not cheap to hold in memory.

![Diagram: two bars on one scale. Mixtral 8x7B is a short bar of 47 billion parameters, of which 13 billion are used per token. DeepSeek-V3 is a bar 14 times longer, 671 billion, of which only 37 billion are used per token.](../../visuals/diagrams/theory/02-architecture/total-vs-active.svg)

Diagram: both models on one scale. The whole bar has to fit in memory, and only the yellow part is computed for any one token. DeepSeek-V3 needs 14 times the memory of Mixtral but under 3 times the compute per token. These ratios and the percentages are my arithmetic. The yellow part is drawn as one block, but the experts in it change from token to token. Source: [mixture_of_experts_diagrams.py](../../visuals/src/theory/02-architecture/mixture_of_experts_diagrams.py).

Two data points on the gap. [ST-MoE](https://arxiv.org/pdf/2202.08906) scaled a sparse model to 269 billion parameters at a computational cost comparable to a 32-billion-parameter dense model. And Mixtral's authors note that with 5 times fewer active parameters it outperforms Llama 2 70B on most of their benchmarks.

## The main difficulty: keeping experts balanced

Left alone, the router tends to collapse. Shazeer et al. observed that the gating network converges to always favouring the same few experts, and that this is self-reinforcing: favoured experts get more training, improve, and are chosen even more.

This wastes the unused experts and overloads the hardware holding the popular ones. Several fixes exist.

| Fix | How it works | Source |
|---|---|---|
| Noisy gating | Add tunable random noise to the router scores before selecting | [Shazeer et al. (2017)](https://arxiv.org/pdf/1701.06538) |
| Auxiliary balance loss | Add a penalty that is smallest when tokens are spread evenly | [Switch Transformer](https://arxiv.org/pdf/2101.03961) |
| Expert capacity | Cap how many tokens one expert may take per batch | [GShard](https://arxiv.org/pdf/2006.16668), Switch Transformer |
| Routing bias | Nudge a per-expert bias down when overloaded, up when underloaded | [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) |

### The auxiliary loss

Switch Transformer's version, for $N$ experts:

$$\text{loss} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

- $f_i$ is the fraction of tokens sent to expert $i$.
- $P_i$ is the average router probability given to expert $i$.
- $\alpha$ is a small weight.

When routing is perfectly even, both are $1/N$ and the sum (before $\alpha$) equals 1. The snippet shows it rising to nearly 5 for a skewed router.

### Capacity and dropped tokens

Hardware prefers fixed-size batches. So Switch Transformer gives each expert a fixed capacity:

$$\text{capacity} = \frac{\text{tokens per batch}}{\text{number of experts}} \times \text{capacity factor}$$

If more tokens are routed to an expert than it has room for, the overflow is not processed by that layer. Those tokens pass through on the residual connection alone. A larger capacity factor reduces overflow and costs more compute and communication.

![Diagram: two bar charts of the same eight expert loads, from 212 to 310 tokens. With a capacity of 250, four experts are over the line, and 2, 13, 60 and 34 tokens skip them. With a capacity of 312, every bar is under the line and nothing skips.](../../visuals/diagrams/theory/02-architecture/expert-capacity.svg)

Diagram: the eight loads printed by the code above, under two capacities (yellow) that I chose. At factor 1, four experts overflow, and 109 of the 2,000 places asked for are refused (red). At 1.25 all fit, but every expert reserves room for 312. This code sends each token to two experts, so I counted each token twice, and a token that one expert refuses may still be served by the other. Source: [mixture_of_experts_diagrams.py](../../visuals/src/theory/02-architecture/mixture_of_experts_diagrams.py).

### Balancing without a loss

DeepSeek-V3 argues that too large an auxiliary loss harms model quality. Its alternative:

1. Give each expert a bias that is added to its router score for selection only.
2. After each training step, lower the bias of overloaded experts and raise it for underloaded ones.
3. The gate value that weights the output still uses the original score.

## Design choices

**How many experts per token?** Switch Transformer routes each token to a single expert, arguing that this preserves quality while reducing routing computation and communication. Mixtral uses 2. DeepSeek-V3 uses 8 of 256.

**Many small experts or few large ones?** [DeepSeekMoE](https://arxiv.org/pdf/2401.06066) splits experts into finer pieces and activates more of them, keeping the parameter count and compute constant. The aim is more flexible combinations and more specialised experts.

**Shared experts.** DeepSeekMoE also sets aside experts that every token always uses, intended to capture common knowledge so the routed experts need not duplicate it.

**Which layers?** DeepSeek-V3 uses MoE in every layer except the first three. GShard replaced every other feed-forward layer.

## Training stability

Sparse models have been harder to train than dense ones. [ST-MoE](https://arxiv.org/pdf/2202.08906) reports that progress was hindered by training instabilities and uncertain quality during fine-tuning.

Its fix is the router z-loss, a penalty on large router scores, which stabilised training in their runs while slightly improving quality. Switch Transformer also showed that large sparse models could be trained in the lower-precision bfloat16 format. See [Mixed precision training](../../hardware-engineering/04-training-systems/mixed-precision-training.md).

## What do experts actually learn?

The name suggests one expert for chemistry and another for law. The evidence does not support that picture.

- Mixtral's authors found no obvious pattern of expert assignment by topic. ArXiv papers, biology abstracts and philosophy papers were routed very similarly.
- They did find structure of a more syntactic kind. In code, indentation tokens always went to the same experts, and consecutive tokens were often assigned the same experts.
- ST-MoE, an encoder-decoder model, reports that its encoder experts show specialisation while its decoder experts do not.

So "expert" is best read as "one of several interchangeable sub-networks", not as a subject specialist.

## The systems side

MoE changes the engineering as much as the model.

- **Training.** Experts are spread across GPUs, and tokens must be sent to wherever their experts live. See [Tensor, pipeline and expert parallelism](../../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) and the all-to-all operation in [Collective communication](../../hardware-engineering/04-training-systems/collective-communication.md).
- **Inference.** Every expert must be in memory, while only a few are read per token.

## Trade-offs

| | Dense model | MoE model |
|---|---|---|
| Compute per token | Grows with total parameters | Grows with active parameters only |
| Memory | Total parameters | Total parameters (all experts loaded) |
| Training | Simpler and more stable | Needs load balancing and stabilisation |
| Communication when distributed | Standard | Extra token exchange between devices |
| Hardware utilisation | Even | Depends on balanced routing |

## Common confusions

- **MoE is not an ensemble of models.** There is one model. Only the feed-forward blocks are multiplied, and they share the same attention layers.
- **"8x7B" does not mean eight 7-billion-parameter models.** Mixtral has 47 billion parameters in total, because only the feed-forward blocks are duplicated.
- **Experts are not topic specialists.** Routing follows patterns closer to syntax and position than to subject.
- **Fewer active parameters does not mean less memory.** All experts must be loaded.
- **Routing is per token and per layer.** It is not decided once per prompt.
- **MoE is unrelated to "mixture of softmaxes".** That is a technique for the output layer, mentioned in [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md).

## Related concepts

- [Feed-forward layers and activations](feed-forward-and-activations.md): what a single expert is.
- [Transformer overview](transformer-overview.md): where parameters and compute sit in a dense model.
- [Scaling laws](../03-training/scaling-laws.md): how parameters, data and compute relate in dense models.
- [Tensor, pipeline and expert parallelism](../../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md): placing experts on GPUs.
- [Collective communication](../../hardware-engineering/04-training-systems/collective-communication.md): the all-to-all exchange that routing requires.
- [Model anatomy case studies](model-anatomy-case-studies.md): DeepSeek-V3's expert counts worked through.

## Sources

- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/pdf/1701.06538) (Shazeer et al., 2017)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/pdf/2006.16668) (Lepikhin et al., 2020)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/pdf/2101.03961) (Fedus et al., 2021)
- [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/pdf/2202.08906) (Zoph et al., 2022)
- [Mixtral of Experts](https://arxiv.org/pdf/2401.04088) (Jiang et al., 2024)
- [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/pdf/2401.06066) (Dai et al., 2024)
- [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437) (DeepSeek-AI, 2024)
