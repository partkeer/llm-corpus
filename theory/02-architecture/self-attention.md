# Self-attention

## In one sentence

Self-attention lets every token look back at the earlier tokens, decide which ones are relevant, and pull in a weighted blend of their information.

## Why it matters

- It is the only place in a transformer where tokens exchange information. Everything else processes each token alone.
- It connects any two tokens in a single step, however far apart they are. A recurrent network needs one step per token in between ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).
- Its cost grows with the square of the sequence length, which drives most of the engineering in the hardware track.

## The idea: a soft lookup

Think of a dictionary lookup, but fuzzy:

- Each token issues a **query**: "what am I looking for?"
- Each token offers a **key**: "what do I contain?"
- Each token holds a **value**: "what I will hand over if selected."

A query is compared with every key. Good matches get high weights. The output is the weighted average of the values.

## How it works, step by step

Start with a $T \times D$ matrix $X$: one row per token.

1. **Project.** Multiply $X$ by three learned matrices to get queries $Q$, keys $K$ and values $V$.
2. **Score.** Take the dot product of every query with every key. This gives a $T \times T$ table of scores.
3. **Scale.** Divide by $\sqrt{d_k}$, where $d_k$ is the key dimension.
4. **Mask.** Set the score to $-\infty$ wherever a token would look at a later token.
5. **Normalise.** Apply softmax to each row, so each row becomes weights that sum to 1.
6. **Blend.** Multiply the weights by $V$. Each token's output is a weighted average of value vectors.

In one line:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

### Why divide by $\sqrt{d_k}$?

Dot products of long vectors tend to be large. Large scores push softmax into a region where one weight is nearly 1 and gradients are tiny. Dividing by $\sqrt{d_k}$ keeps the scores at a sensible scale ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).

### Why mask?

The model is trained to predict the next token. If token 3 could see token 4, the task would be trivial. The causal mask enforces "only look backwards".

## A runnable example

```python
import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)   # subtract the max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def causal_self_attention(X, Wq, Wk, Wv):
    T, d = X.shape
    Q, K, V = X @ Wq, X @ Wk, X @ Wv           # step 1: project
    scores = Q @ K.T / np.sqrt(K.shape[-1])    # steps 2-3: score every pair, then scale
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores[mask] = -np.inf                     # step 4: hide the future
    A = softmax(scores)                        # step 5: rows sum to 1
    return A @ V, A                            # step 6: weighted average of values

rng = np.random.default_rng(2)
T, d = 4, 8
X = rng.normal(size=(T, d))
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
out, A = causal_self_attention(X, Wq, Wk, Wv)
print(A.round(2))
```

Output:

```
[[1.   0.   0.   0.  ]
 [0.39 0.61 0.   0.  ]
 [0.34 0.33 0.33 0.  ]
 [0.08 0.4  0.29 0.22]]
```

Reading the output:

- Each row is one token's attention weights, and each row sums to 1.
- The upper-right triangle is all zeros. That is the causal mask at work.
- The first token can only attend to itself.

![Animation: a four-by-four table of attention scores is masked, turned into weights, and used to blend four value vectors](../../visuals/gifs/theory/02-architecture/self-attention-score-mask-blend.gif)

Animation: the example above, one step at a time. Every query is scored against every key, the scores for later tokens are replaced by minus infinity, and softmax turns each row into weights that sum to 1. The last row's weights (0.08, 0.40, 0.29, 0.22) then squash the four value vectors into slices that stack into one output vector. The token names are labels for the four rows of random input, so the pattern itself means nothing. Source: [self_attention.py](../../visuals/src/theory/02-architecture/self_attention.py).

## Multi-head attention

One set of weights can only express one kind of relationship at a time. So the model runs several attention operations in parallel, called **heads**.

1. Split the width $D$ into $h$ heads, each of size $D/h$.
2. Each head has its own query, key and value projections and computes attention independently.
3. Concatenate the head outputs and pass them through one more matrix, the output projection.

The 2017 base model used 8 heads of size 64 with $D = 512$. Splitting keeps the total cost about the same as a single full-width head.

![Diagram: one token's vector of 512 numbers goes to all eight heads. Each head has its own attention pattern and returns 64 numbers. The eight results sit end to end, making 512 again, and pass through the output projection.](../../visuals/diagrams/theory/02-architecture/multi-head-split-join.svg)

Diagram: the 2017 base model, with bar lengths to scale. Follow head 3 (yellow): it reads the whole vector and returns only 64 numbers, one eighth of the joined result. The small grids are attention weights over six tokens, one row per token and brighter for a larger weight. Their patterns are made up, to show that each head can look in different places. Source: [self_attention_diagrams.py](../../visuals/src/theory/02-architecture/self_attention_diagrams.py).

Different heads can specialise. One might track grammar while another copies names. See the interpretability section of the [plan](../../PLAN.md).

## Sharing keys and values across heads: MQA and GQA

During generation, the keys and values of all past tokens are stored in the [KV cache](../../hardware-engineering/02-inference-optimisation/kv-caching.md). With many heads this cache is large and slow to read.

| Variant | Query heads | Key/value heads | KV cache size |
|---|---|---|---|
| Multi-head (MHA) | $h$ | $h$ | Full |
| Grouped-query (GQA) | $h$ | $G$ groups, with $1 < G < h$ | Reduced by $h/G$ |
| Multi-query (MQA) | $h$ | 1 | Reduced by $h$ |

- [Multi-query attention (Shazeer, 2019)](https://arxiv.org/pdf/1911.02150) keeps separate queries per head but shares one set of keys and values. The paper shows step-by-step decoding is limited by memory traffic, and sharing cuts it sharply.
- [Grouped-query attention (Ainslie et al., 2023)](https://arxiv.org/pdf/2305.13245) is the middle ground. The paper reports quality close to multi-head with speed close to multi-query.

![Diagram: three rows, each with eight query heads. Multi-head attention gives them eight key and value heads, grouped-query attention two, and multi-query attention one. The cache on the right shrinks from full size to a quarter and an eighth.](../../visuals/diagrams/theory/02-architecture/mha-gqa-mqa.svg)

Diagram: three ways to serve the same eight query heads. Each yellow square is one head's key and value for one token in one layer, and the right side packs those squares together to scale. Fewer of them means a smaller KV cache (yellow), while the queries stay as they are. Eight heads and two groups are example numbers. Source: [self_attention_diagrams.py](../../visuals/src/theory/02-architecture/self_attention_diagrams.py).

## Cost

| Quantity | Scaling |
|---|---|
| Compute per layer | $O(T^2 \cdot D)$ |
| Size of the score table | $T \times T$ per head |
| Steps between any two tokens | 1 |

The complexity figures are from Table 1 of [Attention Is All You Need](https://arxiv.org/pdf/1706.03762). Doubling the context quadruples the attention work. [FlashAttention](../../hardware-engineering/02-inference-optimisation/flash-attention.md) reduces the memory traffic of this step without changing the result.

## Common confusions

- **Attention weights are not explanations.** A high weight shows where information was read from, not why the model gave its answer.
- **Attention has no built-in sense of order.** Without [positional encoding](positional-encoding.md), shuffling the earlier tokens would give the same result.
- **Queries, keys and values are all made from the same input.** That is the "self" in self-attention. They differ only by which learned matrix was applied.

## Related concepts

- [Transformer overview](transformer-overview.md)
- [Positional encoding](positional-encoding.md)
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md)
- [FlashAttention](../../hardware-engineering/02-inference-optimisation/flash-attention.md)
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md)
- [Residual stream and circuits](../06-interpretability/residual-stream-and-circuits.md)
- [Attention head roles](../06-interpretability/attention-head-roles.md)
- [Long-context attention variants](long-context-attention-variants.md): sliding windows, sparse and latent attention.

## Sources

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/pdf/1911.02150) (Shazeer, 2019)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/pdf/2305.13245) (Ainslie et al., 2023)
