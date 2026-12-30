# Embeddings and unembedding

## In one sentence

The embedding table turns each token ID into a vector the model can compute with, and the unembedding matrix turns the model's final vector back into one score for every token in the vocabulary.

## Why it matters

- These two matrices are the model's only contact with tokens. Everything in between works on vectors.
- They can be large. With a big vocabulary, each holds hundreds of millions of parameters.
- The unembedding is also a useful window into the model: it can be applied to intermediate layers to see what the model is "thinking" part-way through.

## The problem they solve

A token ID is just an index, such as 3,421. The number itself means nothing: token 3,421 is not "close to" token 3,422.

A neural network needs inputs where closeness is meaningful and which it can adjust by gradient descent. At the other end, it must produce a probability for each of the $V$ tokens in the vocabulary.

So two conversions are needed:

| Step | From | To | Matrix |
|---|---|---|---|
| Embedding | Token ID | Vector of width $D$ | $W_E$, shape $V \times D$ |
| Unembedding | Vector of width $D$ | $V$ scores (logits) | $W_U$, shape $V \times D$ |

## Embedding, step by step

1. The table $W_E$ has one row per token in the vocabulary. Each row is a vector of $D$ numbers.
2. To embed token ID $i$, read row $i$. That is all.
3. A sequence of $T$ tokens becomes a $T \times D$ array, which enters the first layer.
4. The rows start as random numbers and are learned like any other weights.

PyTorch's [`nn.Embedding`](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Embedding.html) describes itself as exactly this: a simple lookup table that stores embeddings of a fixed dictionary and size.

Two details:

- **Lookup equals matrix multiplication.** Reading row $i$ gives the same result as multiplying a one-hot vector (all zeros, with a 1 at position $i$) by the table. The lookup is simply cheaper.
- **Position is separate.** The table knows nothing about word order. That is added by [positional encoding](../02-architecture/positional-encoding.md).

The original transformer also multiplies the embeddings by $\sqrt{D}$ ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).

### What the vectors come to mean

Training places tokens that are used in similar ways near each other. The classic demonstration is from [word2vec](https://arxiv.org/pdf/1301.3781), an earlier method that learned one fixed vector per word: the vector for "King" minus "Man" plus "Woman" lands closest to "Queen".

An important distinction for LLMs:

- The embedding table gives a **static** vector: the same for a token wherever it appears.
- After the layers have run, the vector at that position is **contextual**: it depends on the whole text so far.

So "bank" starts with one vector, and [self-attention](../02-architecture/self-attention.md) then moves it towards "river bank" or "savings bank".

## Unembedding, step by step

1. After the last layer (and a final normalisation), each position holds a vector $h$ of width $D$.
2. $W_U$ also has one row per token. The score for token $v$ is the dot product of row $v$ with $h$.
3. Doing this for every row gives $V$ logits: $z = W_U h$.
4. A softmax turns the logits into probabilities. See [Probability essentials](probability-essentials.md).

A way to picture it: each row of $W_U$ is a direction. A token scores highly when $h$ points along that token's direction.

## Weight tying

Both matrices have the shape $V \times D$, with one row per token. So one matrix can do both jobs. This is weight tying.

- [Press and Wolf (2017)](https://arxiv.org/pdf/1608.05859) showed that tying lowers perplexity in several language models, and can cut translation models to less than half their size without harming performance.
- [Inan et al. (2016)](https://arxiv.org/pdf/1611.01462) arrived at the same idea from a theoretical argument.
- The original transformer shares the matrix between its embedding layers and the output projection.
- [nanoGPT](https://github.com/karpathy/nanoGPT), a compact reimplementation of GPT-2, does it in one line: `self.transformer.wte.weight = self.lm_head.weight`.

Not every model ties. The published configurations of [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json) and [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) both set `tie_word_embeddings` to false.

![Animation: a token id picking one row of the embedding table, and the final vector scored against every row of the unembedding table](../../visuals/gifs/theory/01-foundations/embedding-lookup-and-unembed.gif)

Animation: the 6-token, 4-number tables from the code above. Going in, token id 3 picks row 3 of $W_E$. Coming out, the final vector $h$ is dotted with every row of $W_U$ to give six logits, and the row most aligned with $h$ scores highest (row 0, with 2.60; the code does not print the logits). With weight tying the two tables are one. Brighter blue means a larger number. Source: [embeddings_and_unembedding.py](../../visuals/src/theory/01-foundations/embeddings_and_unembedding.py).

### How much is at stake?

A worked estimate from those two configurations (my arithmetic):

| Model | Vocabulary $V$ | Width $D$ | One table | Two tables |
|---|---|---|---|---|
| Mistral 7B | 32,000 | 4,096 | 131 million | 262 million |
| Qwen2.5-7B | 152,064 | 3,584 | 545 million | 1.09 billion |

For a model in the 7-billion-parameter class, the second case is a noticeable share. The cost grows in proportion to the [tokeniser's](tokenisation.md) vocabulary size.

## A runnable check

```python
import numpy as np
rng = np.random.default_rng(0)
V, d = 6, 4                                   # vocabulary size, model width

# 1. Embedding: a lookup, which equals multiplying a one-hot vector by the table
W_E = rng.normal(size=(V, d))                 # one row per token
ids = np.array([3, 1, 3])
one_hot = np.eye(V)[ids]
print(np.allclose(W_E[ids], one_hot @ W_E))   # same result, lookup is just cheaper

# 2. Unembedding: one dot product per vocabulary entry
W_U = rng.normal(size=(V, d))                 # one row per token again
h = rng.normal(size=d)                        # final vector at one position
logits = W_U @ h                              # V scores
print(logits.shape, np.isclose(logits[2], W_U[2] @ h))   # score of token 2 = its row dotted with h

# 3. A "zero-layer" model: embed, then unembed straight away
def softmax(z): z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)
P = softmax(rng.normal(size=(V, V)) * 2)      # true next-token probabilities for each current token
floor = -(P * np.log(P)).sum(1).mean()        # best possible loss: the entropy of the data

def fit(d, tied, steps=20000, lr=0.5):
    r = np.random.default_rng(1)
    E, U = r.normal(size=(V, d)) * 0.1, r.normal(size=(V, d)) * 0.1
    for _ in range(steps):
        if tied: U = E
        g = (softmax(E @ U.T) - P) / V        # gradient of cross-entropy with respect to the logits
        gE, gU = g @ U, g.T @ E
        if tied: E = E - lr * (gE + gU)
        else:    E, U = E - lr * gE, U - lr * gU
    if tied: U = E
    return -(P * np.log(softmax(E @ U.T))).sum(1).mean()

print(f"floor {floor:.3f}")
for d_, tied in [(6, False), (2, False), (1, False), (6, True)]:
    print(f"d={d_} tied={tied}: loss {fit(d_, tied):.3f}")
```

Output:

```
True
(6,) True
floor 0.875
d=6 tied=False: loss 0.875
d=2 tied=False: loss 0.943
d=1 tied=False: loss 1.186
d=6 tied=True: loss 1.211
```

Walking through it:

1. **Embedding.** Looking up rows 3, 1 and 3 gives the same array as multiplying one-hot vectors by the table.
2. **Unembedding.** The logits are one number per vocabulary entry, and the score of token 2 is its row of $W_U$ dotted with $h$.
3. **A zero-layer model.** `P` is a made-up table of true next-token probabilities. `floor` is the lowest loss any model could reach on it, 0.875.
4. **`fit`** trains a model with no layers at all: embed the current token, unembed immediately, and compare with `P` by cross-entropy.
5. **The results:**
   - With width 6, equal to the vocabulary size, the model reaches the floor exactly.
   - With width 2 or 1 it cannot. The vectors are too narrow to hold the whole table.
   - With tied weights it does worst, even at width 6.

Two lessons follow.

**The direct path learns "which token follows which".** [Elhage et al. (2021)](https://transformer-circuits.pub/2021/framework/index.html) make this point about real transformers. A zero-layer model can only predict the next token from the current one, so the best $W_U W_E$ can do is approximate bigram statistics. In deeper models the same product still appears, as the path where an embedding flows straight to the output without passing through any layer.

**Tying has a cost in this toy case.** With tied weights and no layers, the score for "B after A" equals the score for "A after B". Real language is not symmetric like that. This is my own demonstration, and it applies to the direct path only: in a real model the layers in between do the work, which is why tying is still widely used.

## The width limit: the softmax bottleneck

The width-2 result above is a small instance of a general limit.

[Yang et al. (2017)](https://arxiv.org/pdf/1711.03953) treat language modelling as factorising a large matrix: one row per context, one column per token. The logits are a product of context vectors and token vectors, both of width $D$, so the rank of that product is bounded by $D$.

![Diagram: a grid of scores with 13 contexts down the side and 26 tokens along the top. It is the product of a tall thin grid with one row per context and a short wide grid with one column per token. Both small grids are only 3 cells wide in the direction they share, marked width D](../../visuals/diagrams/theory/01-foundations/softmax-bottleneck.svg)

Diagram: each score is the dot product of one row and one column (white outlines). All 338 of them come from two small grids that share the narrow width D (yellow). So every row of scores is a mix of the same D rows, those of the token grid. Here D is 3, the numbers are random, and brighter means larger. Source: [embeddings_and_unembedding_diagrams.py](../../visuals/src/theory/01-foundations/embeddings_and_unembedding_diagrams.py).

If the true matrix has higher rank than $D$, no model of that form can reproduce it exactly, however powerful its layers. Yang et al. call this the softmax bottleneck. Their experiments were on recurrent language models. LLM widths are in the thousands, which loosens the limit without removing it.

## Reading the model's mind: the logit lens

The unembedding is designed for the final layer. But every layer's output has the same width $D$, so $W_U$ can be applied to any of them.

This is the [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens), from a 2020 post about GPT-2:

1. Take the vector at some intermediate layer.
2. Apply the final normalisation and $W_U$ as if it were the last layer.
3. Read off the most likely tokens.

What the post observed:

- The predictions gradually converge on the final answer across layers, often getting close long before the end.
- A typical progression is: nonsense, then shallow guesses (the right part of speech), then better guesses.
- Intermediate layers almost never look like the input token. The input is converted straight away into "a guess about the output".

![Diagram: the text "The opposite of hot is" passes down through four groups of layers. After each group, the final normalisation and unembedding give three guesses: first nonsense, then common adjectives, then warm, cool and cold, and after the last layers cold in first place](../../visuals/diagrams/theory/01-foundations/logit-lens.svg)

Diagram: the last row is the model as built. The dashed boxes are the same final step, borrowed and applied early. The answer (yellow) is missing at first, then in third place, then in first. The words are made up to show the progression described above, and are not a real model's output. Real progress is less tidy, and often reaches the answer well before the last layer. Source: [embeddings_and_unembedding_diagrams.py](../../visuals/src/theory/01-foundations/embeddings_and_unembedding_diagrams.py).

A refinement is the [tuned lens](https://arxiv.org/pdf/2303.08112). It trains a small affine map for each layer before unembedding. The authors describe the plain logit lens as often brittle, and show an example where it gives nothing interpretable before layer 21 while the tuned lens does.

This fits the picture in [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md): every layer adds a refinement to a shared running vector.

## A caution on geometry

It is tempting to assume the vectors spread out evenly in all directions. They do not.

[Ethayarajh (2019)](https://arxiv.org/pdf/1909.00512) measured the contextual vectors of BERT, ELMo and GPT-2 and found them concentrated in a narrow cone. In GPT-2's last layer, two random words had almost perfect cosine similarity on average.

So distances between raw LLM vectors need care. [Embedding-model training](../03-training/embedding-model-training.md) covers how vectors for search are trained instead.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Tie the two matrices | Fewer parameters; lower perplexity in Press and Wolf's experiments | One matrix must serve two roles |
| Keep them separate | Each can specialise | $V \times D$ extra parameters |
| Larger vocabulary | Shorter token sequences | Larger tables, and a wider softmax |
| Larger width $D$ | More room in each vector; looser softmax bottleneck | Every layer gets more expensive |

## Common confusions

- **"Embeddings" has two meanings.** Here it means the input table of a language model. An "embedding model" produces one vector for a whole text, and is trained differently.
- **The embedding is not one-hot.** The one-hot vector is only a way of describing the lookup. Nothing of size $V$ is built at the input.
- **Static versus contextual.** The table gives the same vector for a token every time. Only the layers make it depend on context.
- **Unembedding is not the inverse of embedding.** It does not recover the input token. It scores candidates for the next token.
- **Tied does not mean smaller layers.** Tying saves one table. The transformer blocks are unchanged.

## Related concepts

- [Tokenisation](tokenisation.md): where the IDs and the vocabulary size come from.
- [Probability essentials](probability-essentials.md): what happens to the logits next.
- [Transformer overview](../02-architecture/transformer-overview.md): where the two matrices sit in the model.
- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md): the running vector that the logit lens reads.
- [Embedding-model training](../03-training/embedding-model-training.md): vectors for whole texts.
- [Decoding and sampling](../04-generation/decoding-and-sampling.md): choosing a token from the scores.
- [Residual stream and circuits](../06-interpretability/residual-stream-and-circuits.md): direct logit attribution, the per-component version of the logit lens.
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md): trained readouts of the same vectors.

## Sources

- [Using the Output Embedding to Improve Language Models](https://arxiv.org/pdf/1608.05859) (Press and Wolf, 2017)
- [Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling](https://arxiv.org/pdf/1611.01462) (Inan et al., 2016)
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/pdf/1301.3781) (Mikolov et al., 2013)
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Elhage et al., 2021)
- [Breaking the Softmax Bottleneck: A High-Rank RNN Language Model](https://arxiv.org/pdf/1711.03953) (Yang et al., 2017)
- [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (nostalgebraist, 2020)
- [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/pdf/2303.08112) (Belrose et al., 2023)
- [How Contextual are Contextualized Word Representations?](https://arxiv.org/pdf/1909.00512) (Ethayarajh, 2019)
- [torch.nn.Embedding, PyTorch documentation](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Embedding.html)
- [nanoGPT](https://github.com/karpathy/nanoGPT) (Karpathy)
- [Mistral 7B configuration](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json) and [Qwen2.5-7B configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) (Hugging Face)
