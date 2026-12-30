# Embedding model training (contrastive learning)

## In one sentence

An embedding model turns a whole piece of text into one vector so that texts with similar meanings land close together, and it is trained by contrastive learning: pull matching pairs together and push everything else apart.

## Why it matters

- Embeddings are how search, retrieval-augmented generation (RAG), clustering and de-duplication find text by meaning rather than by exact words.
- The training objective is different from that of a generative LLM. Understanding it explains what embeddings can and cannot do.
- Practical choices (batch size, hard negatives, vector length) trace directly back to how the loss works.

## What an embedding model is

| | Generative LLM | Embedding model |
|---|---|---|
| Output | A probability for each possible next token | One fixed-length vector per input text |
| Trained to | Predict the next token | Place related texts near each other |
| Used for | Writing text | Comparing texts |

Two texts are compared by the **cosine similarity** of their vectors: the cosine of the angle between them. A value of 1 means the same direction; 0 means unrelated.

## Why not use a language model's vectors directly?

Two reasons.

**1. Speed.** A model such as BERT can judge a pair of sentences by reading both together (a **cross-encoder**). That is accurate but must be rerun for every pair. [Sentence-BERT (Reimers and Gurevych, 2019)](https://arxiv.org/pdf/1908.10084) gives the numbers: finding the most similar pair among 10,000 sentences takes about 50 million comparisons and roughly 65 hours. Encoding each sentence once and comparing vectors takes about 5 seconds.

**2. Geometry.** Vectors from a model that was not trained for comparison tend to bunch into a narrow cone, so everything looks similar to everything else ([SimCSE, Gao et al. (2021)](https://arxiv.org/pdf/2104.08821)). Contrastive training spreads them out.

## The architecture: one encoder, used twice

Sentence-BERT's design, now standard, is the **bi-encoder**:

1. Pass text A through the encoder. Pass text B through the same encoder (shared weights).
2. Each pass yields one vector per token.
3. **Pool** those into a single vector. The usual choice is the mean of all token vectors; another is to take the vector of a special first token.
4. Compare the two pooled vectors with cosine similarity or a dot product.

Because each text is encoded on its own, document vectors can be computed once, stored and reused for every future query.

![Diagram: three designs side by side. In a bi-encoder, the query and the passage pass through encoders separately, and only their two finished vectors are compared. In late interaction they are also encoded separately, but every query token is matched with one passage token. In a cross-encoder, both texts go through one encoder together. Search gets slower and judgement sharper from left to right](../../visuals/diagrams/theory/05-capabilities/encoders-compared.svg)

Diagram: the bi-encoder is on the left. Query and passage pass through the encoder separately, and only their two finished vectors meet (yellow). The two encoder boxes are one network, used twice. The dashed part is done once, in advance. The other two designs compare the texts more closely, but search more slowly. The [RAG note](../05-capabilities/retrieval-augmented-generation.md#reranking) explains them. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

## The contrastive objective

### The idea

Training data is a set of **positive pairs**: two texts that should be close, such as a question and a passage that answers it.

For each query, the model must pick its true partner out of a line-up containing the partner and many non-matching texts (**negatives**).

### The loss (InfoNCE)

From [van den Oord et al. (2018)](https://arxiv.org/pdf/1807.03748), in the form used by [SimCSE](https://arxiv.org/pdf/2104.08821):

$$\ell_i = -\log \frac{\exp(\text{sim}(q_i, p_i)/\tau)}{\sum_{j=1}^{N} \exp(\text{sim}(q_i, p_j)/\tau)}$$

| Symbol | Meaning |
|---|---|
| $q_i$, $p_i$ | The vectors of query $i$ and its matching passage |
| $\text{sim}$ | Cosine similarity |
| $\tau$ | Temperature: a small number that sharpens the contrast |
| $N$ | Number of candidates in the line-up |

This is the familiar cross-entropy loss (see [The language modelling objective](../01-foundations/language-modelling-objective.md)). The "classes" are the candidate passages and the correct class is the true partner.

### In-batch negatives: free negatives

Where do the negatives come from? The trick described in [DPR (Karpukhin et al., 2020)](https://arxiv.org/pdf/2004.04906):

1. Take a batch of $B$ query–passage pairs.
2. Compute all $B \times B$ similarities in one matrix multiplication.
3. The diagonal holds the true pairs. Every other entry in a row is a negative.

Each query gets $B - 1$ negatives at no extra encoding cost. This is why embedding models are trained with very large batches: [E5](https://arxiv.org/pdf/2212.03533) used a batch size of 32,768.

![Animation: an 8 by 8 table of query-passage probabilities whose diagonal lights up as sixteen embeddings spread around a circle](../../visuals/gifs/theory/03-training/contrastive-in-batch-negatives.gif)

Animation: a batch of 8 pairs. Each row of the table holds one query's probabilities over the 8 passages, so the diagonal holds the true pairs. Gradient descent on the loss from the code below spreads the pairs around a circle, and the loss falls from 2.04, close to a blind guess, to 0.01. The two-dimensional embeddings are illustrative; the code uses 32 dimensions. Source: [embedding_model_training.py](../../visuals/src/theory/03-training/embedding_model_training.py).

### In code

```python
import numpy as np

def info_nce(queries, passages, temperature=0.05):
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)    # unit length, so dot product = cosine
    p = passages / np.linalg.norm(passages, axis=1, keepdims=True)
    sims = q @ p.T / temperature                  # B x B table: every query against every passage
    sims -= sims.max(axis=1, keepdims=True)
    log_probs = sims - np.log(np.exp(sims).sum(axis=1, keepdims=True))
    return -np.diag(log_probs).mean()             # the right passage for query i sits in column i

rng = np.random.default_rng(0)
passages = rng.normal(size=(8, 32))
good = passages + 0.1 * rng.normal(size=(8, 32))  # each query close to its own passage
bad = rng.normal(size=(8, 32))                    # queries unrelated to their passages
print(info_nce(good, passages).round(3))          # 0.0
print(info_nce(bad, passages).round(3))
print(np.log(8).round(3))                         # 2.079: loss of a blind guess among 8 passages
```

Output:

```
0.0
5.847
2.079
```

Walking through it:

1. **Normalise** every vector to length 1, so a dot product is a cosine.
2. **`sims`** is the 8 × 8 table of every query against every passage, divided by the temperature.
3. **`log_probs`** applies a softmax along each row: a probability for each passage being the right one.
4. **The loss** is the average negative log-probability on the diagonal.
5. **Results.** Queries that sit next to their own passage give a loss near 0. Unrelated queries give 5.85, worse than the 2.08 of a blind guess, because the low temperature makes the model confidently wrong.

### Temperature

Cosine similarity only ranges from −1 to 1, which is too narrow for softmax to produce confident probabilities. Dividing by a small $\tau$ stretches the range. E5 uses $\tau = 0.01$.

## Where positive pairs come from

| Source | How pairs are made | Example |
|---|---|---|
| Labelled data | Sentence pairs marked as meaning the same or following from one another | [SimCSE (supervised)](https://arxiv.org/pdf/2104.08821): 81.6 average on similarity benchmarks |
| No labels at all | Encode the same sentence twice with different random dropout; the two results are a positive pair | [SimCSE (unsupervised)](https://arxiv.org/pdf/2104.08821): 76.3 |
| Question answering data | Question and the passage containing its answer | [DPR](https://arxiv.org/pdf/2004.04906) |
| Naturally paired web text | Post and reply, title and body, question and accepted answer | [E5](https://arxiv.org/pdf/2212.03533): 1.3 billion raw pairs filtered to about 270 million |

The dropout trick deserves a note. Dropout randomly zeroes parts of the network during training, so two passes over identical text give slightly different vectors. That small difference is enough to act as a second "view" of the sentence.

## Hard negatives

Random negatives are mostly easy: a passage about cooking is obviously not the answer to a question about tax. The model learns little from them.

A **hard negative** looks relevant but is not.

- [DPR](https://arxiv.org/pdf/2004.04906) used passages that a keyword search ranked highly but that did not contain the answer. Adding one per question raised top-20 retrieval accuracy from 70.8% to 77.3% in its comparison.
- [SimCSE](https://arxiv.org/pdf/2104.08821) used sentences that contradict the query sentence.

The risk: some "hard negatives" are actually correct answers nobody labelled. Training against them teaches the model the wrong thing.

## The modern two-stage recipe

[E5 (Wang et al., 2022)](https://arxiv.org/pdf/2212.03533) set the pattern most embedding models follow:

1. **Contrastive pretraining** on hundreds of millions of noisy, naturally occurring pairs, with huge batches and in-batch negatives.
2. **Fine-tuning** on smaller, high-quality labelled datasets with mined hard negatives.

Two further details from E5:

- **Cleaning by consistency.** Train a first model on the noisy pairs, then keep only the pairs that model itself ranks highly. This cut 1.3 billion pairs to 270 million.
- **Prefixes.** Inputs are marked `query:` or `passage:`, because a short question and a long document that answers it are different kinds of text.

After stage one alone, E5 was the first model trained without labelled data to beat the classic keyword method BM25 on a standard retrieval benchmark, 42.9 against 41.7.

## What good embeddings look like

[SimCSE](https://arxiv.org/pdf/2104.08821) describes two properties:

| Property | Meaning | Driven by |
|---|---|---|
| Alignment | Positive pairs are close together | The numerator of the loss |
| Uniformity | Vectors are spread evenly over the space | Pushing negatives apart |

Both are needed. Perfect alignment alone is satisfied by mapping every text to the same point, which is useless. Negatives prevent that collapse.

![Diagram: three circles holding the same eight pairs of texts. In the first, all 16 texts sit at one point: pairs together, not spread out. In the second, the texts are evenly spaced but partners are far apart. In the third, partners sit side by side and the eight pairs are spread evenly round the circle](../../visuals/diagrams/theory/03-training/alignment-and-uniformity.svg)

Diagram: one matching pair (yellow) followed through three embeddings of the same 16 texts. Lines join partners. At one point, partners match perfectly but so does everything else, so a search cannot tell texts apart. Even spacing alone separates partners. The third circle has both properties. Positions are made up, and real embeddings have hundreds of dimensions, not two. Source: [embedding_model_training_diagrams.py](../../visuals/src/theory/03-training/embedding_model_training_diagrams.py).

## Matryoshka embeddings: one vector, many sizes

Long vectors are accurate but costly to store and search. [Matryoshka Representation Learning (Kusupati et al., 2022)](https://arxiv.org/pdf/2205.13147) trains a vector whose **first** $m$ numbers are themselves a good embedding, for several values of $m$.

- **How:** compute the loss on the first 8 numbers, the first 16, the first 32 and so on, and add the losses together.
- **Result:** the paper reports that the first $m$ dimensions are as accurate as a separately trained $m$-dimensional model.
- **Use:** shortlist candidates with a short prefix, then re-rank the shortlist with the full vector.

![Diagram: above, one vector of 2048 numbers with spans marking its first 8, first 16, first 32 and all 2048 numbers. Each span leads to its own loss and the losses join into a total. Below, eight documents are compared by a short prefix, three are shortlisted, and those three are put in a new order using their full vectors](../../visuals/diagrams/theory/03-training/matryoshka-prefixes.svg)

Diagram: every loss trains the first 8 numbers (yellow), and the top loss sees nothing else, so they learn to work alone. The sizes are from [the paper's](https://arxiv.org/pdf/2205.13147) 2048-number model; those between 32 and 2048 are left out, and the vector is not to scale there. In the search below, yellow is any short prefix, not always 8 numbers. The documents and their order are made up. Source: [embedding_model_training_diagrams.py](../../visuals/src/theory/03-training/embedding_model_training_diagrams.py).

```python
import numpy as np
rng = np.random.default_rng(0)
full = rng.normal(size=768)
short = full[:64]                              # keep the first 64 numbers
short = short / np.linalg.norm(short)          # re-normalise to unit length
print(full.nbytes, short.nbytes)               # 6144 512 bytes at 64-bit; 12x smaller
```

Truncating like this is intended for models trained the Matryoshka way. An ordinary embedding was never trained to make its first few numbers useful on their own.

## How embedding models are evaluated

The standard benchmark is [MTEB (Muennighoff et al., 2022)](https://arxiv.org/pdf/2210.07316): 8 kinds of task across 58 datasets, including retrieval, clustering, classification, re-ranking and sentence similarity.

Its main finding is a caution: no single model was best across all tasks. An embedding that excels at sentence similarity may be mediocre at retrieval.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Bi-encoder over cross-encoder | Vectors can be precomputed; search is fast | Less accurate; the two texts never interact inside the model |
| Larger batch | More negatives per query | Much more memory |
| Hard negatives | Sharper distinctions | Risk of unlabelled true answers among them |
| Longer vectors | More detail | More storage and slower search |
| Lower temperature | Stronger separation | Mistakes are punished very heavily, as the 5.85 in the example shows |

## Common confusions

- **An embedding model is not a chat model with the last step removed.** It is trained with a different loss, usually on a bidirectional encoder.
- **Token embeddings and text embeddings are different.** The [token embedding table](../01-foundations/tokenisation.md) inside an LLM maps each token to a vector. A text embedding summarises a whole passage.
- **Similarity is not truth.** A high score means "about the same thing" as defined by the training pairs. A statement and its negation share a topic, so they may still sit close together.
- **Vectors from different models cannot be compared.** Each model defines its own space.
- **"Negative" does not mean opposite.** It means any text that is not the labelled partner.

## Related concepts

- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Tokenisation](../01-foundations/tokenisation.md)
- [Transformer overview](../02-architecture/transformer-overview.md)
- [Fine-tuning and PEFT](fine-tuning-and-peft.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [Retrieval-augmented generation (RAG)](../05-capabilities/retrieval-augmented-generation.md)

## Sources

- [Representation Learning with Contrastive Predictive Coding (InfoNCE)](https://arxiv.org/pdf/1807.03748) (van den Oord et al., 2018)
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/pdf/1908.10084) (Reimers and Gurevych, 2019)
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/pdf/2004.04906) (Karpukhin et al., 2020)
- [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://arxiv.org/pdf/2104.08821) (Gao et al., 2021)
- [Text Embeddings by Weakly-Supervised Contrastive Pre-training (E5)](https://arxiv.org/pdf/2212.03533) (Wang et al., 2022)
- [Matryoshka Representation Learning](https://arxiv.org/pdf/2205.13147) (Kusupati et al., 2022)
- [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/pdf/2210.07316) (Muennighoff et al., 2022)
