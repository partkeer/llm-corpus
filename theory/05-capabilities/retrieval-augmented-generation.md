# Retrieval-augmented generation (RAG)

## In one sentence

Retrieval-augmented generation looks up relevant text in an external collection at question time and puts it into the model's prompt, so the answer is based on documents the model can read rather than only on what it memorised during training.

## Why it matters

- A model's weights are frozen at a training cut-off and never saw your private documents. Retrieval supplies both.
- Updating knowledge becomes editing an index, not retraining a model.
- Answers can point to their sources, which makes them checkable.
- It is a pipeline, and each stage can fail quietly. Most "the model got it wrong" complaints about RAG systems are really retrieval failures.

## Two kinds of memory

The term comes from [Lewis et al. (2020)](https://arxiv.org/pdf/2005.11401), who combined two stores of knowledge:

| | Parametric memory | Non-parametric memory |
|---|---|---|
| Where it lives | In the model's weights | In an external index of text |
| How it is written | Training | Adding or editing documents |
| How it is read | Implicitly, during generation | Explicitly, by a search step |
| Can you inspect it? | No | Yes: it is plain text |

Their system paired a 400-million-parameter generator with an index of 21 million Wikipedia passages, each 100 words long.

One experiment shows the point of the design. They built one index from 2016 Wikipedia and one from 2018, then asked who held various world-leader posts:

- With the matching index, the model answered 70% (2016) and 68% (2018) correctly.
- With the mismatched index, it scored 12% and 4%.

The model's knowledge was changed by swapping the index. No weights were touched.

Modern RAG is simpler than that paper's version. Lewis et al. fine-tuned the retriever's query encoder and the generator together. Today the usual approach leaves both frozen and joins them through the prompt, relying on [in-context learning](in-context-learning-and-prompting.md).

## The pipeline at a glance

**Offline, once per document (indexing):**

1. **Load** the documents and extract clean text.
2. **Chunk** them into passages.
3. **Embed** each chunk into a vector, and usually build a keyword index as well.
4. **Store** the vectors in a search index.

**Online, once per question:**

1. **Prepare the query** (optionally rewrite it).
2. **Retrieve** a few dozen candidate chunks quickly.
3. **Rerank** the candidates with a slower, more accurate model, and keep the best few.
4. **Assemble the prompt**: instructions, chunks, question.
5. **Generate** the answer, ideally with citations.

The sections below follow that order.

![Animation: a document chunked and stored in a vector index, then a question retrieving, reranking and assembling chunks into a prompt](../../visuals/gifs/theory/05-capabilities/rag-pipeline-flow.gif)

Animation: the two lists above as two lanes. On top, a document is split into chunks and each chunk is embedded and stored as a point in the index. Below, the question is embedded into the same space, its nearest chunks are retrieved, a reranker reorders them and keeps the best two, and the prompt is built from instructions, chunks and question. The chunks, the points and the reranker's order are illustrative, and a real system retrieves a few dozen candidates, not four. Source: [retrieval_augmented_generation.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation.py).

## Chunking

Documents are split because an embedding squeezes a whole text into one vector. The longer the text, the more detail is averaged away.

**Size is a trade-off.**

| Smaller chunks | Larger chunks |
|---|---|
| Each vector is about one thing, so matching is precise | Each chunk carries more surrounding context |
| A chunk may be meaningless on its own | The vector blurs several topics together |
| More chunks to store and search | Fewer chunks, but more tokens per retrieved chunk |

Measured results:

- [Bhat et al. (2025)](https://arxiv.org/pdf/2505.21700) found 64 to 128 tokens best when answers are short facts, and 512 to 1,024 tokens best when answers need broader context. There is no universal size.
- [Chroma's chunking evaluation](https://www.trychroma.com/research/evaluating-chunking) found that a simple recursive splitter (split on paragraphs, then sentences) at a chunk size of 200 with no overlap performed well. The setting of 800 tokens with 400 overlap, which OpenAI's file search documented as its default at the time, gave slightly below-average recall and the lowest scores on every other metric.
- Overlap (repeating the end of one chunk at the start of the next) guards against cutting a sentence in half, but it stores and retrieves the same text twice.

**The lost-context problem.** A chunk that reads "Revenue grew 3% over the previous quarter" does not say which company or which quarter. Three fixes:

| Fix | How it works | Source |
|---|---|---|
| Contextual retrieval | An LLM writes a short note (usually 50 to 100 tokens) placing each chunk in its document; the note is prepended before indexing | [Anthropic (2024)](https://www.anthropic.com/engineering/contextual-retrieval) |
| Late chunking | Run the embedding model over the whole document first, then pool the token vectors chunk by chunk, so each chunk vector has "seen" its surroundings | [Günther et al. (2024)](https://arxiv.org/pdf/2409.04701) |
| Propositions | Rewrite the text into self-contained single facts and index those | [Chen et al. (2023)](https://arxiv.org/pdf/2312.06648) |

A comparison by [Merola and Singh (2025)](https://arxiv.org/pdf/2504.19754) found contextual retrieval kept meaning better but cost more compute, while late chunking was cheaper but lost some relevance.

## Retrieval: finding candidates

### Sparse retrieval (BM25)

**BM25** scores a document by the query words it contains. It is "sparse" because a document is represented by its word counts, which are zero for almost every word in the vocabulary.

For each query word $t$ found in document $D$:

$$\text{score}(t, D) = \text{IDF}(t) \times \frac{tf}{tf + k_1\left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}$$

| Symbol | Meaning |
|---|---|
| $tf$ | How many times the word appears in the document |
| $\text{IDF}(t)$ | Inverse document frequency: larger for words that appear in few documents |
| $\lvert D \rvert$, $\text{avgdl}$ | This document's length and the average length |
| $k_1$ | How quickly repeats stop counting (typically 1.2 to 2) |
| $b$ | How strongly long documents are penalised (typically 0.5 to 0.8) |

The document's score is the sum over query words. Three ideas are packed in, all from [Robertson and Zaragoza (2009)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf):

1. **Rare words matter more.** Matching "E4071" says more than matching "the".
2. **Repeats saturate.** The fraction approaches 1 however large $tf$ gets, so the tenth mention adds far less than the first.
3. **Length is normalised.** A long document contains more words by chance, so its counts are scaled down.

![Diagram: two plots of the fraction in the BM25 formula against how often a word appears. On the left the curves for k1 of 1.2 and 2 rise steeply and then level off below 1, while plain counting climbs in a straight line. On the right the curve for a document three times the average length runs below the one for average length](../../visuals/diagrams/theory/05-capabilities/bm25-saturation.svg)

Diagram: the fraction in the formula, calculated for b = 0.75. On the left, the first mention of a word adds 0.45 and the tenth adds 0.01 (yellow, for k₁ = 1.2). A larger k₁ only slows the levelling off. On the right, k₁ is 1.2 for both lines, and the same count is worth less in a longer document. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

### Dense retrieval

**Dense retrieval** embeds the query and every chunk as vectors and returns the chunks whose vectors are closest to the query's. How those models are built is covered in [Embedding model training](../03-training/embedding-model-training.md).

Its strength is matching by meaning: "forgot my password" can find "recover login credentials" with no words in common.

### Neither wins everywhere

- On question-answering datasets with training data, a dense retriever beat BM25 by 9 to 19 points of top-20 accuracy ([Karpukhin et al., 2020](https://arxiv.org/pdf/2004.04906)).
- On [BEIR](https://arxiv.org/pdf/2104.08663), which tests 18 datasets the models were not trained on, that same dense model scored below BM25 on 17 of them. The authors' summary: BM25 "remains a strong baseline".
- BM25 finds exact identifiers (product codes, error numbers, names) that embeddings blur. Embeddings find paraphrases that BM25 cannot see.

### Hybrid search and reciprocal rank fusion

**Hybrid search** runs both and merges the results. The scores are on different scales, so the standard merge ignores scores and uses ranks. **Reciprocal rank fusion (RRF)**, from [Cormack et al. (2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), gives each document:

$$\text{RRF}(d) = \sum_{\text{each ranked list}} \frac{1}{k + \text{rank of } d \text{ in that list}}$$

with $k = 60$, a value the authors fixed in a pilot study and never tuned. A document near the top of either list scores well; a document near the top of both scores best.

![Diagram: two queries, each with a BM25 list on the left, a dense list on the right and the merged list between them. Every line into the merged list carries 1 divided by 60 plus the rank. For the error code, both methods find the right document and it comes first. For the forgotten password, BM25 misses it, the dense list has it first, and it comes second in the merged list](../../visuals/diagrams/theory/05-capabilities/rank-fusion.svg)

Diagram: the two queries that the code below runs. The right document (yellow) comes second for the password query although BM25 never found it. For the error code the two documents score exactly the same, because each is first in one list and second in the other. The code then keeps the BM25 order. Document names are shortened, and the scores are my sums. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

### In code: BM25, a dense stand-in and RRF

```python
import math, re
from collections import Counter
import numpy as np

docs = [
    "Error E4071 means the licence file has expired. Renew it in the admin console.",
    "Error E4017 means the disk is full. Delete old logs to free space.",
    "To recover forgotten login credentials, open the account page and choose the recovery link.",
    "Password rules: use at least twelve characters and one symbol.",
    "Reset the router by holding the power button for ten seconds.",
    "Invoices are emailed on the first working day of each month.",
]
STOP = set("the a an to of in on by for and is it my do how can i what does each at one use".split())
tokenise = lambda text: [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]
doc_tokens = [tokenise(doc) for doc in docs]

# --- Sparse retrieval: BM25, which scores exact word overlap ---
k1, b = 1.5, 0.75
N = len(docs)
avg_len = sum(len(t) for t in doc_tokens) / N
doc_freq = Counter(term for tokens in doc_tokens for term in set(tokens))

def bm25(query):
    scores = []
    for tokens in doc_tokens:
        tf, score = Counter(tokens), 0.0
        for term in tokenise(query):
            if tf[term] == 0:
                continue
            idf = math.log(1 + (N - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))  # rare words count more
            length_norm = 1 - b + b * len(tokens) / avg_len                          # long documents are damped
            score += idf * tf[term] / (tf[term] + k1 * length_norm)                  # repeats saturate
        scores.append(score)
    return np.array(scores)

# --- Dense retrieval: a TOY stand-in for a trained embedding model ---
# Words with the same meaning share a concept. Unknown words (such as error codes) get no vector.
CONCEPTS = [
    {"error", "fault", "problem"}, {"password", "credentials", "login"},
    {"reset", "recover", "recovery", "forgotten", "forgot"}, {"router", "wifi", "network"},
    {"invoice", "invoices", "bill", "billing"}, {"disk", "space", "storage", "logs"},
    {"licence", "expired", "renew"}, {"account", "admin", "console"},
]
def embed(text):
    v = np.array([sum(tok in concept for tok in tokenise(text)) for concept in CONCEPTS], dtype=float)
    return v / (np.linalg.norm(v) + 1e-9)                 # unit length, so a dot product is cosine similarity
doc_vectors = np.stack([embed(doc) for doc in docs])
dense = lambda query: doc_vectors @ embed(query)

# --- Hybrid: reciprocal rank fusion uses ranks only, so the two score scales never need to match ---
def ranked_list(scores):                                   # best first; documents scoring 0 are not returned
    return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
def rrf(*lists, k=60):
    fused = Counter()
    for ranked in lists:
        for rank, doc_id in enumerate(ranked, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return [doc_id for doc_id, _ in fused.most_common()]
place = lambda ranked, doc_id: f"#{ranked.index(doc_id) + 1}" if doc_id in ranked else "missed"

for query, target in [("what does error E4071 mean", 0), ("I forgot my password", 2)]:
    sparse, dense_list = ranked_list(bm25(query)), ranked_list(dense(query))
    hybrid = rrf(sparse, dense_list)
    print(f"{query!r}")
    print(f"  right document:  BM25 {place(sparse, target)}   dense {place(dense_list, target)}   hybrid {place(hybrid, target)}")
```

Output:

```
'what does error E4071 mean'
  right document:  BM25 #1   dense #2   hybrid #1
'I forgot my password'
  right document:  BM25 missed   dense #1   hybrid #2
```

Walking through it:

1. **The corpus** is six help-desk snippets. Two describe different error codes; one explains account recovery without using the word "password".
2. **`bm25`** implements the formula above. The IDF line adds 1 inside the logarithm so the weight is never negative.
3. **`embed`** is a deliberately crude stand-in for an embedding model: each vector counts how many words fall into each of eight hand-written concept groups. It shares two real properties with trained embeddings: synonyms land together, and an unfamiliar identifier such as `E4071` contributes nothing distinctive.
4. **`rrf`** adds $1/(60 + \text{rank})$ for each list a document appears in.
5. **First query.** BM25 matches the exact code and ranks the right document first. The dense stand-in only sees "an error" and prefers the wrong error document. Fusion recovers the right answer.
6. **Second query.** BM25 finds no shared words with the right document and misses it entirely. The dense stand-in ranks it first. Fusion places it second, behind the "Password rules" snippet, which both retrievers liked a little.
7. **The lesson of that second place.** Fusion gets the right document into the shortlist. Putting it at the top is the job of the reranker, described below.

This is an illustration with a hand-made vocabulary, not a benchmark. Measured on real data, [Anthropic](https://www.anthropic.com/engineering/contextual-retrieval) reported the share of questions where the right chunk was missing from the top 20:

| Setup | Failure rate |
|---|---|
| Baseline (ordinary chunks) | 5.7% |
| Contextual embeddings | 3.7% |
| Contextual embeddings + contextual BM25 | 2.9% |
| The above + reranking | 1.9% |

## Vector search at scale

Comparing the query with every stored vector is exact but slow once there are millions. **Approximate nearest neighbour (ANN)** indexes give up a little accuracy for a large speed-up. The accuracy measure is **recall@k**: of the true $k$ nearest vectors, what fraction did the index return?

| Index | Idea | Good for | Cost |
|---|---|---|---|
| Flat | Compare with everything | Small collections; the only exact option | Time grows with collection size |
| IVF (inverted file) | Cluster the vectors; search only the few clusters nearest the query | Large collections with limited memory | Misses neighbours that fall in unvisited clusters |
| HNSW | A layered graph linking each vector to its neighbours; walk the graph towards the query | Fast, accurate search when memory is plentiful | Extra memory for the links |
| PQ (product quantisation) | Compress each vector into a short code | Collections too large for memory | Distances become approximate |

![Diagram: the same 46 dots searched in two ways. On the left the map is cut into clusters, and only the two nearest the query are opened, so three of its four nearest dots are found and one in the next cluster is missed. On the right the dots form three layers of linked graphs, and a walk moves from a far dot at the top down to the dots around the query](../../visuals/diagrams/theory/05-capabilities/ivf-and-hnsw.svg)

Diagram: yellow marks the dots that the query is compared with, and the walk that finds them. The rings mark its four true nearest neighbours. IVF misses one because its cluster stays shut. HNSW can miss some too, though not here. The dots are made up, and far too few to show how much work is saved. IVF also compares the query with each cluster's centre, which is not drawn. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

Details worth knowing:

- **IVF.** The number of clusters searched is called `nprobe`. The [Faiss guidelines](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) suggest between $4\sqrt{N}$ and $16\sqrt{N}$ clusters for up to a million vectors.
- **HNSW.** [Malkov and Yashunin (2016)](https://arxiv.org/pdf/1603.09320) stack several graphs. The top layer has few nodes and long links for big jumps; lower layers have more nodes and shorter links for fine steps. Search starts at the top and descends, which gives search time that grows with the logarithm of the collection size. The parameter `M` is the number of links per vector.
- **HNSW memory.** Faiss gives $(4d + 8M)$ bytes per vector. For $d = 1{,}024$ and $M = 32$ that is 4,352 bytes, or about 435 GB for 100 million vectors (my arithmetic).
- **PQ.** The vector is cut into sub-vectors, and each is replaced by the number of its nearest entry in a small codebook ([Douze et al., 2024](https://arxiv.org/pdf/2401.08281)). A 1,024-dimension vector stored as 64 one-byte codes shrinks from 4,096 bytes to 64 (my arithmetic).
- **Simpler compression.** Storing each dimension as an 8-bit integer is 4 times smaller; storing only its sign is 32 times smaller. [Hugging Face's measurements](https://huggingface.co/blog/embedding-quantization) found sign-only vectors kept about 96% of retrieval quality when the top results were re-scored with the full-precision query. For 250 million 1,024-dimension vectors that is 30 GB instead of 954 GB.

### In code: the IVF trade-off

```python
import numpy as np

rng = np.random.default_rng(0)
n, d, n_lists, k = 20_000, 32, 100, 10

# Stand-in for document embeddings: 200 loose topics, unit-length vectors.
topics = rng.normal(size=(200, d))
vectors = topics[rng.integers(0, 200, n)] + 1.0 * rng.normal(size=(n, d))
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
queries = vectors[rng.choice(n, 200, replace=False)] + 0.05 * rng.normal(size=(200, d))
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

# Exact search: compare every query with every vector. This is the ground truth.
exact = np.argsort(-(queries @ vectors.T), axis=1)[:, :k]

# Build the index: k-means splits the vectors into n_lists clusters ("inverted lists").
centroids = vectors[rng.choice(n, n_lists, replace=False)].copy()
for _ in range(10):
    assign = np.argmax(vectors @ centroids.T, axis=1)          # nearest centroid for every vector
    for c in range(n_lists):
        members = vectors[assign == c]
        if len(members):
            centroids[c] = members.mean(axis=0) / np.linalg.norm(members.mean(axis=0))
assign = np.argmax(vectors @ centroids.T, axis=1)
lists = [np.where(assign == c)[0] for c in range(n_lists)]

# Search: visit only the nprobe clusters whose centroids are closest to the query.
print("nprobe   vectors compared   recall@10")
for nprobe in [1, 2, 4, 8, 16, 100]:
    hits = compared = 0
    for q, truth in zip(queries, exact):
        nearest_lists = np.argsort(-(centroids @ q))[:nprobe]
        candidates = np.concatenate([lists[c] for c in nearest_lists])
        top = candidates[np.argsort(-(vectors[candidates] @ q))[:k]]
        hits += len(set(top) & set(truth)); compared += len(candidates)
    print(f"{nprobe:6d}   {compared / len(queries) / n:15.1%}   {hits / (len(queries) * k):9.3f}")
```

Output:

```
nprobe   vectors compared   recall@10
     1              1.1%       0.719
     2              2.1%       0.806
     4              4.1%       0.872
     8              8.1%       0.929
    16             16.1%       0.968
   100            100.0%       1.000
```

Walking through it:

1. **The data** is 20,000 synthetic vectors grouped loosely around 200 topics, standing in for chunk embeddings.
2. **`exact`** is the brute-force answer: every query against every vector.
3. **The k-means loop** moves 100 centroids to the middle of their members, ten times. Each vector then belongs to the list of its nearest centroid.
4. **Search** ranks the centroids, opens the nearest `nprobe` lists and compares the query only with vectors inside them.
5. **Results.** Opening one list looks at 1.1% of the vectors and finds 72% of the true top ten. Opening 16 lists looks at 16% and finds 97%. Opening all 100 is exact search again.

The exact numbers depend on this synthetic data. The shape is general: recall climbs quickly at first, and the last few per cent cost the most.

## Reranking

Retrieval is built for speed, so it compares precomputed vectors. A **reranker** is slower and sharper: it reads the query and one candidate together and outputs a relevance score. This is the cross-encoder described in [Embedding model training](../03-training/embedding-model-training.md).

The standard pattern is two stages:

1. Retrieve many candidates cheaply (Anthropic's test used 150).
2. Rerank them and keep a few (they kept 20).

Evidence:

- [Nogueira and Cho (2019)](https://arxiv.org/pdf/1901.04085) introduced BERT reranking and beat the previous best on a major passage-ranking benchmark by 27% relative.
- In BEIR, BM25 followed by a cross-encoder was the best system overall, beating plain BM25 on 16 of 18 datasets.
- The price is latency. BEIR measured about 450 ms on a GPU for the rerank pipeline against 14 ms for a dense retriever.

**Late interaction** sits between the two. [ColBERT (Khattab and Zaharia, 2020)](https://arxiv.org/pdf/2004.12832) keeps one vector per token instead of one per passage, and scores by matching each query token to its best document token. Documents can still be encoded in advance, but the index is much larger: 20 GB against 3 GB for a single-vector model in BEIR's table.

![Diagram: three designs side by side. In a bi-encoder, the query and the passage pass through encoders separately, and only their two finished vectors are compared. In late interaction they are also encoded separately, but every query token is matched with one passage token. In a cross-encoder, both texts go through one encoder together. Search gets slower and judgement sharper from left to right](../../visuals/diagrams/theory/05-capabilities/encoders-compared.svg)

Diagram: yellow marks where the query and the passage first meet. The bi-encoder and late interaction encode passages in advance (dashed), so a search only compares vectors. In late interaction each query token is matched with its best passage token, and the matches add up to the score. A cross-encoder must read every pair afresh. Links within each text are left out. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

## Improving the query

Users' questions are often poor search queries: short, vague or dependent on earlier turns.

| Technique | What it does | Source |
|---|---|---|
| Query rewriting | An LLM turns the question into a better search query | [Ma et al. (2023)](https://arxiv.org/abs/2305.14283) |
| HyDE | An LLM writes a made-up answer; that text is embedded and used as the query, because an answer resembles the target passage more than a question does | [Gao et al. (2022)](https://arxiv.org/pdf/2212.10496) |
| Multi-step retrieval | Retrieve, reason a step, retrieve again using what was just learned | [Trivedi et al. (2022)](https://arxiv.org/abs/2212.10509) |

Multi-step retrieval matters for questions such as "Where was the director of this film born?": the second search cannot be written until the first has found the director.

## Assembling the prompt

**More chunks is not always better.**

- [Jin et al. (2024)](https://arxiv.org/pdf/2410.05983) found that answer quality rises and then falls as more passages are added. The damage comes from "hard negatives": passages that look relevant but are not. Better retrievers produce more convincing ones.
- [Liu et al. (2023)](https://arxiv.org/pdf/2307.03172) found that going beyond 20 retrieved documents improved accuracy by only about 1 to 1.5 points, although the retriever was still finding more relevant material.
- Position matters. Models use the start and end of a long context best, so Jin et al. suggest placing the highest-scoring passages at the two ends.

**Practical layout**, following the vendor guidance in [In-context learning and prompting](in-context-learning-and-prompting.md):

1. Wrap each chunk in clear delimiters with its source and an identifier.
2. Put the chunks before the question.
3. Instruct the model to answer only from the chunks, to say so when they do not contain the answer, and to cite identifiers.
4. For long material, ask the model to quote the relevant passages first and then answer, as [Anthropic's guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) suggests.

## Grounding and its limits

**Grounding** means the answer's claims are supported by the retrieved text. Retrieval makes grounding possible; it does not guarantee it.

| Finding | Source |
|---|---|
| Even the best models tested lacked complete citation support half the time on one long-answer benchmark | [Gao et al. (2023)](https://arxiv.org/pdf/2305.14627) |
| In an audit of four AI search engines, 51.5% of generated sentences were fully supported by their citations, and 74.5% of citations supported their sentence | [Liu et al. (2023)](https://arxiv.org/pdf/2304.09848) |
| Commercial legal research tools built on RAG, some marketed as hallucination-free, hallucinated between 17% and 33% of the time | [Magesh et al. (2024)](https://arxiv.org/abs/2405.20362) |

Why a model with the right text in front of it still goes wrong:

- **Knowledge conflicts.** When a passage contradicts what the model memorised, it may stick with its memory ([Longpre et al., 2021](https://arxiv.org/pdf/2109.05052)). Later work found two behaviours side by side: LLMs readily follow external evidence that is coherent and convincing, even against their memory, yet when shown mixed evidence they favour the part that agrees with what they already believed ([Xie et al., 2023](https://arxiv.org/pdf/2305.13300)).
- **Nothing relevant was retrieved**, and the model answers anyway from memory.
- **Prompt injection.** Retrieved text is untrusted input. A document can contain instructions aimed at the model, a risk described as indirect prompt injection by [Greshake et al. (2023)](https://arxiv.org/pdf/2302.12173).

## Evaluating a RAG system

Measure the two halves separately. A good answer from bad retrieval is luck; a bad answer from good retrieval is a generation problem.

**Retrieval metrics** (they need a set of questions with known relevant chunks):

| Metric | Question it answers |
|---|---|
| Recall@k | Is the right chunk somewhere in the top $k$? |
| MRR (mean reciprocal rank) | How near the top is the first right chunk? |
| nDCG@k | Are the most relevant chunks ranked highest? Rewards good ordering, not just presence |

**Generation metrics**, as defined in [Ragas (Es et al., 2023)](https://arxiv.org/pdf/2309.15217):

| Metric | Question it answers |
|---|---|
| Faithfulness | Is every claim in the answer supported by the retrieved context? |
| Answer relevance | Does the answer address the question that was asked? |
| Context relevance | Did the retrieved context contain only what was needed? |

[Barnett et al. (2024)](https://arxiv.org/html/2401.05856) catalogued seven places a RAG system fails, from three real deployments:

1. **Missing content**: the answer is not in the documents at all.
2. **Missed the top ranked**: the answer is indexed but ranked too low to be returned.
3. **Not in context**: it was retrieved but dropped when the prompt was assembled.
4. **Not extracted**: it was in the prompt but the model did not use it.
5. **Wrong format**: the model ignored the requested output format.
6. **Incorrect specificity**: the answer is too general or too detailed.
7. **Incomplete**: part of the available answer was left out.

Points 1 to 3 are retrieval problems. Points 4 to 7 are generation problems.

![Diagram: a pipeline from question through retrieval, prompt assembly and generation to the answer, with the seven failures pinned to its stages. Missing content belongs to the documents, missed the top ranked to retrieval and not in context to assembly. Not extracted and wrong format belong to generation, and incorrect specificity and incomplete to the answer. A dashed line separates the first three from the rest](../../visuals/diagrams/theory/05-capabilities/seven-failure-points.svg)

Diagram: the seven failures, each at the stage where it happens. To tell the two kinds apart, look at the prompt that the model received (yellow). If the right text is not there, the fault lies to the left. If it is, the fault lies to the right. The stage given to each failure is my reading of its description in the paper. Source: [retrieval_augmented_generation_diagrams.py](../../visuals/src/theory/05-capabilities/retrieval_augmented_generation_diagrams.py).

## What one vector cannot do

A single embedding per chunk has a mathematical ceiling. [Weller et al. (2025)](https://arxiv.org/pdf/2508.21038) show that the number of different top-$k$ result sets an embedding model can ever return is limited by its dimension.

They built a test, LIMIT, with trivially simple queries ("Who likes quokkas?") but many possible combinations of right answers:

- State-of-the-art embedding models struggled to reach 20% recall@100.
- BM25 reached 93.6% recall@100 on the same test.
- Multi-vector (late interaction) models did much better than single-vector ones, without solving it.

This is a designed stress test, not typical usage. It is a strong argument for keeping a keyword retriever and a reranker alongside embeddings.

## RAG, long context or fine-tuning?

Context windows are now large enough to hold whole document sets, which raises the question of whether retrieval is needed at all.

| | RAG | Put everything in the context | Fine-tune |
|---|---|---|---|
| Knowledge size | Effectively unlimited | Limited by the context window | Limited by what training can absorb |
| Cost per request | Low: only a few chunks are read | High: everything is read every time (caching helps) | Low |
| Updating | Edit the index | Edit the prompt | Retrain |
| Sources citable | Yes | Yes | No |
| Main risk | Retrieval misses | Cost, and accuracy falling as context grows | Stale or blended facts |

What the comparisons found:

- [Li et al. (2024)](https://arxiv.org/pdf/2407.16833): given enough budget, long context beat RAG on average (by 7.6% with one model and 13.1% with another), but RAG was far cheaper. The two gave identical answers on 63% of questions. Their hybrid sends a question to RAG first and falls back to long context only if the model says the chunks cannot answer it, cutting cost by 39% to 65%.
- [LaRA (Li et al., 2025)](https://arxiv.org/pdf/2502.09977): no consistent winner; it depends on model size, task type and context length.
- [Anthropic's rule of thumb](https://www.anthropic.com/engineering/contextual-retrieval): under about 200,000 tokens (roughly 500 pages), skip RAG and put the whole knowledge base in the prompt, with [prompt caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) to control cost.

Fine-tuning answers a different need. It changes how a model behaves (style, format, a skill) rather than supplying facts to cite. See [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md).

## Beyond one retrieval step

The basic pipeline retrieves once, always, with the user's question. Several lines of work relax that.

| Approach | Idea | Source |
|---|---|---|
| Self-RAG | The model is trained to emit special tokens deciding whether to retrieve and judging whether each passage is relevant and supports its answer | [Asai et al. (2023)](https://arxiv.org/pdf/2310.11511) |
| Corrective RAG | A small evaluator grades the retrieved documents; if they are poor, fall back to web search | [Yan et al. (2024)](https://arxiv.org/pdf/2401.15884) |
| FLARE | While writing a long answer, retrieve again whenever the upcoming sentence looks low-confidence | [Jiang et al. (2023)](https://arxiv.org/pdf/2305.06983) |
| GraphRAG | Build a graph of entities and pre-written summaries of related groups, to answer "what are the main themes?" questions that no single chunk can answer | [Edge et al. (2024)](https://arxiv.org/pdf/2404.16130) |
| RAPTOR | Build a tree of summaries over the chunks and retrieve at several levels of detail | [Sarthi et al. (2024)](https://arxiv.org/pdf/2401.18059) |

**Agentic search** hands the whole loop to the model. Instead of a fixed pipeline, the model is given search tools (keyword search, file reading, sometimes a vector index) and decides what to look up, reads the results and searches again. A [2026 survey](https://arxiv.org/abs/2611.30181) treats this as its own paradigm.

Whether agents still need a vector index is an open, actively tested question:

- [Sen et al. (2026)](https://arxiv.org/abs/2605.15184) compared keyword search (grep) with vector search inside several agent tools on a conversation-memory benchmark. Grep was generally more accurate when results were returned directly, but the ranking flipped in half the cases when results were delivered as files. Their conclusion is that the surrounding agent tooling matters as much as the retrieval method.
- [Oskooei et al. (2026)](https://arxiv.org/abs/2608.01507) compared a semantic-index agent with a deep exploring agent on questions about code repositories. The semantic approach answered 65.2% correctly against 46.2%, at less than half the cost per correct answer. The authors note this is one benchmark, four models and Python only.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Smaller chunks | Precise matching | Lost context; more vectors |
| Hybrid over dense only | Catches both paraphrases and exact identifiers | Two indexes to maintain |
| Adding a reranker | Better ordering of the shortlist | Hundreds of milliseconds of latency |
| ANN over exact search | Much faster on large collections | Some true neighbours are missed |
| Compressed vectors | Far less memory | Slightly lower recall unless re-scored |
| More chunks in the prompt | Higher chance the answer is present | More tokens, more distractors |
| Agentic search | Handles multi-step questions | More model calls; harder to predict cost |

## Common confusions

- **RAG does not teach the model anything.** The weights are unchanged. The model reads the chunks for one request and forgets them.
- **RAG is not the same as vector search.** Retrieval can be keyword search, a database query, a web search or a file listing. Vectors are one option.
- **Retrieval does not eliminate hallucination.** It reduces it when retrieval succeeds and the model stays faithful. The citation audits above show how often that fails.
- **A citation is not proof.** A model can attach a real source to a claim the source does not make. Citations make checking possible; they do not do the checking.
- **A higher similarity score is not higher truth.** Similarity means "about the same thing". A passage stating the opposite of the right answer is on-topic too.
- **A bigger context window does not make retrieval obsolete.** Reading everything on every request is expensive, and accuracy declines as contexts grow.
- **Embedding models and generator models are separate.** Changing the embedding model means re-embedding the whole collection, because vectors from different models are not comparable.

## Related concepts

- [In-context learning and prompting](in-context-learning-and-prompting.md): why text in the prompt changes the answer
- [Embedding model training](../03-training/embedding-model-training.md): how the vectors used for dense retrieval are learned
- [Encoder, decoder and encoder-decoder models](../02-architecture/encoder-decoder-models.md): encoder-only models such as BERT underlie many embedding and reranking models
- [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md): the alternative that changes the weights
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): what makes long, repeated contexts affordable
- [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md): the same idea as vector compression, applied to model weights
- [Tool use and function calling](tool-use-and-function-calling.md): retrieval offered to the model as a tool it can choose to call
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): how the retrieval and faithfulness metrics are computed and validated
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): retrieved documents as a route for indirect prompt injection
- [Context window behaviour](../02-architecture/context-window-behaviour.md): long context as the alternative to retrieval.
- [Hallucination](hallucination.md): what grounding reduces and what it does not.

## Sources

- [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (Robertson and Zaragoza, 2009)
- [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (Cormack et al., 2009)
- [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/pdf/1603.09320) (Malkov and Yashunin, 2016)
- [Passage Re-ranking with BERT](https://arxiv.org/pdf/1901.04085) (Nogueira and Cho, 2019)
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/pdf/2004.04906) (Karpukhin et al., 2020)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/pdf/2004.12832) (Khattab and Zaharia, 2020)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/pdf/2005.11401) (Lewis et al., 2020)
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/pdf/2104.08663) (Thakur et al., 2021)
- [Entity-Based Knowledge Conflicts in Question Answering](https://arxiv.org/pdf/2109.05052) (Longpre et al., 2021)
- [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/pdf/2212.10496) (Gao et al., 2022)
- [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509) (Trivedi et al., 2022)
- [Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/pdf/2302.12173) (Greshake et al., 2023)
- [Evaluating Verifiability in Generative Search Engines](https://arxiv.org/pdf/2304.09848) (Liu et al., 2023)
- [Active Retrieval Augmented Generation (FLARE)](https://arxiv.org/pdf/2305.06983) (Jiang et al., 2023)
- [Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts](https://arxiv.org/pdf/2305.13300) (Xie et al., 2023)
- [Query Rewriting for Retrieval-Augmented Large Language Models](https://arxiv.org/abs/2305.14283) (Ma et al., 2023)
- [Enabling Large Language Models to Generate Text with Citations (ALCE)](https://arxiv.org/pdf/2305.14627) (Gao et al., 2023)
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/pdf/2307.03172) (Liu et al., 2023)
- [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/pdf/2309.15217) (Es et al., 2023)
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/pdf/2310.11511) (Asai et al., 2023)
- [Dense X Retrieval: What Retrieval Granularity Should We Use?](https://arxiv.org/pdf/2312.06648) (Chen et al., 2023)
- [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/html/2401.05856) (Barnett et al., 2024)
- [The Faiss Library](https://arxiv.org/pdf/2401.08281) (Douze et al., 2024)
- [Corrective Retrieval Augmented Generation](https://arxiv.org/pdf/2401.15884) (Yan et al., 2024)
- [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/pdf/2401.18059) (Sarthi et al., 2024)
- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/pdf/2404.16130) (Edge et al., 2024)
- [Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools](https://arxiv.org/abs/2405.20362) (Magesh et al., 2024)
- [Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach](https://arxiv.org/pdf/2407.16833) (Li et al., 2024)
- [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/pdf/2409.04701) (Günther et al., 2024)
- [Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG](https://arxiv.org/pdf/2410.05983) (Jin et al., 2024)
- [Introducing Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) (Anthropic, 2024)
- [Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking) (Chroma, 2024)
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization) (Hugging Face, 2024)
- [Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) (Faiss wiki)
- [LaRA: Benchmarking Retrieval-Augmented Generation and Long-Context LLMs](https://arxiv.org/pdf/2502.09977) (Li et al., 2025)
- [Reconstructing Context: Evaluating Advanced Chunking Strategies for Retrieval-Augmented Generation](https://arxiv.org/pdf/2504.19754) (Merola and Singh, 2025)
- [Rethinking Chunk Size for Long-Document Retrieval: A Multi-Dataset Analysis](https://arxiv.org/pdf/2505.21700) (Bhat et al., 2025)
- [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/pdf/2508.21038) (Weller et al., 2025)
- [Is Grep All You Need? How Agent Harnesses Reshape Agentic Search](https://arxiv.org/abs/2605.15184) (Sen et al., 2026)
- [Deep Agentic Search for Repository-Level Code Question Answering: An Empirical Study](https://arxiv.org/abs/2608.01507) (Oskooei et al., 2026)
- [Retrieval-Augmented Generation in the Agentic Era: Tradition, Present, and Prospect](https://arxiv.org/abs/2611.30181) (Tang et al., 2026)
