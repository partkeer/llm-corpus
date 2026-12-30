# The pretraining data pipeline

## In one sentence

Before a model sees a single token, raw web pages, books and code are collected, cleaned, filtered, de-duplicated and blended into a training corpus, and most of the raw material is thrown away along the way.

## Why it matters

- The model can only learn what is in its data. Data quality decisions shape the model as much as architecture does.
- Raw web text is mostly unusable: menus, adverts, spam and endless copies of the same page.
- Duplicates waste compute and make the model memorise text word for word.
- Test questions that leak into training data make benchmark scores untrustworthy.

## Where the text comes from

The largest single source is usually [Common Crawl](https://commoncrawl.org/overview), a free public archive of web pages that has been collected regularly since 2008 and now holds petabytes of data.

Web text is then blended with smaller, cleaner sources. Two published mixes:

| Source | [GPT-3 (2020)](https://arxiv.org/pdf/2005.14165) share of training | Source | [LLaMA (2023)](https://arxiv.org/pdf/2302.13971) share of training |
|---|---|---|---|
| Common Crawl (filtered) | 60% | CommonCrawl | 67% |
| WebText2 | 22% | C4 | 15% |
| Books1 | 8% | GitHub | 4.5% |
| Books2 | 8% | Wikipedia | 4.5% |
| Wikipedia | 3% | Books | 4.5% |
| | | ArXiv | 2.5% |
| | | StackExchange | 2% |

Corpus sizes have grown quickly:

| Corpus or model | Size | Source |
|---|---|---|
| GPT-3 training run | 300 billion tokens seen | [Brown et al. (2020)](https://arxiv.org/pdf/2005.14165) |
| The Pile | 825 GiB of English text, 22 datasets | [Gao et al. (2020)](https://arxiv.org/pdf/2101.00027) |
| LLaMA | 1.4 trillion tokens | [Touvron et al. (2023)](https://arxiv.org/pdf/2302.13971) |
| Dolma | 3 trillion tokens, 6 sources | [Soldaini et al. (2024)](https://arxiv.org/pdf/2402.00159) |
| RefinedWeb | About 5 trillion tokens | [Penedo et al. (2023)](https://arxiv.org/pdf/2306.01116) |
| FineWeb | 15 trillion tokens from 96 Common Crawl snapshots | [Penedo et al. (2024)](https://arxiv.org/pdf/2406.17557) |
| Llama 3 | About 15 trillion tokens | [Meta (2024)](https://arxiv.org/pdf/2407.21783) |

## The pipeline, step by step

### 1. Extract the text

A web page is HTML: markup, scripts, navigation bars. The first job is to pull out the main body text.

The choice of extraction tool matters. [FineWeb](https://arxiv.org/pdf/2406.17557) found that extracting text itself from the raw archive files gave a better model than using Common Crawl's ready-made text files.

### 2. Identify the language

A small, fast classifier labels each page with its language.

- [CCNet](https://arxiv.org/pdf/1911.00359) uses the fastText classifier and discards any page whose top language scores below 0.5.
- [FineWeb](https://arxiv.org/pdf/2406.17557) keeps English pages scoring at least 0.65.
- For an English corpus, this step alone removes around half of Common Crawl ([RefinedWeb](https://arxiv.org/pdf/2306.01116)).

### 3. Filter for quality

Two families of filter are used, usually together.

| Type | How it works | Example |
|---|---|---|
| Heuristic rules | Cheap hand-written tests on the text | Drop documents where too few lines end in punctuation, or too many characters sit in repeated lines ([FineWeb](https://arxiv.org/pdf/2406.17557)) |
| Model-based | A small model scores each document | Split documents into head, middle and tail by the perplexity of a small language model trained on a trusted source ([CCNet](https://arxiv.org/pdf/1911.00359)) |

A newer pattern is to have a large LLM grade a sample of pages, then train a small classifier to imitate those grades across the whole corpus.

- [Llama 3](https://arxiv.org/pdf/2407.21783) used its predecessor's chat model to label documents for quality, then trained smaller classifiers on those labels.
- [FineWeb-Edu](https://arxiv.org/pdf/2406.17557) had Llama-3-70B score 460,000 pages for educational value, then trained a classifier on the scores. The result is a 1.3-trillion-token subset.

### 4. Remove duplicates

The web repeats itself: mirrors, reposts, templates, legal boilerplate. In CCNet's processing, duplicated paragraphs made up [70% of the text](https://arxiv.org/pdf/1911.00359).

De-duplication happens at several levels:

| Level | Method | Example |
|---|---|---|
| URL | Keep one copy per web address | Removes 53.2% of documents in [Dolma](https://arxiv.org/pdf/2402.00159). [Llama 3](https://arxiv.org/pdf/2407.21783) keeps the most recent version of each page. |
| Exact paragraph | Hash each normalised paragraph and drop repeats | [CCNet](https://arxiv.org/pdf/1911.00359) lower-cases, strips punctuation and uses the first 64 bits of a SHA-1 hash |
| Exact substring | Find long runs of identical tokens | Runs longer than 50 tokens removed in [RefinedWeb](https://arxiv.org/pdf/2306.01116) |
| Near-duplicate document | MinHash (explained below) | [FineWeb](https://arxiv.org/pdf/2406.17557), [Llama 3](https://arxiv.org/pdf/2407.21783) |
| Line | Drop lines that recur very often | Lines appearing more than 6 times per 30 million documents in [Llama 3](https://arxiv.org/pdf/2407.21783) |

### 5. Remove unsafe and personal content

- [Dolma](https://arxiv.org/pdf/2402.00159) finds email addresses, IP addresses and phone numbers with pattern matching. Documents with a few matches have them replaced by placeholder tokens; documents with many are dropped.
- [Llama 3](https://arxiv.org/pdf/2407.21783) removes whole domains known to hold large amounts of personal information or adult content.

### 6. Mix, shuffle and tokenise

The surviving sources are blended in chosen proportions. Small, high-quality sources are often repeated: in GPT-3's training, Wikipedia was seen about 3.4 times while Common Crawl was seen less than once ([Brown et al. (2020)](https://arxiv.org/pdf/2005.14165)).

[Llama 3's](https://arxiv.org/pdf/2407.21783) final mix was roughly 50% general knowledge, 25% mathematics and reasoning, 17% code and 8% multilingual text.

The text is then [tokenised](../01-foundations/tokenisation.md), shuffled and cut into fixed-length sequences.

## How much gets thrown away

| Pipeline | What survives | Source |
|---|---|---|
| GPT-3's Common Crawl filtering | 45 TB of compressed text reduced to 570 GB | [Brown et al. (2020)](https://arxiv.org/pdf/2005.14165) |
| RefinedWeb | Nearly 90% of documents removed: about 50% for not being English, 24% for low quality and 12% as duplicates | [Penedo et al. (2023)](https://arxiv.org/pdf/2306.01116) |

The RefinedWeb figures are shares of the original total, although the paper's caption says "24% of remaining". The chart in [Figure 2](https://arxiv.org/pdf/2306.01116) shows 47.5% left after the language filter, 23.3% after quality filtering and 11.7% after removing duplicates. So each of the last two steps roughly halves what is left.

![Diagram: nine horizontal bars, one per step of the RefinedWeb pipeline. The share of Common Crawl that is kept shrinks from 100% to 11.67%. The language filter takes away the largest piece, from 96.31% down to 47.51%.](../../visuals/diagrams/theory/03-training/refinedweb-funnel.svg)

Diagram: what is left of Common Crawl after each step. The language filter removes the most (yellow), and under an eighth survives the last step. The paper counts documents for the first steps and tokens after that, so the drop from the fourth bar to the fifth mixes two units. The shares are printed in the chart of [Figure 2](https://arxiv.org/pdf/2306.01116). Source: [pretraining_data_pipeline_diagrams.py](../../visuals/src/theory/03-training/pretraining_data_pipeline_diagrams.py).

## Near-duplicate detection in detail

Exact hashing misses pages that differ by one word. Near-duplicate detection works on overlapping word runs instead.

1. Break each document into **shingles**: every run of $n$ consecutive words.
2. Measure overlap with **Jaccard similarity**: shared shingles divided by all shingles.

```python
def shingles(text, n=3):
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}   # every run of n words

def jaccard(a, b):
    return len(a & b) / len(a | b)                 # shared pieces / all pieces

a = "the quick brown fox jumps over the lazy dog near the river bank"
b = "the quick brown fox jumps over the lazy dog near the old river bank"
c = "a transformer is a neural network built around the attention mechanism"

print(round(jaccard(shingles(a), shingles(b)), 2))   # 0.64: near-duplicates
print(round(jaccard(shingles(a), shingles(c)), 2))   # 0.0:  unrelated
```

Comparing every pair of billions of documents this way is impossible. **MinHash** is the shortcut:

1. Apply a hash function to all of a document's shingles and keep only the smallest value.
2. Repeat with many different hash functions. The resulting list of minimums is the document's signature.
3. Two documents agree on any one minimum with probability equal to their Jaccard similarity.
4. Group the signature into buckets. Documents that match on a whole bucket are treated as duplicates.

[FineWeb](https://arxiv.org/pdf/2406.17557) uses 5-word shingles and 112 hash functions in 14 buckets of 8. The chance that two documents with similarity $s$ are caught is $1 - (1 - s^8)^{14}$.

![Diagram: top, two pages that are the same except for one extra word, with 27 of their 36 five-word shingles in common. Bottom left, their signatures compared: 14 columns of 8 cells, two of which match in every cell. Bottom right, an S-shaped curve of the chance of being flagged, which passes 5% at similarity 0.5, 77% at 0.75 and 92% at 0.8.](../../visuals/diagrams/theory/03-training/minhash-buckets.svg)

Diagram: one extra word changes a quarter of the shingles, yet most minimums stay the same. A single bucket with all 8 equal (yellow) is enough to flag the pair, and here there happen to be two. The pages are the example above, made longer so that their similarity is exactly 0.75. The hash values are random numbers, so another draw would match in other places. Source: [pretraining_data_pipeline_diagrams.py](../../visuals/src/theory/03-training/pretraining_data_pipeline_diagrams.py).

Worked values from that formula:

| Similarity $s$ | Chance of being flagged |
|---|---|
| 0.5 | 5% |
| 0.75 | 77% |
| 0.8 | 92% |
| 0.9 | Almost 100% |

## What the evidence says

- **De-duplication reduces memorisation.** Models trained on de-duplicated data emitted memorised training text about 10 times less often, with no loss in perplexity ([Lee et al. (2021)](https://arxiv.org/pdf/2107.06499)).
- **Clean web data alone can be enough.** Models trained on RefinedWeb matched or beat models trained on curated mixes such as The Pile ([Penedo et al. (2023)](https://arxiv.org/pdf/2306.01116)).
- **More de-duplication is not always better.** FineWeb found that de-duplicating across all crawl snapshots at once removed up to 90% of older snapshots and gave little benefit. The data that was kept from old snapshots turned out to be lower quality than what was removed. De-duplicating each snapshot separately worked better ([Penedo et al. (2024)](https://arxiv.org/pdf/2406.17557)).
- **Filters compound.** Dolma's tests showed quality filtering, content filtering and paragraph de-duplication each added to the gain from the others ([Soldaini et al. (2024)](https://arxiv.org/pdf/2402.00159)).

## Trade-offs

| Decision | Gain | Cost |
|---|---|---|
| Stricter quality filters | Better text per token | Fewer tokens; risk of removing dialects, informal or unusual writing |
| Aggressive de-duplication | Less memorisation and wasted compute | Can discard good pages and keep poor ones, as FineWeb found |
| Model-based filtering | Captures quality that rules miss | Inherits the tastes and blind spots of the grading model |
| Repeating small clean sources | More weight on good data | More memorisation of those sources |

## Contamination

If benchmark test questions appear in the training data, the model may have memorised the answers.

- The GPT-3 team tried to remove such overlaps, but a bug in the filtering left some in. Retraining was too expensive, so they measured the effect instead ([Brown et al. (2020)](https://arxiv.org/pdf/2005.14165)).
- [Lee et al. (2021)](https://arxiv.org/pdf/2107.06499) found that over 4% of the C4 validation set had near-duplicates in its own training set.

## Common confusions

- **"Trained on the internet" is misleading.** A filtered minority of crawled text is used, and the filter choices are deliberate.
- **Tokens in the corpus are not the same as tokens seen.** GPT-3's Common Crawl portion held 410 billion tokens, but the whole run saw only 300 billion tokens, so much of it was never used.
- **De-duplication is not one operation.** URL, paragraph, line and fuzzy document methods catch different kinds of repetition.
- **Quality classifiers define "quality".** A filter trained to prefer Wikipedia-like or educational text shifts what the model is good at.

## Related concepts

- [Tokenisation](../01-foundations/tokenisation.md)
- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Scaling laws](scaling-laws.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): what happens when test sets leak into training data
- [Memorisation and privacy](../08-safety/memorisation-and-privacy.md): what deduplication and personal-data removal protect against
- [Watermarking and provenance](../08-safety/watermarking-and-provenance.md): detecting machine-written text before it enters a training set

## Sources

- [Common Crawl overview](https://commoncrawl.org/overview)
- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/pdf/2005.14165) (Brown et al., 2020)
- [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/pdf/2101.00027) (Gao et al., 2020)
- [CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/pdf/1911.00359) (Wenzek et al., 2019)
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/pdf/2107.06499) (Lee et al., 2021)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
- [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/pdf/2306.01116) (Penedo et al., 2023)
- [Dolma: an Open Corpus of Three Trillion Tokens](https://arxiv.org/pdf/2402.00159) (Soldaini et al., 2024)
- [The FineWeb Datasets](https://arxiv.org/pdf/2406.17557) (Penedo et al., 2024)
- [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783) (Meta, 2024)
