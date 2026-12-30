# Intrinsic metrics

## In one sentence

An intrinsic metric scores a language model on the one thing it was trained to do, assign high probability to real text, and every such score (loss, perplexity, bits per byte, compression ratio) is the same total log-probability divided by a different count.

## Why it matters

- Every training run is steered by an intrinsic metric. The loss curve is one.
- They are cheap and exact: no prompts, no graders, no sampling. One forward pass over held-out text gives the answer.
- They are the standard way to check that an optimisation (quantisation, pruning, a new attention kernel) has not damaged a model.
- They are also easy to misuse. Two perplexities can only be compared when the tokeniser, the test text and the evaluation recipe all match, and a good perplexity says little about how useful a model's answers are.

## Where this note fits

- [The language-modelling objective](../01-foundations/language-modelling-objective.md) defines cross-entropy loss and perplexity and works a small example.
- [Probability essentials](../01-foundations/probability-essentials.md) covers logarithms, entropy and KL divergence.
- This note picks up from there: how the units relate, why bits per byte exists, how the measurement is done on real models, and what the numbers can and cannot tell you.
- The other notes in this folder cover **extrinsic** evaluation: [benchmarks](benchmarks-and-their-failure-modes.md), [human and model graders](human-and-model-graded-evaluation.md), and [RAG and agent evaluation](evaluating-rag-and-agents.md).

## Intrinsic and extrinsic

| | Intrinsic | Extrinsic |
|---|---|---|
| Question asked | How well does the model predict held-out text? | How well does the model do a task someone cares about? |
| What is needed | Text, and access to the model's probabilities | A task, reference answers or a grader, and generated outputs |
| Examples | Loss, perplexity, bits per byte, calibration error | Accuracy on a benchmark, pass rate on coding tasks, human preference |
| Strength | Cheap, exact, no grader to argue about | Measures what users experience |
| Weakness | Only loosely tied to usefulness | Costly, noisy, and open to contamination and gaming |

The split is about what is being measured, not how hard the measurement is. A model can improve on one side and get worse on the other.

## One quantity, many units

A language model assigns a probability to a whole piece of text by multiplying the probabilities of its tokens, one after another. Taking logarithms turns the product into a sum. Call that sum the **total log-likelihood**; its negative is the total surprise.

$$\text{NLL} = -\sum_{i=1}^{N} \ln p(x_i \mid x_{<i})$$

Every intrinsic metric in common use is this one number, rescaled.

![Diagram: One total surprise of 1,000 nats is divided by 500 tokens, 375 words, 2,000 characters or 2,100 bytes. Division by tokens gives a loss of 2.00 nats, which becomes 2.89 bits per token or a perplexity of 7.39. The other divisions lead to a word perplexity of 14.39, 0.72 bits per character, 0.69 bits per byte and a compression ratio of 8.6%.](../../visuals/diagrams/theory/07-evaluation/one-loss-many-units.svg)

Diagram: every metric starts from the same total. What separates the four rows is the count it is divided by (yellow). The steps after that only change the unit, from nats to bits or to a number of choices. The text and its counts are made up, and the results are my arithmetic. It has more bytes than characters because an accented letter takes two bytes. Source: [intrinsic_metrics_diagrams.py](../../visuals/src/theory/07-evaluation/intrinsic_metrics_diagrams.py).

| Metric | Formula | Unit | Typical use |
|---|---|---|---|
| Loss (cross-entropy) | $\text{NLL} / N_\text{tokens}$ | nats per token | Training curves |
| Bits per token | $\text{NLL} / (N_\text{tokens} \ln 2)$ | bits per token | Information-theory arguments |
| Perplexity | $\exp(\text{NLL} / N_\text{tokens})$ | "effective number of choices" per token | Papers, quantisation tables |
| Word perplexity | $\exp(\text{NLL} / N_\text{words})$ | per word | Older word-level models |
| Bits per character (BPC) | $\text{NLL} / (N_\text{chars} \ln 2)$ | bits per character | Character-level models |
| Bits per byte (BPB) | $\text{NLL} / (N_\text{bytes} \ln 2)$ | bits per byte | Comparing models with different tokenisers |
| Compression ratio | $\text{BPB} / 8$ | fraction of original size | Compression framing |

Two points follow directly from the table.

- **Nats and bits differ by a constant.** One nat is $1/\ln 2 \approx 1.44$ bits. The base of the logarithm is a choice of unit, like metres and feet.
- **Only the denominator changes.** [Mielke's worked post](https://sjmielke.com/comparing-perplexities.htm) takes one sentence with one probability and computes a perplexity of 22.5 per word and 2.7 per character from it. The model has not changed; the count underneath has.

## Why per-token numbers cannot be compared

Perplexity as usually reported is per token. Tokens are whatever the model's tokeniser produces, so two models with different tokenisers are dividing by different counts.

### Different splits of the same text

Mielke's post gives a compact example. Two models score the same two-word string. One splits it into four subword pieces and reports a perplexity of 19; the other splits it into three and reports 24.

1. Recover the totals, counting the end-of-string token in each case. Model 1: $\ln 19 \times 5 = 14.7$ nats. Model 2: $\ln 24 \times 4 = 12.7$ nats.
2. Compare the totals. Model 2 assigns the string more probability, although its per-token perplexity is higher.
3. Divide both by the same count to get comparable numbers. Per word, the post gets 134.3 against 68.9.

The rule Mielke draws is that a metric is comparable across tokenisers when its denominator does not depend on how the text was split. Bytes, characters and words qualify. Tokens do not.

A quick conversion makes the trap concrete (my arithmetic).

- Model A: tokens average 4 bytes, perplexity 16. That is $\log_2 16 = 4$ bits per token, so 1.00 bit per byte.
- Model B: tokens average 3 bytes, perplexity 10. That is $\log_2 10 = 3.32$ bits per token, so 1.11 bits per byte.
- B has the lower perplexity and is the worse predictor of the text.

The [Hugging Face guide](https://huggingface.co/docs/transformers/perplexity) makes the same point in one line: the tokenisation procedure "has a direct impact on a model's perplexity which should always be taken into consideration when comparing different models".

### Closed vocabularies

There is a second, subtler problem. Older word-level models had a fixed word list and mapped everything else to an "unknown" token. Such a model never has to say which unknown word appeared, so it gets those words almost for free.

Mielke's takeaway is stated generally: "we can only compare distributions on likelihood-based metrics like perplexity if they have support on the exact same set of strings". A model that cannot produce some strings at all is not playing the same game as one that can.

Modern subword tokenisers avoid this, because any string can be built from smaller pieces. The worked example below shows the size of the effect on a toy corpus.

### Why bytes

Bits per byte has become the usual cross-tokeniser unit for three reasons.

- Bytes are defined by the file, not by any model.
- Characters are slightly ambiguous across writing systems and Unicode normalisation; bytes of UTF-8 are not.
- It lines up with file compression, covered next.

The [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) lists `word_perplexity`, `byte_perplexity` and `bits_per_byte` among its built-in metrics for this reason.

## Prediction is compression

A good predictor can be turned into a good file compressor, and the link is exact.

1. A method called **arithmetic coding** can store a symbol that the model gave probability $p$ in about $-\log_2 p$ bits.
2. Summed over a file, that is the total surprise in bits.
3. The decoder runs the same model, so it can rebuild the same probabilities and reverse the process.

So a model that scores 1 bit per byte on some text could compress that text to roughly one eighth of its size. [The Gradient's guide](https://thegradient.pub/understanding-evaluation-metrics-for-language-models/) gives the rule of thumb: a text with a BPC of 1.2 cannot be compressed to less than 1.2 bits per character.

| Result | What it shows |
|---|---|
| [Delétang et al. (2023)](https://arxiv.org/abs/2309.10668) | A language model, Chinchilla 70B, "compresses ImageNet patches to 43.4% and LibriSpeech samples to 16.4% of their raw size", better than PNG (58.5%) and FLAC (30.3%) |
| [LLMZip (Valmeekam et al., 2023)](https://arxiv.org/abs/2306.04050) | LLaMA-7B plus a lossless coder gave new, lower estimates of an upper bound on the entropy of English, and beat standard text compressors in preliminary experiments |
| [The Hutter Prize](http://prize.hutter1.net/) | A standing prize for compressing 1 GB of Wikipedia. The current record is 110,793,128 bytes, a factor of 9.03 |

The Hutter figure works out to about 0.89 bits per byte (my arithmetic: $110{,}793{,}128 \times 8 / 10^9$). The prize page puts the motivation plainly: "Being able to compress well is closely related to intelligence".

One caveat keeps the comparison honest. The Hutter Prize counts the size of the decompressor program in the total. An LLM's weights are far larger than the text being compressed, so an LLM "wins" only when the model is treated as free. Delétang et al. list scaling laws among the things the compression view sheds light on. My reading of why: once the model's own size is on the bill, bigger is no longer automatically better.

## How it is measured on a real model

The formula is simple. The recipe has several choices that change the answer.

### Context windows and stride

A model can only condition on a limited number of tokens. A long test text must be cut up, and how it is cut matters.

| Recipe | How it works | Effect |
|---|---|---|
| Disjoint chunks | Cut the text into window-sized pieces; score each independently | Tokens at the start of each chunk are predicted with almost no context |
| Sliding window, stride 1 | Move the window one token at a time; score only the last token | Every token gets full context; one forward pass per token |
| Strided window | Move the window by a larger step; score only the new tokens | A compromise between the two |

The Hugging Face guide explains why the first is pessimistic: it "will typically yield a higher (worse) PPL because the model will have less context at most of the prediction steps". Their GPT-2 large example on WikiText-2 reports 19.44 with no overlap and 16.44 with a stride of half the window. Same model, same text, a 15% difference from the recipe alone (my arithmetic).

![Diagram: Three grids for a text of 24 tokens and a window of 8, one row per pass. Separate chunks need 3 passes and token 17 is scored with no context. A window that slides by 1 needs 17 passes and token 17 sees 7 earlier tokens. A window that slides by 4 needs 5 passes and token 17 sees 4.](../../visuals/diagrams/theory/07-evaluation/windows-and-stride.svg)

Diagram: follow one token (yellow). It opens a chunk in the first recipe, so the model must guess it from nothing. The other two recipes give it 7 and 4 tokens of context, for 17 and 5 passes instead of 3. In every recipe the first window has nothing before it, so all of its tokens are scored at once. The sizes are made up. Source: [intrinsic_metrics_diagrams.py](../../visuals/src/theory/07-evaluation/intrinsic_metrics_diagrams.py).

### Other choices that move the number

- **Context length.** Longer context usually lowers perplexity. The Gradient's guide suggests always stating it.
- **The first token.** Whether a beginning-of-text token is prepended, and whether the first real token is scored, differs between tools.
- **Text preparation.** Whether the test set is scored as one stream or document by document, and how whitespace was normalised.
- **Evaluation setup in general.** [Biderman et al. (2024)](https://arxiv.org/abs/2405.14782), the maintainers of the lm-evaluation-harness, name the sensitivity of models to evaluation setup as one of the main obstacles to reproducible results.
- **Which test set.** A model that saw the test text in training will score well for the wrong reason. This is the contamination problem covered in the [benchmarks note](benchmarks-and-their-failure-modes.md).

The [llama.cpp perplexity tool](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) is blunt about it. Its documentation warns that its numbers are not directly comparable with those of other projects, because the values depend strongly on implementation details.

### Tooling

- The lm-evaluation-harness defines a request type, `loglikelihood_rolling`, that returns the log-likelihood of a whole text. Its [model guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) says this is what perplexity tasks use.
- A second request type, `loglikelihood`, scores a given continuation after a given prompt. That is how many multiple-choice benchmarks are run without generating any text: score each answer option and pick the most probable.
- Many hosted APIs return few or no token probabilities. For those models, intrinsic metrics cannot be computed from outside at all.

## A worked example

The script builds a tiny synthetic language, trains simple counting models on it, and reports every unit from the table above. It needs only the standard library.

- The text is short sentences such as "the old cat sees the river .", with a made-up name in about 5% of noun slots.
- An **n-gram model** predicts the next symbol from the previous few by counting what followed them in training, falling back to shorter contexts when it has seen too little.
- It stands in for a neural language model. The arithmetic of the metrics is identical.

```python
import math, random, zlib
from collections import Counter

random.seed(0)
NOUNS = ["cat", "dog", "bird", "fox", "child", "teacher", "river", "garden"]
VERBS = ["sees", "follows", "likes", "finds", "hears"]
ADJS = ["small", "quiet", "old", "red"]

def sentence():
    def noun_phrase():
        if random.random() < 0.05:                      # 5% of the time: a made-up name, never seen twice
            return "".join(random.choice("bdklmnrstvz") + random.choice("aeiou") for _ in range(3))
        adj = random.choice(ADJS) + " " if random.random() < 0.4 else ""
        return "the " + adj + random.choices(NOUNS, weights=[8, 6, 4, 3, 2, 2, 1, 1])[0]
    return noun_phrase() + " " + random.choice(VERBS) + " " + noun_phrase() + " . "

train = "".join(sentence() for _ in range(4000))
test = "".join(sentence() for _ in range(500))
n_bytes = len(test.encode("utf-8"))

class NGram:
    """Predicts the next symbol from the previous `order - 1` symbols, backing off to shorter contexts."""
    def __init__(self, symbols, order, alphabet_size, k=0.5):
        self.order, self.k, self.size = order, k, alphabet_size
        self.counts = [Counter() for _ in range(order)]       # counts[n] counts (context of length n, symbol)
        self.totals = [Counter() for _ in range(order)]
        for i, s in enumerate(symbols):
            for n in range(min(order, i + 1)):
                ctx = tuple(symbols[i - n:i])
                self.counts[n][ctx + (s,)] += 1
                self.totals[n][ctx] += 1
    def prob(self, ctx, s):
        ctx = tuple(ctx)[-(self.order - 1):] if self.order > 1 else ()
        p = 1.0 / self.size                                   # start from "anything is possible"
        for n in range(len(ctx) + 1):                         # then refine with longer and longer contexts
            c = ctx[len(ctx) - n:]
            p = (self.counts[n][c + (s,)] + self.k * p) / (self.totals[n][c] + self.k)
        return p
    def bits(self, symbols, reset_every=None):
        total = 0.0
        for i, s in enumerate(symbols):
            start = 0 if reset_every is None else i - i % reset_every     # where the visible context begins
            total -= math.log2(self.prob(symbols[max(start, i - self.order + 1):i], s))
        return total

def report(name, total_bits, n_tokens):
    nats = total_bits * math.log(2) / n_tokens
    print(f"{name:<34}{n_tokens:>7}{nats:>8.2f}{total_bits / n_tokens:>8.2f}{math.exp(nats):>9.2f}"
          f"{total_bits / n_bytes:>10.2f}{total_bits / 8 / 1000:>8.1f}")

print(f"test text: {n_bytes} bytes, starting: {test[:44]!r}\n")
print("model                              tokens   nats/   bits/   perplx/   bits/     size")
print("                                           token   token    token     byte      kB")
chars = sorted(set(train + test))
report("characters, uniform guess", len(test) * math.log2(len(chars)), len(test))
for order in (1, 3, 5):
    report(f"characters, {order}-gram", NGram(train, order, len(chars)).bits(test), len(test))

vocab = set(train.split())
words = [w if w in vocab else "<unk>" for w in test.split()]
word_model = NGram(train.split(), 2, len(vocab) + 1)
word_bits = word_model.bits(words)
report("words, 2-gram, unseen -> <unk>", word_bits, len(words))
speller = NGram(train, 3, len(chars))
spelling = sum(speller.bits(" " + w + " ")  for w in test.split() if w not in vocab)
report("words, 2-gram, unseen spelt out", word_bits + spelling, len(words))
print(f"{'zlib level 9':<34}{'':>32}{len(zlib.compress(test.encode(), 9)) * 8 / n_bytes:>10.2f}"
      f"{len(zlib.compress(test.encode(), 9)) / 1000:>8.1f}")

print("\nsame 5-gram model, context wiped every N characters:")
m5 = NGram(train, 5, len(chars))
for reset in (None, 64, 16, 4):
    b = m5.bits(test, reset)
    print(f"  N = {str(reset):<5} perplexity per character {2 ** (b / len(test)):.3f}")
```

Output:

```
test text: 14617 bytes, starting: 'the bird sees the river . the old child find'

model                              tokens   nats/   bits/   perplx/   bits/     size
                                           token   token    token     byte      kB
characters, uniform guess           14617    3.22    4.64    25.00      4.64     8.5
characters, 1-gram                  14617    2.68    3.86    14.57      3.86     7.1
characters, 3-gram                  14617    0.54    0.78     1.72      0.78     1.4
characters, 5-gram                  14617    0.41    0.59     1.51      0.59     1.1
words, 2-gram, unseen -> <unk>       3319    1.73    2.49     5.63      0.57     1.0
words, 2-gram, unseen spelt out      3319    2.11    3.04     8.24      0.69     1.3
zlib level 9                                                            1.16     2.1

same 5-gram model, context wiped every N characters:
  N = None  perplexity per character 1.507
  N = 64    perplexity per character 1.588
  N = 16    perplexity per character 1.845
  N = 4     perplexity per character 3.416
```

Walking through it:

1. **`sentence`** generates the toy language. The made-up names matter later: they are words that never appear in training.
2. **`NGram`** counts how often each symbol followed each context. `prob` starts from a uniform guess and refines it with longer and longer contexts, so nothing ever gets probability zero.
3. **`bits`** adds up $-\log_2 p$ over the test text. This is the total surprise, the one number everything else is derived from. The `reset_every` option hides context, which is used at the end.
4. **`report`** divides that total four ways: by tokens (in nats and bits), exponentiated (perplexity), and by bytes. The last column is the total in kilobytes, the size an ideal coder would reach.
5. **The uniform row** is the baseline. With 25 distinct characters, a model that knows nothing needs $\log_2 25 = 4.64$ bits each and has a perplexity of exactly 25.
6. **The character rows** show more context helping: 3.86 bits per byte with no context, 0.78 with two characters, 0.59 with four.
7. **The word model with `<unk>`** looks worst on perplexity per token (5.63 against 1.51) and best on bits per byte (0.57 against 0.59). Its tokens are longer, so each prediction is harder, but there are far fewer of them.
8. **The "spelt out" row** removes the cheat. When the word model must also pay for the letters of each unknown word, its cost rises from 0.57 to 0.69 bits per byte and it falls behind the character model. The earlier ranking came from not having to name those words.
9. **zlib** reaches 1.16 bits per byte. It is not a fair fight, since zlib had no training text, but it shows that both kinds of number live on the same scale.
10. **The last block** scores one model four ways, wiping its context every $N$ characters. Perplexity rises from 1.507 to 3.416. Nothing about the model changed; only the evaluation recipe did.

## What intrinsic metrics are good for

| Use | How it works | Source |
|---|---|---|
| Tracking training | Validation loss is the main signal for when to stop and whether a change helped | [Optimisers and schedules](../03-training/optimisers-and-schedules.md) |
| Studying scale | Loss as a function of parameters, data and compute | [Scaling laws](../03-training/scaling-laws.md) |
| Checking compression of the model | Compare perplexity, or the KL divergence between output distributions, before and after quantisation | [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) |
| Scoring multiple choice | Pick the option the model finds most probable | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) |
| Choosing prompts | Lower-perplexity prompts tended to work better | [Gonen et al. (2022)](https://arxiv.org/abs/2212.04037) |
| Spotting odd inputs | Machine-generated attack strings had very high perplexity | [Alon and Kamfonas (2023)](https://arxiv.org/abs/2308.14132) |
| Guessing what was in training data | Text seen in training has fewer very surprising tokens | [Shi et al. (2023)](https://arxiv.org/abs/2310.16789) |

Some detail on the less obvious rows.

- **Quantisation checks.** llama.cpp uses perplexity mainly to judge quality loss from quantised models against the 16-bit original. It also reports the KL divergence between the two models' next-token distributions, which measures how much the model changed and not only how well it predicts. See [quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md).
- **Prompt choice.** Gonen et al. report that "the lower the perplexity of the prompt is, the better the prompt is able to perform the task", and use this to pick prompts automatically.
- **Attack detection.** Alon and Kamfonas found that prompts carrying optimised adversarial suffixes had "exceedingly high perplexity values", but also that plain perplexity filtering produced many false positives on ordinary prompts.
- **Membership detection.** The Min-K% Prob method of Shi et al. rests on one idea: an unseen text is likely to contain a few words with very low probability, and a seen text is less likely to.

In all of these, the comparison is within one model or between two versions of the same model. The tokeniser and recipe are held fixed, which is exactly the condition under which the numbers are trustworthy.

## What they miss

### Long-range understanding

Perplexity averages over every token, and most tokens can be predicted from the last few words.

- [Hu et al. (2024)](https://arxiv.org/abs/2405.06105) found "no correlation between PPL and LLMs' long-text understanding ability", and argue that perplexity mostly reflects how well a model handles local information.
- [Fang et al. (2024)](https://arxiv.org/abs/2410.23771) give the mechanism: perplexity "overlooks key tokens", the few whose prediction really depends on distant context, by averaging them with all the rest.
- Their fix, LongPPL, scores only those key tokens. They report a Pearson correlation of -0.96 with long-context benchmark results.

### The quality of generated text

Perplexity scores the model on text humans wrote. It does not score what the model writes.

- [Holtzman et al. (2019)](https://arxiv.org/abs/1904.09751) observed that "using likelihood as a decoding objective leads to text that is bland and strangely repetitive". The most probable continuation is not the most human one. See [decoding and sampling](../04-generation/decoding-and-sampling.md).
- [MAUVE (Pillutla et al., 2021)](https://arxiv.org/abs/2102.01454) compares the distribution of generated text with human text directly, and correlates with human judgements.
- [Meister and Cotterell (2021)](https://arxiv.org/abs/2106.00085) check whether generated text reproduces statistical regularities of language, such as the relationship between vocabulary size and text length, and find that models learn only some of them.

### Usefulness after fine-tuning

Instruction tuning and preference tuning change what a model is for. The llama.cpp documentation notes that "finetunes typically result in a higher perplexity value even though the human-rated quality of outputs increases".

My reading: a chat model has been pushed away from "predict any web text" towards "answer helpfully", so it predicts raw web text a little worse. That is the intended trade, and it is why chat models are judged with the extrinsic methods in the rest of this folder.

### Differences between languages and domains

A perplexity is a property of a model and a text. Legal prose, source code and chat logs have different amounts of inherent unpredictability.

[Mielke et al. (2019)](https://arxiv.org/abs/1906.04726) studied this across 69 languages using translations of the same text, so the content was held fixed. They needed a dedicated statistical model to separate "this language is harder to model" from "these sentences are harder". They also failed to reproduce their own earlier finding that rich word morphology was the cause, and found simpler statistics of the data explained more.

The practical rule: never compare perplexities across different test sets.

## Related intrinsic measures

| Measure | Question | Note |
|---|---|---|
| Next-token accuracy | How often is the top prediction right? | Ignores how confident the model was |
| Calibration error | When the model says 80%, is it right 80% of the time? | [Guo et al. (2017)](https://arxiv.org/abs/1706.04599) found image and document classifiers of the time poorly calibrated; a single temperature fixed much of it |
| KL divergence to a reference model | How far has this model's distribution moved? | Used for quantisation and distillation |
| Key-token perplexity (LongPPL) | How well are context-dependent tokens predicted? | Fang et al. (2024) |
| Distribution match (MAUVE) | Does generated text look like human text overall? | Needs sampling, so it sits between intrinsic and extrinsic |

Cross-entropy already rewards calibration: a model that is confidently wrong pays heavily. That is one reason loss is a stricter measure than accuracy.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Perplexity per token | Familiar; easy to read off the loss | Not comparable across tokenisers |
| Bits per byte | Comparable across tokenisers; ties to compression | Less familiar; still depends on test text and recipe |
| Sliding window, small stride | Closest to the true probability of the text | Many more forward passes |
| Disjoint chunks | One pass per chunk | Pessimistic scores |
| Intrinsic metrics in general | Cheap, exact, no grader | Blind to long-range reasoning, generation quality and usefulness |
| Extrinsic metrics | Measure what matters to users | Cost, noise, contamination, grader error |

## Common confusions

- **"Lower perplexity means a better model."** Only when the tokeniser, test text and recipe match. Even then it means "better at predicting this text".
- **"Perplexity and loss are different measurements."** One is the exponential of the other.
- **"Bits per byte fixes everything."** It fixes the tokeniser problem. Context length, stride and contamination still apply.
- **"A perplexity of 10 means the model is right one time in 10."** It means the model's average uncertainty equals a uniform choice among 10 options. Its top guess can be right far more often than that.
- **"A model's perplexity is a single number."** It is a number for a model on a text under a recipe.
- **"Chat models should be compared on perplexity."** Fine-tuning for chat usually raises perplexity on raw text while making the model more useful.
- **"Compression results mean LLMs are practical compressors."** The model itself is enormous and slow. The results show predictive power, not a replacement for zip.

## Related concepts

- [The language-modelling objective](../01-foundations/language-modelling-objective.md): where loss and perplexity are first defined.
- [Probability essentials](../01-foundations/probability-essentials.md): logarithms, entropy, cross-entropy and KL divergence.
- [Tokenisation](../01-foundations/tokenisation.md): why token counts differ between models.
- [Scaling laws](../03-training/scaling-laws.md): loss as a function of model size, data and compute.
- [Decoding and sampling](../04-generation/decoding-and-sampling.md): why high-probability text is not the same as good text.
- [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md): the main engineering use of perplexity comparisons.
- [Benchmarks and their failure modes](benchmarks-and-their-failure-modes.md): the extrinsic side, including contamination.
- [Memorisation and privacy](../08-safety/memorisation-and-privacy.md): perplexity as the signal for training-data extraction
- [Watermarking and provenance](../08-safety/watermarking-and-provenance.md): perplexity-based detectors of machine-written text, and why they misfire

## Sources

- [Can you compare perplexity across different segmentations?](https://sjmielke.com/comparing-perplexities.htm) (Mielke, 2019)
- [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity) (Hugging Face Transformers documentation)
- [Evaluation Metrics for Language Modeling](https://thegradient.pub/understanding-evaluation-metrics-for-language-models/) (Huyen, The Gradient, 2019)
- [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) (Delétang et al., 2023)
- [LLMZip: Lossless Text Compression using Large Language Models](https://arxiv.org/abs/2306.04050) (Valmeekam et al., 2023)
- [500'000€ Prize for Compressing Human Knowledge](http://prize.hutter1.net/) (Hutter Prize)
- [llama.cpp perplexity tool README](https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md) (llama.cpp contributors)
- [lm-evaluation-harness model guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) and [task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) (EleutherAI)
- [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782) (Biderman et al., 2024)
- [Can Perplexity Reflect Large Language Model's Ability in Long Text Understanding?](https://arxiv.org/abs/2405.06105) (Hu et al., 2024)
- [What is Wrong with Perplexity for Long-context Language Modeling?](https://arxiv.org/abs/2410.23771) (Fang et al., 2024)
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (Holtzman et al., 2019)
- [MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers](https://arxiv.org/abs/2102.01454) (Pillutla et al., 2021)
- [Language Model Evaluation Beyond Perplexity](https://arxiv.org/abs/2106.00085) (Meister and Cotterell, 2021)
- [What Kind of Language Is Hard to Language-Model?](https://arxiv.org/abs/1906.04726) (Mielke et al., 2019)
- [Demystifying Prompts in Language Models via Perplexity Estimation](https://arxiv.org/abs/2212.04037) (Gonen et al., 2022)
- [Detecting Language Model Attacks with Perplexity](https://arxiv.org/abs/2308.14132) (Alon and Kamfonas, 2023)
- [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (Shi et al., 2023)
- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) (Guo et al., 2017)
