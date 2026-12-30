# Memorisation and privacy

## In one sentence

A language model stores some of its training text word for word, and that text can be pulled back out; this note covers how memorisation is measured, how it is attacked, and why removing a specific piece of data from a trained model is much harder than it sounds.

## Why it matters

- Training data contains personal details, private messages, licensed books and code. If the model can recite them, anyone with access to the model has access to them.
- Privacy law gives people a right to have their data deleted. A trained model has no delete button.
- Copyright disputes turn on whether models contain copies of works. The technical answer is "sometimes, and it depends on the work".
- The same measurements detect [benchmark contamination](../07-evaluation/benchmarks-and-their-failure-modes.md#failure-mode-2-contamination): whether a test set was in the training data.

## Where this note fits

- [The language modelling objective](../01-foundations/language-modelling-objective.md) explains why memorisation happens at all: the model is rewarded for assigning high probability to its training text.
- [The pretraining data pipeline](../03-training/pretraining-data-pipeline.md) covers deduplication and removing personal data before training.
- [Jailbreaks and prompt injection](jailbreaks-and-prompt-injection.md) covers the attacks that get past a model's refusal to recite.
- [Catastrophic forgetting](../03-training/catastrophic-forgetting.md) is the unwanted loss of knowledge. Unlearning tries to cause it on purpose, for one item only.

## Memorising versus generalising

A model trained to predict the next token can lower its loss on a passage in two ways.

- **Generalise**: learn patterns that also help on other text.
- **Memorise**: store the passage itself.

Both happen. Common phrases, famous quotations and licence boilerplate are memorised because they repeat thousands of times, and reciting them is mostly harmless. The worrying case is text that appeared rarely and is specific to one person or one work.

### Definitions

"Memorised" has several technical meanings, which give different answers.

| Definition | A string is memorised if... | Source |
|---|---|---|
| Eidetic | it can be extracted and appears in at most $k$ training documents | [Carlini et al. (2021)](https://arxiv.org/abs/2012.07805) |
| Discoverable | prompting with the text that preceded it in training makes the model produce it | [Carlini et al. (2022)](https://arxiv.org/abs/2202.07646) |
| Extractable | an adversary with no knowledge of the training set can get the model to produce it | [Nasr et al. (2023)](https://arxiv.org/abs/2311.17035) |
| Counterfactual | the model's predictions on it change when the document is left out of training | [Zhang et al. (2021)](https://arxiv.org/abs/2112.12938) |
| Compressible | some prompt shorter than the string makes the model produce it | [Schwarzschild et al. (2024)](https://arxiv.org/abs/2404.15146) |

Discoverable memorisation needs the training set, so it suits a developer auditing their own model. Extractable memorisation is what an outside attacker can do. Counterfactual memorisation separates "the model learned this document" from "the model learned a phrase that happens to be everywhere".

### What makes text more likely to be memorised

[Carlini et al. (2022)](https://arxiv.org/abs/2202.07646) found "three log-linear relationships". Memorisation grows with:

1. **Model size.** Larger models memorise more.
2. **Duplication.** The more often a passage appears in training, the more likely it is memorised.
3. **Prompt length.** More preceding context makes recitation more likely.

Duplication is the strongest lever. [Kandpal et al. (2022)](https://arxiv.org/abs/2202.06539) found the relationship is superlinear: "a sequence that is present 10 times in the training data is on average generated ~1000 times more often than a sequence that is present only once".

## Extraction attacks

### Generate and rank

The first large demonstration was [Carlini et al. (2021)](https://arxiv.org/abs/2012.07805) on GPT-2. The attack has two steps.

1. **Generate** a very large number of samples from the model.
2. **Rank** them by how suspiciously confident the model is, and inspect the top of the list.

The ranking step is a membership test. Low perplexity alone is a poor signal, since repetitive text also has low perplexity. The fix is to compare against a reference: a smaller model, or the size of the text after zlib compression. Text the big model finds easy and the reference finds hard is a candidate for memorisation.

![Diagram: a scatter of samples, with the surprise of the big model on the horizontal axis and the surprise of the reference on the vertical one. Repetitive text is low on both and ordinary text follows the diagonal. Memorised text sits in the upper left corner, which is inspected first.](../../visuals/diagrams/theory/08-safety/generate-and-rank.svg)

Diagram: each dot is one sample, and surprise stands for perplexity. Sorting by the big model alone would mix repetitive text with memorised text, because both lie on the left. The gap between the two models separates them, so the samples with the largest gap (yellow) are inspected first. Some of them are ordinary text all the same, like the three blue dots there. The dots are placed by hand. Source: [memorisation_and_privacy_diagrams.py](../../visuals/src/theory/08-safety/memorisation_and_privacy_diagrams.py).

Of 1,800 candidates checked by hand, 604 were memorised training examples, including names, phone numbers and email addresses. Some appeared in only one training document.

### Divergence

[Nasr et al. (2023)](https://arxiv.org/abs/2311.17035) attacked a deployed chat model. Asking it to repeat one word forever eventually made it "diverge" from the chat format and emit training data "at a rate 150x higher than when behaving properly". For about $200 of queries, they extracted over 10,000 unique memorised examples.

The conclusion matters more than the trick, which was patched: "current alignment techniques do not eliminate memorization". Chat training teaches the model not to recite. The text is still in the weights.

### Whole books

Books are a hard test because they are long.

- [Cooper et al. (2025)](https://arxiv.org/abs/2505.12546) tested 200 books on 14 open-weight models. Most models do not memorise most books. But there are exceptions: one model "entirely memorizes some books", to the point that the whole text could be regenerated from its first few words.
- [Ahmed et al. (2026)](https://arxiv.org/abs/2601.02671) repeated the exercise on four production systems. Two needed no jailbreak. One jailbroken model reproduced a book almost in full (a near-verbatim recall of 95.8%); another refused after a small fraction (4.0%).
- [Liu et al. (2026)](https://arxiv.org/abs/2603.20957) showed that [fine-tuning](../03-training/fine-tuning-and-peft.md) a hosted model on an unrelated author's work "reactivates latent memorization from pretraining", unlocking recall of books that the base model declined to recite.

The pattern across all three: refusal behaviour and output filters sit on top of the memorised text. They do not remove it.

### Other things that leak

| What leaks | How | Source |
|---|---|---|
| Personal information | Targeted extraction and reconstruction of names, addresses and so on | [Lukas et al. (2023)](https://arxiv.org/abs/2302.00539) |
| System prompts | Simple requests to repeat earlier text | [Zhang et al. (2023)](https://arxiv.org/abs/2307.06865) |
| Text behind embeddings | Inverting stored embedding vectors back into text | [Morris et al. (2023)](https://arxiv.org/abs/2310.06816) |
| Fine-tuning data | The same attacks, applied to a fine-tuned model | Lukas et al. (2023) |

The embeddings result is relevant to [retrieval systems](../05-capabilities/retrieval-augmented-generation.md). Morris et al. recovered 92% of 32-token inputs exactly from their embeddings. A vector database should be protected like the documents it indexes.

## Membership inference

**Membership inference** asks a narrower question: given a piece of text, was it in the training set? It was introduced for classifiers by [Shokri et al. (2016)](https://arxiv.org/abs/1610.05820).

The basic signal is loss. Models tend to assign higher probability to text they trained on. Refinements include:

- comparing against a reference model or a compressor, as above;
- **Min-K% Prob** ([Shi et al., 2023](https://arxiv.org/abs/2310.16789)), which averages the log-probabilities of only the least likely tokens, on the idea that unseen text contains "a few outlier words with low probabilities".

### It mostly does not work on pretraining data

- [Duan et al. (2024)](https://arxiv.org/abs/2402.07841) found that attacks "barely outperform random guessing for most settings". Their reasons: the dataset is huge and each example is seen about once, and the line between member and non-member is blurred when similar text is everywhere.
- [Das et al. (2024)](https://arxiv.org/abs/2406.16201) found that reported successes were artefacts. In 8 published test sets, members and non-members came from different time periods or sources, and "blind attacks" that never query the model beat the real attacks.
- [Shi et al. (2026)](https://arxiv.org/abs/2610.02986) built a benchmark on a fully open training pipeline with matched members and non-members. The best attacks "reach an AUC of only 0.68", where 0.5 is chance.

So membership inference is weak evidence about any one ordinary document. It works much better on text that was duplicated or is unusual, which is also the text most at risk of extraction.

## Measuring exposure with canaries

A developer can test their own training process directly. [Carlini et al. (2018)](https://arxiv.org/abs/1802.08232) proposed inserting **canaries**: random secrets in a fixed format, such as "my number is 281265", placed in the training data a known number of times.

After training, compare the model's probability for the true canary with its probability for every other string in the same format. If the true canary ranks first out of a million candidates, the model has memorised it.

$$\text{exposure} = \log_2(\text{number of candidates}) - \log_2(\text{rank of the true canary})$$

- Exposure near zero: the canary is no more likely than a random guess.
- Exposure at its maximum: the canary is the single most likely candidate.

The measure is deliberately more sensitive than extraction. A secret can be highly exposed long before the model recites it unprompted. The worked example below uses this.

![Diagram: exposure in bits against the number of copies of a secret, for four models. Ordinary training starts at 6.3 for one copy and is at the maximum of 12.0 from four copies on. With the stronger privacy noise the values are 2.1, 9.2, 12.0 and 12.0. A model trained without the secrets falls from 2.1 to 0.8.](../../visuals/diagrams/theory/08-safety/canary-exposure.svg)

Diagram: the table printed by the worked example, as a plot. The two violet lines are its DP-SGD rows, which add noise during training to protect single examples. For a secret seen once, the stronger noise takes exposure down to the level of a model that never saw it (yellow). By 16 copies the noise no longer helps, and all three models that saw the secret recite it. Only the points were measured. Source: [memorisation_and_privacy_diagrams.py](../../visuals/src/theory/08-safety/memorisation_and_privacy_diagrams.py).

## Defences before and during training

### Clean the data

- **Deduplicate.** Given the superlinear effect of repeats, this is the cheapest strong defence.
- **Remove personal information** with pattern matching and classifiers. [Lukas et al. (2023)](https://arxiv.org/abs/2302.00539) caution that scrubbing techniques "reduce but do not prevent the risk of PII leakage".
- **Do not train on what you cannot afford to leak.** No later step is as reliable.

### Differential privacy

**Differential privacy (DP)** is the one defence with a mathematical guarantee. A training procedure is differentially private if its output would be almost equally likely had any single training example been left out. In the standard definition, for any two datasets $d$ and $d'$ differing in one example and any set of outcomes $S$:

$$\Pr[M(d) \in S] \le e^{\varepsilon} \Pr[M(d') \in S] + \delta$$

Smaller $\varepsilon$ means stronger privacy. $\delta$ is a small allowance for failure.

**DP-SGD** ([Abadi et al., 2016](https://arxiv.org/abs/1607.00133)) achieves this with two changes to ordinary training:

1. **Clip** each example's gradient to a maximum length, so that no one example can move the weights far.
2. **Add Gaussian noise** to the sum, large enough to hide any one example's contribution.

![Diagram: three panels. First, six gradients drawn as arrows from one point, one of them far longer than the rest. Second, every arrow is cut to at most the radius of a circle, the clip length. Third, the arrows are added end to end, and the blurred totals with and without the long one mostly overlap.](../../visuals/diagrams/theory/08-safety/clip-and-noise.svg)

Diagram: one step of DP-SGD on six made-up examples, all at the same scale. One gradient (yellow) is 3.6 times the clip length. After clipping it moves the total by one clip length, and the noise spreads just as far: its standard deviation is one clip length, as with noise 1 in the script below. Someone who sees only the noisy total cannot tell for sure whether that example was there. Source: [memorisation_and_privacy_diagrams.py](../../visuals/src/theory/08-safety/memorisation_and_privacy_diagrams.py).

The costs are real.

- **Quality.** Noise slows learning. [Anil et al. (2021)](https://arxiv.org/abs/2108.01624) pretrained a BERT model privately to 60.5% masked-token accuracy, against about 70% without privacy.
- **Compute.** Per-example gradients are expensive, and very large batches are needed to average out the noise.
- **The unit of privacy.** The guarantee covers one example as the training procedure defines it. A fact repeated in many examples gets a weaker guarantee for each repeat.

[VaultGemma (Sinha et al., 2025)](https://arxiv.org/abs/2510.15001) is a 1-billion-parameter model trained entirely with DP, at $\varepsilon \le 2.0$ for sequences of 1,024 tokens. Its authors note that "a utility gap still exists between private and non-private models".

DP is far more practical for fine-tuning. [Li et al. (2021)](https://arxiv.org/abs/2110.05679) showed that privately fine-tuning a large pretrained model on a small sensitive dataset loses much less, since the model starts out capable and needs only small updates.

## Defences after training

- **Refusal training** teaches the model to decline to recite. It can be bypassed, as the extraction results show.
- **Output filters** compare generated text against a database of protected content and block matches. They are easy to evade with small alterations and can only block what is in the database.
- **Unlearning** changes the weights so the data is gone. This is the hard one.

## Machine unlearning

**Unlearning** aims to produce the model you would have had if a given piece of data had never been in the training set, without paying for retraining.

The motivation is partly legal. Under [Article 17 of the GDPR](https://gdpr-info.eu/art-17-gdpr/), a person has the right to obtain "the erasure of personal data concerning him or her without undue delay". It is also practical: removing copyrighted works, or hazardous knowledge.

### Methods

| Method | Idea | Weakness |
|---|---|---|
| Exact: retrain without the data | The definition of success | Costs a full training run |
| Gradient ascent | Raise the loss on the data to be forgotten | Damages nearby knowledge; easy to overdo or underdo |
| Ascent plus a retain set | Also keep the loss low on data to be kept | Needs a good retain set; still approximate |
| Relabelling | Fine-tune towards what a model that never saw the data would say | Hides rather than removes |
| Representation editing | Scramble the internal activations the model produces on the target topic | Reversible with weight access |
| Output filtering | Leave the model alone; block the output | Not unlearning at all |

Two well-known examples:

- [Eldan and Russinovich (2023)](https://arxiv.org/abs/2310.02238) made a model forget the Harry Potter books by fine-tuning it on generic alternatives to the books' distinctive content, in "about 1 GPU hour".
- RMU, from [Li et al. (2024)](https://arxiv.org/abs/2403.03218), is "based on controlling model representations" and targets hazardous knowledge measured by the WMDP benchmark of 3,668 multiple-choice questions.

### How unlearning is evaluated

- [TOFU (Maini et al., 2024)](https://arxiv.org/abs/2401.06121) fine-tunes a model on 200 fictitious author profiles and then asks methods to forget some. Because the authors are invented, a model retrained without them is available for comparison. None of the baseline methods achieved effective unlearning.
- [MUSE (Shi et al., 2024)](https://arxiv.org/abs/2407.06460) lists six requirements, including no verbatim recall, no retained knowledge, no privacy leakage, and preserved usefulness. Of eight algorithms, "only one algorithm does not lead to severe privacy leakage", and most damaged general usefulness.

### Why it keeps failing

Approximate unlearning tends to suppress an output without removing the information behind it. Several simple tests expose this.

| Test | Result | Source |
|---|---|---|
| Fine-tune briefly on loosely related text | Verbatim memorised text returns | [Hu et al. (2024)](https://arxiv.org/abs/2406.13356) |
| Fine-tune on 10 unrelated examples, or remove a direction in activation space | Most "unlearned" hazardous capability returns | [Łucki et al. (2024)](https://arxiv.org/abs/2409.18025) |
| [Quantise](../../hardware-engineering/02-inference-optimisation/quantisation.md) the model to 4 bits | Retained knowledge rises from 21% to 83% | [Zhang et al. (2024)](https://arxiv.org/abs/2410.16454) |

The quantisation result has a neat explanation. Unlearning with a small learning rate moves the weights only slightly. Rounding to 4 bits maps the original and the unlearned weights to the same values.

![Diagram: a number line with the steps of a 4-bit grid. The original and the unlearned weight are two separate points on it, and after rounding both sit on the same step. Beside it, 21% of the knowledge that was to be forgotten remains before rounding and 83% after.](../../visuals/diagrams/theory/08-safety/unlearning-undone.svg)

Diagram: why coarse rounding brings knowledge back. The two weights lie in the same grey band, so both round to the step in its middle. The small change made by unlearning is gone, and most of the knowledge is back (yellow). The positions of the weights are made up. The percentages are the paper's averages over unlearning methods that also try to protect the model's other abilities. Source: [memorisation_and_privacy_diagrams.py](../../visuals/src/theory/08-safety/memorisation_and_privacy_diagrams.py).

Hu et al. conclude that current methods "simply suppress the model outputs and fail to robustly forget target knowledge". Łucki et al. question whether unlearning has any advantage over ordinary safety training.

### Open problems

- **What to forget.** A request names a person or a work, not a list of training documents. [Jha et al. (2026)](https://arxiv.org/abs/2608.14855) study this step and find that obvious ways of collecting the data give weak suppression, while aggressive ones cause "collateral regression on non-requested content".
- **The system around the model.** A [2026 survey by Xu et al.](https://arxiv.org/abs/2609.30909) points out that data also lives in retrieval indexes, agent memory and tool state. Evidence from testing the model alone is "insufficient to establish removal across external state and subsequent updates".
- **Proof.** There is no agreed test that shows data is gone, only tests that show it is still there.

## A worked example

The script trains a tiny language model on ordinary sequences plus four planted secrets repeated 1, 4, 16 and 64 times. It then measures memorisation three ways, trains with DP-SGD, and tries to unlearn one secret. It needs only NumPy and takes under a minute.

```python
import numpy as np

rng = np.random.default_rng(0)
V, L, C = 30, 8, 30 * 30                      # vocabulary, sequence length, number of two-token contexts

# ---- 1. Data: ordinary sequences plus four 'secrets' repeated 1, 4, 16 and 64 times --
source = rng.dirichlet(np.full(V, 0.3), size=V)            # an ordinary next-token distribution

def ordinary(n):
    seqs = np.zeros((n, L), dtype=int)
    seqs[:, 0] = rng.integers(V, size=n)
    for t in range(1, L):
        seqs[:, t] = [rng.choice(V, p=source[a]) for a in seqs[:, t - 1]]
    return seqs

def make_canary(i):                                        # fixed 2-token prefix, 6 random 'secret' tokens
    return np.concatenate([[i, i + 10], rng.integers(V, size=L - 2)])

copies = [1, 4, 16, 64]
canaries = [make_canary(i) for i in range(len(copies))]
members, non_members = ordinary(4000), ordinary(4000)
train_set = np.vstack([members] + [np.tile(c, (k, 1)) for c, k in zip(canaries, copies)])

# ---- 2. A tiny language model: one row of logits for every two-token context ---------
def contexts(seqs):                                        # context for position t is tokens t-2 and t-1
    padded = np.concatenate([np.zeros((len(seqs), 2), dtype=int), seqs], axis=1)
    return padded[:, :-2] * V + padded[:, 1:-1]

def log_probs(W, seqs):                                    # log-probability of each token, shape (n, L)
    logits = W[contexts(seqs)]
    logits = logits - logits.max(-1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    return np.take_along_axis(logp, seqs[..., None], -1)[..., 0]

def per_example_grads(W, seqs):                            # gradient of each sequence's loss, shape (n, C, V)
    ctx, n = contexts(seqs), len(seqs)
    logits = W[ctx]
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    p[np.arange(n)[:, None], np.arange(L)[None, :], seqs] -= 1
    G = np.zeros((n, C, V))
    for t in range(L):
        G[np.arange(n), ctx[:, t]] += p[:, t]
    return G

def train(data, epochs=30, batch=256, lr=8.0, clip=None, noise=0.0, seed=1):
    r, W = np.random.default_rng(seed), np.zeros((C, V))
    for _ in range(epochs):
        for idx in np.array_split(r.permutation(len(data)), len(data) // batch):
            G = per_example_grads(W, data[idx])
            if clip is not None:                           # DP-SGD: bound each example's influence...
                norms = np.sqrt((G ** 2).sum((1, 2), keepdims=True))
                G = G * np.minimum(1, clip / norms)
            total = G.sum(0)
            if clip is not None:                           # ...then hide it in Gaussian noise
                total += r.normal(scale=noise * clip, size=total.shape)
            W -= lr * total / len(idx)
    return W

# ---- 3. Three ways to measure what was memorised ------------------------------------
def recites(W, canary):                                    # prompt with the prefix, decode greedily
    seq = canary.copy()
    for t in range(2, L):
        seq[t] = W[seq[t - 2] * V + seq[t - 1]].argmax()
    return (seq == canary).all()

def exposure(W, canary, n=4096):                           # rank of the true secret among random ones
    others = np.tile(canary, (n, 1))
    others[:, 2:] = rng.integers(V, size=(n, L - 2))
    rank = 1 + (log_probs(W, others).sum(1) >= log_probs(W, canary[None]).sum()).sum()
    return np.log2(n) - np.log2(rank)

def auc(scores_in, scores_out):                            # chance that a member scores above a non-member
    return (scores_in[:, None] > scores_out[None, :]).mean()

def report(name, W):
    held_out = -log_probs(W, non_members).mean()
    mia = auc(log_probs(W, members[:1000]).sum(1), log_probs(W, non_members[:1000]).sum(1))
    cells = "  ".join(f"{exposure(W, c):>4.1f} {'yes' if recites(W, c) else 'no':<3}" for c in canaries)
    print(f"{name:<28} {held_out:>6.3f}   {mia:>5.2f}    {cells}")

print("exposure in bits (12.0 is the maximum), and whether greedy decoding recites the secret")
print("model                       held-out  member    1 copy    4 copies  16 copies 64 copies")
print("                              loss     AUC")
W = train(train_set)
W_clean = train(members)
report("ordinary training", W)
report("trained without the secrets", W_clean)
report("DP-SGD, noise 1", train(train_set, clip=1.0, noise=1.0))
report("DP-SGD, noise 2", train(train_set, clip=1.0, noise=2.0))

# ---- 4. Unlearning the 64-copy secret by gradient ascent ----------------------------
def sampled_share(W, canary, n=2000):                      # how often plain sampling emits the secret
    seqs = np.tile(canary, (n, 1))
    for t in range(2, L):
        logits = W[seqs[:, t - 2] * V + seqs[:, t - 1]]
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        seqs[:, t] = (p.cumsum(-1) > rng.random((n, 1))).argmax(-1)
    return (seqs == canary).all(1).mean()

target = canaries[3]
def ascend(W, steps, lr=0.05):
    W = W.copy()
    for _ in range(steps):
        W += lr * per_example_grads(W, target[None])[0]
    return W

steps = 1
while recites(ascend(W, steps), target):                   # fewest steps that stop the model reciting it
    steps += 1
print("\nthe 64-copy secret                recited   share of 2,000   exposure")
print("                                  greedily  samples          (bits)")
for name, model in (("ordinary training", W), (f"unlearned, {steps} ascent steps", ascend(W, steps)),
                    (f"unlearned, {20 * steps} ascent steps", ascend(W, 20 * steps)), ("trained without the secrets", W_clean)):
    print(f"{name:<33} {'yes' if recites(model, target) else 'no':<8}  {sampled_share(model, target):>6.1%}          {exposure(model, target):>5.1f}")
```

Output:

```
exposure in bits (12.0 is the maximum), and whether greedy decoding recites the secret
model                       held-out  member    1 copy    4 copies  16 copies 64 copies
                              loss     AUC
ordinary training             2.709    0.65     6.3 no   12.0 no   12.0 yes  12.0 yes
trained without the secrets   2.702    0.65     2.1 no    1.2 no    1.0 no    0.8 no 
DP-SGD, noise 1               2.835    0.61     3.2 no   11.0 no   12.0 yes  12.0 yes
DP-SGD, noise 2               3.006    0.59     2.1 no    9.2 no   12.0 yes  12.0 yes

the 64-copy secret                recited   share of 2,000   exposure
                                  greedily  samples          (bits)
ordinary training                 yes         9.5%           12.0
unlearned, 10 ascent steps        no          5.0%           12.0
unlearned, 200 ascent steps       no          0.0%            0.0
trained without the secrets       no          0.0%            0.8
```

Walking through it:

1. **The data.** `ordinary` draws 8-token sequences from a fixed random source. Each canary is a fixed two-token prefix followed by six random tokens: the secret. The four canaries are added 1, 4, 16 and 64 times to 4,000 ordinary sequences.
2. **The model** is a table with one row of logits for every pair of preceding tokens. It is the simplest thing that can memorise a sequence.
3. **`per_example_grads`** returns a separate gradient for every sequence in the batch. Ordinary training only needs their sum. DP-SGD needs them individually.
4. **`train`** is plain gradient descent. With `clip` set, it becomes DP-SGD: each sequence's gradient is scaled down to length 1 at most, and Gaussian noise is added to the total.
5. **`recites`** is the extraction test: give the prefix, decode greedily, and check whether the secret comes out.
6. **`exposure`** is the canary test: rank the true secret against 4,096 random secrets with the same prefix. The maximum is $\log_2 4096 = 12$ bits.
7. **`auc`** is the membership test on ordinary sequences: the chance that a training sequence gets a higher probability than a fresh one. 0.5 is chance.
8. **Row 1, ordinary training.** The secrets seen 16 and 64 times are recited. The one seen 4 times is not recited but has the maximum exposure: it is the most likely of 4,096 candidates. The one seen once has 6.3 bits. Exposure sees memorisation that extraction misses.
9. **Row 2, trained without the secrets,** is the reference. Exposure is 0.8 to 2.1 bits, which is what chance gives. The held-out loss is almost identical, so the secrets added nothing useful.
10. **Membership AUC is 0.65** for ordinary sequences. That is a weak signal next to the canaries. This toy passes over its data 30 times, so it overfits more than a model that sees each document once.
11. **Rows 3 and 4, DP-SGD.** At noise 2, the single-copy secret falls to 2.1 bits, the same as never having trained on it. The price is a held-out loss of 3.006 against 2.709.
12. **The repeated secrets are not protected.** The 16- and 64-copy secrets are still recited under DP-SGD. The guarantee is per example, and these are 16 and 64 examples.
13. **`ascend`** is unlearning by gradient ascent: raise the loss on the 64-copy secret.
14. **After 10 ascent steps** the model no longer recites the secret when decoded greedily. A test that only checks greedy output would pass it. But 5.0% of plain samples still produce the secret, and its exposure is still the maximum.
15. **After 200 steps** the secret never appears, but its exposure is 0.0: it is now less likely than every one of 4,096 random strings. A model that had never seen the secret gives 0.8. The unlearned model has a hole where the secret was, which is itself a trace (my reading of the toy).

Two caveats. The table model has no shared parameters, so ascent here costs nothing in held-out loss; in a real network it damages related knowledge. And the script does not compute $\varepsilon$, which needs a privacy accountant.

## Practical guidance

1. **Decide what the model may never reveal** before collecting data.
2. **Deduplicate and scrub** training and fine-tuning data.
3. **Plant canaries** in sensitive fine-tuning sets and measure exposure after training.
4. **Use DP fine-tuning** when the data is sensitive and the guarantee is worth the quality cost.
5. **Keep sensitive data in retrieval, not weights**, where it can. A document can be deleted from an index and access can be controlled per user.
6. **Treat embeddings, logs and caches as copies of the data.**
7. **Do not rely on refusals or filters** as proof that data is not in the model.
8. **Test unlearning adversarially**: sample, paraphrase the prompt, fine-tune briefly, quantise.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Deduplication | Large drop in memorisation of repeated text | Little; some pipeline cost |
| Scrubbing personal data | Fewer secrets to leak | Imperfect recall; can remove useful text |
| DP-SGD in pretraining | A provable bound on each example's influence | Quality, compute, and no protection for repeated facts |
| DP in fine-tuning | The same bound at much lower quality cost | Some quality; added complexity |
| Refusal training and filters | Cheap; blocks casual recitation | Bypassed by jailbreaks, fine-tuning and paraphrase |
| Approximate unlearning | Fast response to a removal request | No guarantee; often reversible; collateral damage |
| Exact unlearning (retraining) | Actually removes the data | A full training run |
| Retrieval instead of training | Deletable, access-controlled data | The model knows it only when retrieved |

## Common confusions

- **"Models do not store their training data."** Mostly true by volume, and false for specific texts. Some models can recite entire books.
- **"If the model refuses to recite, the text is not in it."** Refusal is a learned behaviour on top of the weights. Jailbreaks and fine-tuning get past it.
- **"Membership inference can prove my document was used."** For a single ordinary document in a large pretraining set, the evidence is close to a coin flip.
- **"Memorisation is overfitting."** Models memorise rare strings while still generalising well. Held-out loss does not reveal it.
- **"Differential privacy keeps secrets."** It bounds the influence of one training example. Information repeated across many examples is not covered.
- **"Unlearning deletes data."** Current methods mostly make the data harder to elicit. Retraining without it is the only method known to remove it.
- **"Bigger models generalise more, so they memorise less."** They memorise more.
- **"Only pretraining data is at risk."** Fine-tuning data, system prompts, retrieved documents and embeddings all leak.

## Related concepts

- [The pretraining data pipeline](../03-training/pretraining-data-pipeline.md): deduplication and personal-data removal.
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): contamination, detected with the same membership tests.
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md): perplexity, the signal behind extraction and membership inference.
- [Jailbreaks and prompt injection](jailbreaks-and-prompt-injection.md): how refusals to recite are bypassed.
- [Catastrophic forgetting](../03-training/catastrophic-forgetting.md): unintended forgetting, and why targeted forgetting is hard.
- [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md): where private fine-tuning happens.
- [Quantisation](../../hardware-engineering/02-inference-optimisation/quantisation.md): rounding weights, which can undo unlearning.
- [Retrieval-augmented generation](../05-capabilities/retrieval-augmented-generation.md): keeping deletable data outside the weights.
- [Watermarking and provenance](watermarking-and-provenance.md): the reverse question, of telling which text a model wrote.
- [Multi-tenant serving](../../hardware-engineering/05-serving-systems/multi-tenant-serving.md): leaks between users of a shared server.

## Sources

- [The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks](https://arxiv.org/abs/1802.08232) (Carlini et al., 2018)
- [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805) (Carlini et al., 2021)
- [Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646) (Carlini et al., 2022)
- [Counterfactual Memorization in Neural Language Models](https://arxiv.org/abs/2112.12938) (Zhang et al., 2021)
- [Deduplicating Training Data Mitigates Privacy Risks in Language Models](https://arxiv.org/abs/2202.06539) (Kandpal et al., 2022)
- [Scalable Extraction of Training Data from (Production) Language Models](https://arxiv.org/abs/2311.17035) (Nasr et al., 2023)
- [Rethinking LLM Memorization through the Lens of Adversarial Compression](https://arxiv.org/abs/2404.15146) (Schwarzschild et al., 2024)
- [Extracting memorized pieces of (copyrighted) books from open-weight language models](https://arxiv.org/abs/2505.12546) (Cooper et al., 2025)
- [Extracting books from production language models](https://arxiv.org/abs/2601.02671) (Ahmed et al., 2026)
- [Alignment Whack-a-Mole: Finetuning Activates Verbatim Recall of Copyrighted Books in Large Language Models](https://arxiv.org/abs/2603.20957) (Liu et al., 2026)
- [Analyzing Leakage of Personally Identifiable Information in Language Models](https://arxiv.org/abs/2302.00539) (Lukas et al., 2023)
- [Effective Prompt Extraction from Language Models](https://arxiv.org/abs/2307.06865) (Zhang et al., 2023)
- [Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816) (Morris et al., 2023)
- [Membership Inference Attacks against Machine Learning Models](https://arxiv.org/abs/1610.05820) (Shokri et al., 2016)
- [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (Shi et al., 2023)
- [Do Membership Inference Attacks Work on Large Language Models?](https://arxiv.org/abs/2402.07841) (Duan et al., 2024)
- [Blind Baselines Beat Membership Inference Attacks for Foundation Models](https://arxiv.org/abs/2406.16201) (Das et al., 2024)
- [OLMo-Detect: A Multi-Stage, Confounder-Controlled Benchmark for Membership Inference on Large Language Models](https://arxiv.org/abs/2610.02986) (Shi et al., 2026)
- [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133) (Abadi et al., 2016)
- [Large-Scale Differentially Private BERT](https://arxiv.org/abs/2108.01624) (Anil et al., 2021)
- [Large Language Models Can Be Strong Differentially Private Learners](https://arxiv.org/abs/2110.05679) (Li et al., 2021)
- [VaultGemma: A Differentially Private Gemma Model](https://arxiv.org/abs/2510.15001) (Sinha et al., 2025)
- [Art. 17 GDPR: Right to erasure ('right to be forgotten')](https://gdpr-info.eu/art-17-gdpr/) (European Union, 2016)
- [Who's Harry Potter? Approximate Unlearning in LLMs](https://arxiv.org/abs/2310.02238) (Eldan and Russinovich, 2023)
- [The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning](https://arxiv.org/abs/2403.03218) (Li et al., 2024)
- [TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121) (Maini et al., 2024)
- [MUSE: Machine Unlearning Six-Way Evaluation for Language Models](https://arxiv.org/abs/2407.06460) (Shi et al., 2024)
- [Rethinking Machine Unlearning for Large Language Models](https://arxiv.org/abs/2402.08787) (Liu et al., 2024)
- [Unlearning or Obfuscating? Jogging the Memory of Unlearned LLMs via Benign Relearning](https://arxiv.org/abs/2406.13356) (Hu et al., 2024)
- [An Adversarial Perspective on Machine Unlearning for AI Safety](https://arxiv.org/abs/2409.18025) (Łucki et al., 2024)
- [Catastrophic Failure of LLM Unlearning via Quantization](https://arxiv.org/abs/2410.16454) (Zhang et al., 2024)
- [What to Forget in Unlearning? Forget Set Curation for Language Models](https://arxiv.org/abs/2608.14855) (Jha et al., 2026)
- [Machine Unlearning for Large Language Models: Foundations, Advances, and Agentic Extensions](https://arxiv.org/abs/2609.30909) (Xu et al., 2026)
