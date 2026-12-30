# Watermarking and provenance

## In one sentence

A watermark is a hidden statistical pattern that a provider plants in a model's choice of words so that, later, anyone holding a secret key can test whether a piece of text came from that model; provenance is the wider problem of recording where content came from.

## Why it matters

- People want to know whether a model wrote something: teachers, editors, platforms, courts, and the teams who collect training data.
- Guessing from the text alone works poorly and accuses real people wrongly.
- A watermark gives a false-alarm rate that can be calculated in advance. No other text detector offers that.
- Watermarks are also easy to remove on purpose. Knowing exactly what they can and cannot show prevents misuse.
- In the EU, marking machine-generated content has been a legal duty for providers since 2 August 2026.

## Where this note fits

- [Decoding and sampling](../04-generation/decoding-and-sampling.md) explains how the next token is chosen. A watermark changes that one step and nothing else.
- [Probability essentials](../01-foundations/probability-essentials.md) covers the probability used in the detection test.
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md) covers perplexity, which detectors without a watermark rely on.
- [Memorisation and privacy](memorisation-and-privacy.md) asks which text a model was trained on. This note asks the reverse: which text a model wrote.

## Four ways to answer "did a model write this?"

| Approach | Who does the work | What it needs | Main weakness |
|---|---|---|---|
| **Statistical watermark** | The provider, at generation time | A secret key and enough text | Rewriting removes it |
| **Post-hoc detector** | Anyone, afterwards | Only the text | Unreliable, and biased against some writers |
| **Provenance metadata** | The tool that made the file | A signed record attached to the file | Stripped by copy and paste |
| **Retrieval from a log** | The provider | A database of everything it generated | Privacy, and one provider only |

![Diagram: the life of a text as five stages: generated, saved, shared, edited, checked. The watermark and the provider's log act when the text is generated, signed metadata when it is saved, and the detector only when it is checked. A cross marks where each is defeated: the watermark at editing, metadata at sharing, the log and the detector at checking.](../../visuals/diagrams/theory/08-safety/where-each-check-acts.svg)

Diagram: when each approach does its work (yellow), and what defeats it. A blue line shows how long its evidence lasts. Three of the four must act early, so they cannot help with a text that was never marked, signed or logged. The detector needs no preparation, but it has only the text to go on. The order of the middle stages is a typical one, and light editing often leaves a watermark readable. Source: [watermarking_and_provenance_diagrams.py](../../visuals/src/theory/08-safety/watermarking_and_provenance_diagrams.py).

The first three sections below cover watermarks. The later ones cover the other three approaches, then deployment and law.

## How a green-list watermark works

The best-known scheme is from [Kirchenbauer et al. (2023)](https://arxiv.org/abs/2301.10226). It is often called KGW after three of its authors. The idea is to tilt the model's word choice in a way that looks random without the key.

### Generation

At each step, before sampling the next token:

1. **Hash the previous token** together with a secret key. Use the result to seed a random number generator.
2. **Split the vocabulary** with that generator into a **green list** and a **red list**. The green list holds a fraction $\gamma$ of the tokens, often a quarter or a half.
3. **Add a constant $\delta$** to the logit of every green token.
4. **Sample as usual** from the adjusted distribution.

The split changes at every position, because it depends on the previous token. A reader sees ordinary text. The generator has leaned towards green tokens throughout.

The paper also describes a "hard" version that forbids red tokens outright. It is easy to analyse and damages the text. The soft version with $\delta$ is the one in use, and the reason is entropy:

- When many next tokens are plausible, a small push is enough to pick a green one.
- When one token is nearly certain, the push changes nothing, and the right token is still produced.

### Detection

Detection needs the key and the text. It does not need the model.

1. For each token, recompute the green list from the token before it.
2. Count the green tokens, $g$, out of $T$ scored tokens.
3. Compare with chance. Text written without the key lands on green with probability $\gamma$ per token.

The comparison is a standard z-score:

$$z = \frac{g - \gamma T}{\sqrt{T\,\gamma\,(1-\gamma)}}$$

- The numerator is the surplus of green tokens over what chance predicts.
- The denominator is the spread chance would produce.
- A large $z$ means the surplus is too big to be luck.

The paper works through the threshold $z > 4$: "the probability of a false positive is" $3 \times 10^{-5}$, about one in 30,000. That number comes from the test, not from an experiment, which is the special thing about a watermark. The authors call these "interpretable p-values".

![Animation: a keyed green list raising half the vocabulary's bars during generation, then a detector's z-score climbing with text length](../../visuals/gifs/theory/08-safety/watermark-green-list.gif)

Animation: generation, then detection. The previous token and the key pick a green list, every green token's logit gets $\delta = 2$ added, and a token is sampled; the next position gets a new list. The detector re-hashes the text and counts the green tokens. The scores are block A of the worked example below, which uses $\gamma = 0.5$: 3.6 at 25 tokens, still under the threshold, then 5.1, 7.1 and 9.9 at 50, 100 and 200. The twelve-word vocabulary, its probabilities and the pattern of green squares are illustrative. Source: [watermarking_and_provenance.py](../../visuals/src/theory/08-safety/watermarking_and_provenance.py).

### Two knobs

| Knob | Raising it | Cost |
|---|---|---|
| $\delta$, the push | More green tokens, so shorter texts are detectable | Text drifts further from what the model would have written |
| $\gamma$, the green fraction | Changes how much each green token counts as evidence | Little on its own; it interacts with $\delta$ |

The paper's example uses $\gamma = 0.25$ and $\delta = 2$.

## What limits detection

Three things decide whether a watermarked text can be recognised.

### Length

If a fraction $q$ of tokens is green in watermarked text, the expected score is:

$$z \approx \frac{(q - \gamma)}{\sqrt{\gamma(1-\gamma)}}\,\sqrt{T}$$

The score grows with the square root of the length (my arithmetic, from the formula above). Four times the text gives twice the score. A tweet may be too short. An essay is not. The KGW abstract claims detection from "as few as 25 tokens" in good conditions.

### Entropy

**Entropy** here means how open the model's next-token choice is. A watermark can only act where there is a choice.

- A poem or an opinion piece has high entropy. Many words would do.
- A sorting function, a legal citation or a date has low entropy. There is one right answer.

The KGW paper states the problem plainly: "it is difficult to watermark low entropy text, as any changes to the choice of tokens may result in high perplexity, unexpected tokens that degrade the quality of the text". Code and factual answers are therefore weakly watermarked. [Kuditipudi et al. (2023)](https://arxiv.org/abs/2307.15593) found that only about a quarter of short instruction-following answers were detectable.

### Edits

Each scored token depends on its neighbours through the hash. Changing a token breaks its own score and the score of the tokens hashed from it.

![Diagram: a sentence of eleven tokens with one of them replaced. Below it, each score spans a token and the two before it. The three scores that span the replaced token are crossed out and the other six are ticked. Two bars show the average z-score of a 200-token text falling from 9.9 to 5.2 when 20% of its tokens are replaced.](../../visuals/diagrams/theory/08-safety/one-edit-three-scores.svg)

Diagram: what one replaced token (yellow) does when the hash covers the two tokens before each one, as in the worked example below. Three scores were computed from that token, so all three are now down to chance. The other six are untouched. The sentence is made up, with one word per token. The bars are the worked example's green-list scores, and each replaced token there is a random one. Source: [watermarking_and_provenance_diagrams.py](../../visuals/src/theory/08-safety/watermarking_and_provenance_diagrams.py).

- Light editing leaves most of the signal. [Kirchenbauer et al. (2023)](https://arxiv.org/abs/2306.04634) found that watermarks "remain detectable even after human and machine paraphrasing", but more text is needed: "after strong human paraphrasing the watermark is detectable after observing 800 tokens on average, when setting a 1e-5 false positive rate".
- A longer hash window (more previous tokens) makes the pattern harder to work out from samples, and makes each edit more destructive (my reading). [Zhao et al. (2023)](https://arxiv.org/abs/2306.17439) go to the other extreme: one fixed green list for every position, which survives edits best.

### Repeated text

The green list for a context is always the same. The KGW paper gives the example of a two-word name whose second word happens to be green: a human text that repeats the name many times collects green tokens by accident. Detectors therefore score each distinct run of tokens once.

## Watermarks that leave the distribution alone

The green-list scheme changes the probabilities the model samples from. A second family does not. It replaces the random numbers used for sampling with numbers derived from the key.

### The idea

Sampling needs randomness. Normally that randomness is thrown away. [Aaronson (2022)](https://scottaaronson.blog/?p=6823), then working at OpenAI, described the alternative: choose the next token "pseudorandomly, using a cryptographic pseudorandom function, whose key is known only to OpenAI". To a user the output is still a fair sample from the model. To the key holder the choices line up with the key far too well.

His own illustration covers the simplest case. If several tokens are equally likely, pick whichever one the keyed function scores highest. The choice "would look uniformly random to someone who didn't know the key".

### One concrete rule

The general case can be handled like this (the worked example below uses it):

1. From the key and the recent tokens, derive a number $u_i$ between 0 and 1 for every token $i$ in the vocabulary.
2. Pick the token with the largest $u_i^{1/p_i}$, where $p_i$ is the model's probability for token $i$.

Token $i$ wins with probability exactly $p_i$ when the $u_i$ are uniform (a standard result: $-\ln u_i / p_i$ is an exponential waiting time with rate $p_i$, and the shortest of several waits belongs to $i$ with probability $p_i$). So over many keys the output distribution is unchanged.

Detection looks at the $u$ of each token that was actually chosen. In ordinary text those are uniform. In watermarked text they are crowded near 1, most of all where the chosen token was unlikely.

### Variants

- **Distortion-free with a key sequence.** [Kuditipudi et al. (2023)](https://arxiv.org/abs/2307.15593) take the numbers from a long keyed sequence instead of hashing recent tokens. The detector aligns the text against the sequence. They report detection from 35 tokens "even after corrupting between" 40 and 50% of the tokens by random edits. Their name for the rule above is exponential minimum sampling.
- **Undetectable.** [Christ et al. (2023)](https://arxiv.org/abs/2306.09194) give a construction with a cryptographic guarantee: "without the secret key, it is computationally intractable to distinguish watermarked outputs from those of the original model".
- **Tournament sampling.** [Dathathri et al. (2024)](https://www.nature.com/articles/s41586-024-08025-4) describe SynthID-Text, used in Google's Gemini. Several candidate tokens are drawn from the model. They are paired off, and in each pair the one with the higher keyed score goes through. The final winner is emitted.
- **Sentence level.** [Hou et al. (2023)](https://arxiv.org/abs/2310.03991) mark the meaning of whole sentences instead of single tokens, so that rewording a sentence does not erase the mark.
- **Multi-bit.** [Qu et al. (2024)](https://arxiv.org/abs/2401.16820) embed a message, such as a user ID, so that a text can be traced to an account and not only to a model.

### The catch

With a fixed key, the same context always produces the same numbers, and so the same token. Text can fall into loops, and the same prompt can give the same answer every time. Real schemes detect repeated contexts and sample those normally. The SynthID-Text paper calls this "repeated context masking" and accepts "some reduction to inter-response diversity" as the price.

## Attacks

A watermark has two security goals. Attackers aim at both.

| Goal | Attack | What the attacker wants |
|---|---|---|
| Marked text stays marked | **Scrubbing** | Pass model text off as human |
| Unmarked text stays unmarked | **Spoofing** | Make text look as if a given model wrote it |

### Scrubbing

- **Paraphrase with another model.** Aaronson conceded this in 2022, saying that if someone used another AI to paraphrase the output, "we're not going to be able to detect that". [Krishna et al. (2023)](https://arxiv.org/abs/2303.13408) built a paraphrasing model for the purpose and showed that it evades watermarks and other detectors.
- **Translate** to another language and back.
- **Ask the model itself** to do something reversible. OpenAI's example is "asking the model to insert a special character in between every word and then deleting that character".
- **Repeat.** [Sadasivan et al. (2023)](https://arxiv.org/abs/2303.11156) paraphrase recursively, trading a little quality for less signal each round.

[Zhang et al. (2023)](https://arxiv.org/abs/2311.04378) argue this is not a flaw of particular schemes. They prove that "strong watermarking is impossible to achieve" given two things an attacker can plausibly get:

1. A **quality oracle**: something that can tell whether a rewritten answer is still good.
2. A **perturbation oracle**: something that can make small random changes that often keep the quality.

The attacker takes many small steps, keeping the ones that preserve quality, until the text has wandered far from the original. The attack does not need the key, or even to know which scheme is in use.

### Spoofing and stealing

Spoofing matters because a watermark may be used as evidence. A forged mark could pin harmful text on a provider or on a user.

- [Jovanović et al. (2024)](https://arxiv.org/abs/2402.19361) query a watermarked model, estimate which tokens it favours in which contexts, and use that to forge or remove the mark: "for under \$50 an attacker can both spoof and scrub state-of-the-art schemes previously considered safe, with average success rate of over 80%".
- [Gu et al. (2023)](https://arxiv.org/abs/2312.04469) train a second model on watermarked output. The student learns to produce the watermark itself, which is a route to spoofing.
- [Omidi et al. (2026)](https://arxiv.org/abs/2603.03410) analyse SynthID-Text and describe a "layer inflation attack" against one of its two scoring methods.

### Open weights

A watermark lives in the sampling code, not in the weights. Anyone running the model themselves can switch it off. The SynthID-Text authors say so directly: "enforcing watermarking on these models deployed in a decentralized manner is difficult".

Gu et al. show a partial answer. A model can be trained to produce watermarked text by itself, with no special sampler. They also find the limit: the learned watermark is lost "under fine-tuning on normal text".

## Watermarks and training data

Watermarks leave traces in models trained on watermarked text.

- [Sander et al. (2024)](https://arxiv.org/abs/2402.14904) call this **radioactivity**. If a model is fine-tuned on another model's watermarked output, the watermark can be detected in what the new model writes. They report detection "even when as little as" 5% of the training text is watermarked.
- This gives a provider a way to test whether its outputs were used to train a competitor. See [Distillation and synthetic data](../03-training/distillation-and-synthetic-data.md).
- It also gives data teams a way to keep machine-written text out of a training set, if the major providers mark their output and share detectors. See [The pretraining data pipeline](../03-training/pretraining-data-pipeline.md).

## Detection without a watermark

Most text has no watermark. Post-hoc detectors try to tell from the text alone.

### Methods

| Method | Idea | Example |
|---|---|---|
| **Trained classifier** | Train a model on labelled human and machine text | The OpenAI classifier (2023) |
| **Zero-shot statistics** | Machine text is unusually probable under a language model | [DetectGPT](https://arxiv.org/abs/2301.11305), [Binoculars](https://arxiv.org/abs/2401.12070) |
| **Feature search** | Combine probabilities from several weak models | [Ghostbuster](https://arxiv.org/abs/2305.15047) |

DetectGPT rests on one observation: text sampled from a model sits at a local peak of that model's probability, so small rewrites make it less likely. Human text does not behave that way. Binoculars compares how two related models score the same text. Its authors report catching "over 90% of generated samples from ChatGPT (and other LLMs) at a false positive rate of 0.01%".

### Why they disappoint

- **They do not transfer.** [Dugan et al. (2024)](https://arxiv.org/abs/2405.07940) built RAID, a benchmark of over 6 million generations, and found that detectors "are easily fooled by adversarial attacks, variations in sampling strategies, repetition penalties, and unseen generative models".
- **They are evaded cheaply.** Krishna et al. report that paraphrasing "drops detection accuracy of DetectGPT from 70.3% to 4.6% (at a constant false positive rate of 1%)".
- **They accuse the wrong people.** [Liang et al. (2023)](https://arxiv.org/abs/2304.02819) ran seven detectors on 91 essays written by non-native English speakers for a language test. The average false positive rate was 61.22%, and 97.80% of the essays were flagged by at least one detector. The wrongly flagged essays had low perplexity: plain vocabulary and simple sentences look like a model.
- **Providers have withdrawn them.** [OpenAI's classifier](https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text/) caught 26% of machine text and wrongly flagged 9% of human text in its own evaluation. The page now says it "is no longer available due to its low rate of accuracy".

### The ceiling

Sadasivan et al. prove a bound: the best possible detector gets worse as the distribution of machine text gets closer to that of human text. Better models leave less to detect.

[Chakraborty et al. (2023)](https://arxiv.org/abs/2304.04736) give the other half. Detection stays possible unless the two distributions are identical, but "the sample size needed for detection increases". Both results agree on the practical point (my reading): short single texts from strong models cannot be judged reliably.

A watermark escapes this ceiling because it does not rely on machine text being worse or different in style. It adds a difference that only the key holder can see.

### Base rates

Even a good detector misleads when most writers are honest. Suppose 10% of essays are machine-written. A detector that wrongly flags 1% of honest work still produces many false accusations, because honest work is nine times more common. The worked example below does the arithmetic. This is the same base-rate effect described in [Probability essentials](../01-foundations/probability-essentials.md).

![Diagram: a block of squares stands for 10,000 essays, 1,000 of them written with AI. Beside it are the essays that three detectors flag. The first catches 260 and accuses 810 honest writers, the second catches 900 and accuses 90, and a watermark test catches 900 and accuses 0.3.](../../visuals/diagrams/theory/08-safety/detector-base-rates.svg)

Diagram: the three detectors of the worked example's block E, with every area to scale. With the first classifier, more honest writers are accused (yellow) than AI essays are caught. Its rates are the ones OpenAI reported for its own classifier. The other two catch 90% by assumption. The watermark test's 0.3 is an average over many such piles, drawn as a speck of the right area. It holds only if every AI essay was watermarked. Source: [watermarking_and_provenance_diagrams.py](../../visuals/src/theory/08-safety/watermarking_and_provenance_diagrams.py).

## Provenance metadata

A different approach gives up on analysing the content and attaches a record to it.

### Content Credentials

The [C2PA](https://c2pa.org/) standard defines **Content Credentials**, which its site says "function like a nutrition label for digital content". According to the [C2PA explainer](https://spec.c2pa.org/specifications/specifications/2.2/explainer/Explainer.html):

- The record is called a **manifest**. It is "a cryptographically bound structure that records an asset's provenance".
- It holds **assertions**: statements about where the file came from, how it was edited, and whether AI was used.
- It is signed, so a viewer can check that the file and the record have not changed since signing.

### Limits

- **It is opt-in.** The explainer answers its own question, "Should I distrust media without Content Credentials?", with "Maybe". A missing record proves nothing.
- **It is easily lost.** Metadata sits in the file, beside the content. A screenshot or a copy and paste leaves it behind.
- **Text has no container.** A photo is a file. A paragraph pasted into an email is only characters (my reading). OpenAI describes text metadata as research where "it is too early to gauge how effective the approach will be".

The standard has an answer for lost records, called a **soft binding**: an invisible watermark or a fingerprint in the content that lets the record be looked up again. So metadata and watermarks are used together. The metadata carries the detail. The watermark survives the journey.

### Keeping a log

A provider could store everything it generates and search the store later. Krishna et al. propose this as a defence against paraphrasing: search for past outputs with similar meaning. It "must be maintained by a language model API provider".

Aaronson raised the objection in 2022: "it would raise some serious privacy concerns". A lookup service reveals what other people asked for.

## Deployment and law

### What providers have done

- **Google** deployed SynthID-Text in Gemini. The paper describes it as "a production-ready text watermarking scheme that preserves text quality and enables high detection accuracy, with minimal latency overhead", and reports a live test on nearly 20 million Gemini responses which, it says, confirmed that text quality was preserved.
- **OpenAI** said in 2024 that it had developed a text watermarking method "that we continue to consider as we research alternatives". [The statement](https://openai.com/index/understanding-the-source-of-what-we-see-and-hear-online/) says the method is "highly accurate and even effective against localized tampering, such as paraphrasing" but "less robust against globalized tampering". It adds a fairness worry: the watermark "could stigmatize use of AI as a useful writing tool for non-native English speakers".

The two decisions show the trade-off. A watermark tells the truth about which tool was used. Whether that fact should count against the writer is a separate question.

### The EU AI Act

[Article 50(2)](https://artificialintelligenceact.eu/article/50/) of the AI Act requires providers of generative systems to ensure outputs are "marked in a machine-readable format and detectable as artificially generated or manipulated". The technical solutions must be "effective, interoperable, robust and reliable as far as this is technically feasible".

- The duty covers text as well as audio, images and video.
- There is an exemption where a system performs "an assistive function for standard editing".
- The obligations have applied since 2 August 2026, according to the [Commission's guidelines page](https://digital-strategy.ec.europa.eu/en/policies/guidelines-ai-transparency-obligations).
- A voluntary [Code of Practice](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) sets out how to comply. The Commission says about 190 organisations had signed by the end of July 2026.
- Deployers have a separate duty to label deepfakes visibly. The [Commission's questions and answers](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act) say they "cannot simply rely on the machine-readable marking embedded in the content by the provider".

The phrase "as far as this is technically feasible" carries a lot of weight for text, given the attacks above (my reading). I have not read the code's technical annexes, so this note does not say which text-marking methods it accepts.

## A worked example

The script builds a toy language model, watermarks its output in two ways, and measures what the sections above describe: length, strength, edits, entropy and base rates. It needs only NumPy and runs in under a minute.

```python
import math
import numpy as np

rng = np.random.default_rng(0)
V = 400                                                   # vocabulary size

def make_model(spread):                                   # a toy language model: next token depends on the last
    logits = rng.normal(scale=spread, size=(V, V))
    probs = np.exp(logits - logits.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True)

def with_prompt(model):                                   # each text has its own prompt, which favours some tokens
    tilted = model * np.exp(rng.normal(size=V))
    return tilted / tilted.sum(1, keepdims=True)

def entropy_bits(model):
    return -(model * np.log2(model)).sum(1).mean()

# ---- 1. The secret key turns the two previous tokens into V repeatable random numbers
KEY = np.uint64(0x5DEECE66D)                              # known only to the provider

def keyed_random(prev2, prev1):                           # one number in [0, 1) per candidate next token
    x = np.arange(V, dtype=np.uint64) + np.uint64((prev2 * V + prev1) * V) + KEY
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)     # a standard bit-mixing hash
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (x ^ (x >> np.uint64(31))) / 2.0 ** 64

def generate(model, length, scheme="none", delta=2.0):
    tokens, seen = [int(t) for t in rng.integers(V, size=2)], set()
    while len(tokens) < length + 2:
        context = (tokens[-2], tokens[-1])
        p, u = model[tokens[-1]], keyed_random(*context)
        marked = scheme != "none" and context not in seen # a repeated context is sampled normally
        seen.add(context)
        if marked and scheme == "green":                  # add delta to the logit of every green token
            p = p * np.exp(delta * (u < 0.5))
            p = p / p.sum()
        if marked and scheme == "exponential":            # pick the token with the largest u ** (1 / p)
            tokens.append(int(np.argmax(np.log(u) / p)))
        else:
            tokens.append(int(rng.choice(V, p=p)))
    return np.array(tokens)

# ---- 2. Detection needs the key and the text, not the model -------------------------
def numbers_for(tokens):                                  # the keyed number of each distinct three-token run
    runs = sorted({(int(tokens[i - 2]), int(tokens[i - 1]), int(tokens[i])) for i in range(2, len(tokens))})
    return np.array([keyed_random(a, b)[c] for a, b, c in runs])

def z_green(tokens):                                      # how many more green tokens than chance predicts?
    u = numbers_for(tokens)
    return ((u < 0.5).sum() - 0.5 * len(u)) / math.sqrt(0.25 * len(u))

def z_exponential(tokens):                                # are the chosen tokens' numbers unusually close to 1?
    u = numbers_for(tokens)
    return (-np.log(1 - u).sum() - len(u)) / math.sqrt(len(u))

def perplexity(model, tokens):
    return math.exp(-np.log(model[tokens[1:-1], tokens[2:]]).mean())

def trial(model, length, scheme, delta=2.0, edit=0.0, n=200):
    detector = z_exponential if scheme == "exponential" else z_green
    zs, ppl = [], []
    for _ in range(n):
        prompted = with_prompt(model)
        tokens = generate(prompted, length, scheme, delta)
        ppl.append(perplexity(prompted, tokens))
        swap = rng.random(len(tokens)) < edit             # an editor replaces some tokens with random ones
        tokens = np.where(swap, rng.integers(V, size=len(tokens)), tokens)
        zs.append(detector(tokens))
    return np.mean(np.array(zs) > 4), np.mean(zs), np.mean(ppl)

model = make_model(2.0)
print(f"model entropy: {entropy_bits(with_prompt(model)):.1f} bits per token.  Flag a text when z > 4.\n")

print("A. length of text    green list, delta 2       exponential")
for length in (25, 50, 100, 200):
    a, b = trial(model, length, "green"), trial(model, length, "exponential")
    print(f"   {length:>4} tokens       detected {a[0]:>4.0%} (z {a[1]:>4.1f})   detected {b[0]:>4.0%} (z {b[1]:>4.1f})")

print("\nB. 100 tokens              detected   mean z   perplexity")
for name, scheme, delta in (("no watermark", "none", 0), ("green list, delta 1", "green", 1), ("green list, delta 2", "green", 2),
                            ("green list, delta 4", "green", 4), ("exponential", "exponential", 0)):
    rate, z, ppl = trial(model, 100, scheme, delta)
    print(f"   {name:<22} {rate:>6.1%}    {z:>5.1f}    {ppl:>6.1f}")

print("\nC. 200 tokens, after an editor replaces a share of the tokens with random ones")
for edit in (0.0, 0.2, 0.4, 0.6, 0.8):
    a, b = trial(model, 200, "green", edit=edit), trial(model, 200, "exponential", edit=edit)
    print(f"   {edit:>4.0%} replaced      detected {a[0]:>4.0%} (z {a[1]:>4.1f})   detected {b[0]:>4.0%} (z {b[1]:>4.1f})")

predictable = make_model(12.0)
a, b = trial(predictable, 200, "green"), trial(predictable, 200, "exponential")
print(f"\nD. predictable text ({entropy_bits(with_prompt(predictable)):.1f} bits per token), 200 tokens")
print(f"                      detected {a[0]:>4.0%} (z {a[1]:>4.1f})   detected {b[0]:>4.0%} (z {b[1]:>4.1f})")

print("\nE. 10,000 essays, 1,000 of them written with AI   caught   honest writers flagged   flags that are wrong")
for name, hit, false_alarm in (("classifier: catches 26%, 9% false alarms", 0.26, 0.09),
                               ("classifier: catches 90%, 1% false alarms", 0.90, 0.01),
                               ("watermark test, z > 4, catches 90%", 0.90, 0.5 * math.erfc(4 / math.sqrt(2)))):
    rightly, wrongly = 1000 * hit, 9000 * false_alarm
    print(f"   {name:<45} {rightly:>6.0f}   {wrongly:>19.1f}   {wrongly / (wrongly + rightly):>19.2%}")
```

Output:

```
model entropy: 5.4 bits per token.  Flag a text when z > 4.

A. length of text    green list, delta 2       exponential
     25 tokens       detected  33% (z  3.6)   detected 100% (z 17.0)
     50 tokens       detected  92% (z  5.1)   detected 100% (z 23.8)
    100 tokens       detected 100% (z  7.1)   detected 100% (z 33.7)
    200 tokens       detected 100% (z  9.9)   detected 100% (z 46.9)

B. 100 tokens              detected   mean z   perplexity
   no watermark             0.0%     -0.0      46.5
   green list, delta 1     51.0%      4.1      47.3
   green list, delta 2    100.0%      7.1      49.3
   green list, delta 4    100.0%      9.5      54.2
   exponential            100.0%     33.4      45.4

C. 200 tokens, after an editor replaces a share of the tokens with random ones
     0% replaced      detected 100% (z  9.9)   detected 100% (z 46.6)
    20% replaced      detected  90% (z  5.2)   detected 100% (z 23.4)
    40% replaced      detected   5% (z  2.1)   detected  99% (z 10.1)
    60% replaced      detected   0% (z  0.7)   detected  24% (z  3.0)
    80% replaced      detected   0% (z  0.3)   detected   0% (z  0.3)

D. predictable text (0.7 bits per token), 200 tokens
                      detected   1% (z  1.7)   detected  48% (z  3.9)

E. 10,000 essays, 1,000 of them written with AI   caught   honest writers flagged   flags that are wrong
   classifier: catches 26%, 9% false alarms         260                 810.0                75.70%
   classifier: catches 90%, 1% false alarms         900                  90.0                 9.09%
   watermark test, z > 4, catches 90%               900                   0.3                 0.03%
```

Walking through it:

1. **`make_model`** builds a table of next-token probabilities for a 400-token vocabulary. `spread` controls how peaked each row is: a larger spread means more predictable text.
2. **`with_prompt`** tilts the table towards a random set of tokens. It stands in for the prompt, so that every text comes from a slightly different distribution, as in real use.
3. **`keyed_random`** is the heart of both schemes. It hashes the secret key with the two previous tokens and returns one repeatable number per candidate token. Without the key the numbers cannot be reproduced.
4. **`generate`, green scheme.** Tokens whose number is below 0.5 are green, so $\gamma = 0.5$. Each green token's probability is multiplied by $e^{\delta}$, which is the same as adding $\delta$ to its logit.
5. **`generate`, exponential scheme.** The token with the largest $u^{1/p}$ is chosen. The code compares $\ln(u)/p$, which gives the same winner.
6. **`seen`** is the repeated-context rule. If the same two-token context has already appeared in this text, the token is sampled normally. Without it the exponential scheme falls into loops.
7. **`numbers_for`** is the detector's first step: look up the keyed number of every distinct three-token run. It uses the key and the text only.
8. **`z_green`** is the formula from earlier with $\gamma = 0.5$. **`z_exponential`** sums $-\ln(1-u)$, which averages 1 per token in unmarked text, and standardises the total.
9. **`trial`** generates 200 texts, optionally replaces a share of tokens at random, and reports how many pass $z > 4$.
10. **Block A, length.** The green score goes 3.6, 5.1, 7.1, 9.9 as the length doubles each time: a factor of about $\sqrt{2}$ per doubling. At 25 tokens only a third of texts are caught. At 100, all are.
11. **Block B, strength.** With no watermark nothing is flagged. Raising $\delta$ from 1 to 4 raises the score from 4.1 to 9.5 and the perplexity from 47.3 to 54.2 against 46.5 unmarked. The exponential scheme's perplexity, 45.4, is level with unmarked text within the noise of 200 samples.
12. **Block C, edits.** Replacing a token spoils three scored runs: its own and the two that use it as context. At 20% replaced, $0.8^3 \approx 51\%$ of runs survive and the green score halves, from 9.9 to 5.2. At 40% the green watermark is gone. The exponential one lasts until about 60%.
13. **Block D, entropy.** On predictable text, at 0.7 bits per token, the green watermark is detected 1% of the time at 200 tokens. There is almost no choice to tilt. The exponential scheme manages 48%.
14. **Block E, base rates.** OpenAI's reported rates, applied to 10,000 essays of which 1,000 are machine-written, flag 810 honest writers and catch 260 others: three flags in four are wrong. A far better classifier still accuses 90 honest writers. The watermark test at $z > 4$ accuses 0.3.

Four caveats (my reading of the toy):

- The exponential scheme looks much stronger than the green list here. That reflects this toy's settings and high entropy, not a general ranking.
- The exponential detector's $z > 4$ cut-off is rougher than the green one. Its score is not bell-shaped at these lengths, so a real detector computes an exact p-value.
- Random token replacement is a crude attack. A paraphrasing model changes more of the text while keeping its meaning.
- Block E assumes the watermark was applied to every machine-written essay and not scrubbed. That is the assumption most likely to fail.

## Practical guidance

1. **Decide what the answer will be used for.** Sorting training data tolerates errors. Accusing a person does not.
2. **Never treat a post-hoc detector score as proof** about one person's writing.
3. **Fix the false-positive rate first**, then ask how much text is needed to reach it.
4. **Expect weak watermarks on code, short answers and factual text.**
5. **Treat a missing watermark as no information.** Open models, other providers and scrubbed text all lack one.
6. **Treat a present watermark as strong but forgeable evidence** unless the scheme is designed against spoofing.
7. **Keep the key secret and limit detector queries.** Repeated queries let an attacker test edits until the mark disappears (my reading).
8. **For images, audio and video, combine** signed metadata with a watermark that survives re-encoding.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Green-list watermark | Simple; public analysis; calculable false alarms | Changes the output distribution; weaker on low-entropy text |
| Larger $\delta$ | Detection from shorter text | Text quality |
| Distortion-free watermark | No change in quality on average | Less variety between responses; repeated contexts need care |
| Longer hash window | Pattern is harder to learn from samples | Less robust to edits |
| Fixed green list | Most robust to edits | The same tilt everywhere, which is easier to learn (my reading) |
| Public detector | Anyone can check | Easier to attack by trial and error |
| Post-hoc detector | Works on any text, no co-operation needed | No guarantee; bias; easily evaded |
| Signed metadata | Rich, verifiable history | Lost on copy; opt-in; poor fit for plain text |
| Output log | Exact matching | Privacy; storage; one provider only |

## Common confusions

- **"A watermark is hidden text or invisible characters."** For language models it is a statistical bias in ordinary word choices. Nothing is inserted.
- **"A watermark proves a human did not write it."** It shows the text carries a pattern that chance would rarely produce. Spoofing and quoting can put that pattern into text a model did not write for this person.
- **"No watermark means a human wrote it."** Most models have none, and one that exists can be removed.
- **"Detection needs the model."** It needs the key and the tokeniser. The test is a count.
- **"Watermarking and AI detection are the same thing."** A watermark is planted in advance by the provider. A detector guesses afterwards from style.
- **"Distortion-free means undetectable by statistics."** It means the output distribution is unchanged on average over keys. With the key, the pattern is obvious.
- **"A detector that is 99% accurate is safe to use."** It depends on how rare machine text is in the pile. With mostly honest writers, most flags can still be wrong.
- **"Paraphrasing always removes a watermark."** Light paraphrasing weakens it. Thorough rewriting by another model removes it.

## Related concepts

- [Decoding and sampling](../04-generation/decoding-and-sampling.md): the sampling step that a watermark modifies.
- [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md): another change to the logits before sampling, for a different purpose.
- [Probability essentials](../01-foundations/probability-essentials.md): the probability behind the z-score and base rates.
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md): perplexity, the signal that post-hoc detectors use.
- [Memorisation and privacy](memorisation-and-privacy.md): membership inference, the mirror-image detection problem.
- [Jailbreaks and prompt injection](jailbreaks-and-prompt-injection.md): the same pattern of attack and adaptive counter-attack.
- [Distillation and synthetic data](../03-training/distillation-and-synthetic-data.md): training on model output, where radioactivity applies.
- [The pretraining data pipeline](../03-training/pretraining-data-pipeline.md): filtering machine-written text out of training data.
- [Speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md): a serving optimisation that a watermark has to be made compatible with.

## Sources

- [My AI Safety Lecture for UT Effective Altruism](https://scottaaronson.blog/?p=6823) (Aaronson, 2022)
- [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226) (Kirchenbauer et al., 2023)
- [On the Reliability of Watermarks for Large Language Models](https://arxiv.org/abs/2306.04634) (Kirchenbauer et al., 2023)
- [Provable Robust Watermarking for AI-Generated Text](https://arxiv.org/abs/2306.17439) (Zhao et al., 2023)
- [Robust Distortion-free Watermarks for Language Models](https://arxiv.org/abs/2307.15593) (Kuditipudi et al., 2023)
- [Undetectable Watermarks for Language Models](https://arxiv.org/abs/2306.09194) (Christ et al., 2023)
- [Scalable watermarking for identifying large language model outputs](https://www.nature.com/articles/s41586-024-08025-4) (Dathathri et al., 2024)
- [On Google's SynthID-Text LLM Watermarking System: Theoretical Analysis and Empirical Validation](https://arxiv.org/abs/2603.03410) (Omidi et al., 2026)
- [SemStamp: A Semantic Watermark with Paraphrastic Robustness for Text Generation](https://arxiv.org/abs/2310.03991) (Hou et al., 2023)
- [Provably Robust Multi-bit Watermarking for AI-generated Text](https://arxiv.org/abs/2401.16820) (Qu et al., 2024)
- [Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense](https://arxiv.org/abs/2303.13408) (Krishna et al., 2023)
- [Can AI-Generated Text be Reliably Detected?](https://arxiv.org/abs/2303.11156) (Sadasivan et al., 2023)
- [On the Possibilities of AI-Generated Text Detection](https://arxiv.org/abs/2304.04736) (Chakraborty et al., 2023)
- [Watermarks in the Sand: Impossibility of Strong Watermarking for Generative Models](https://arxiv.org/abs/2311.04378) (Zhang et al., 2023)
- [Watermark Stealing in Large Language Models](https://arxiv.org/abs/2402.19361) (Jovanović et al., 2024)
- [On the Learnability of Watermarks for Language Models](https://arxiv.org/abs/2312.04469) (Gu et al., 2023)
- [Watermarking Makes Language Models Radioactive](https://arxiv.org/abs/2402.14904) (Sander et al., 2024)
- [DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature](https://arxiv.org/abs/2301.11305) (Mitchell et al., 2023)
- [Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text](https://arxiv.org/abs/2401.12070) (Hans et al., 2024)
- [Ghostbuster: Detecting Text Ghostwritten by Large Language Models](https://arxiv.org/abs/2305.15047) (Verma et al., 2023)
- [RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors](https://arxiv.org/abs/2405.07940) (Dugan et al., 2024)
- [GPT detectors are biased against non-native English writers](https://arxiv.org/abs/2304.02819) (Liang et al., 2023)
- [New AI classifier for indicating AI-written text](https://openai.com/index/new-ai-classifier-for-indicating-ai-written-text/) (OpenAI, 2023)
- [Understanding the source of what we see and hear online](https://openai.com/index/understanding-the-source-of-what-we-see-and-hear-online/) (OpenAI, 2024)
- [A Survey of Text Watermarking in the Era of Large Language Models](https://arxiv.org/abs/2312.07913) (Liu et al., 2023)
- [MarkLLM: An Open-Source Toolkit for LLM Watermarking](https://arxiv.org/abs/2405.10051) (Pan et al., 2024)
- [C2PA: Advancing digital content transparency and authenticity](https://c2pa.org/) (Coalition for Content Provenance and Authenticity)
- [C2PA Explainer, version 2.2](https://spec.c2pa.org/specifications/specifications/2.2/explainer/Explainer.html) (Coalition for Content Provenance and Authenticity)
- [Article 50: Transparency Obligations for Providers and Deployers of Certain AI Systems](https://artificialintelligenceact.eu/article/50/) (EU AI Act, 2024)
- [Code of Practice on Transparency of AI-generated Content](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) (European Commission, 2026)
- [Guidelines on transparency obligations for providers and deployers of certain AI systems](https://digital-strategy.ec.europa.eu/en/policies/guidelines-ai-transparency-obligations) (European Commission, 2026)
- [Transparency obligations under Article 50 of the AI Act: questions and answers](https://digital-strategy.ec.europa.eu/en/faqs/transparency-obligations-under-article-50-ai-act) (European Commission, 2026)
