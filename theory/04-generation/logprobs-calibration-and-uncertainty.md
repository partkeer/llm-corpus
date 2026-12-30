# Logprobs, calibration and uncertainty

## In one sentence

A language model attaches a probability to every token it produces, and those numbers are useful as a confidence signal only to the extent that they are calibrated, meaning that things given 80% probability turn out right about 80% of the time.

## Why it matters

- Knowing **when** a model is likely to be wrong is often more useful than a small gain in average accuracy. It lets a system abstain, ask for help or route to a stronger model.
- Token probabilities are the only uncertainty signal that comes directly from the model's computation. Everything else is the model **talking about** its confidence.
- Chat fine-tuning and reasoning training change how trustworthy these signals are, usually for the worse.
- A fluent, confident tone carries no information about correctness. Measured uncertainty can.

## What a logprob is

At each step of the [generation loop](autoregressive-generation-loop.md) the model produces a score for every token. A softmax turns the scores into probabilities. A **logprob** is the natural logarithm of one of those probabilities. The basics are in [probability essentials](../01-foundations/probability-essentials.md).

| Logprob | Probability | Reading |
|---|---|---|
| 0 | 1.00 | Certain |
| −0.01 | 0.99 | Almost certain |
| −0.69 | 0.50 | Coin flip |
| −2.30 | 0.10 | Unlikely |
| −4.61 | 0.01 | Very unlikely |

Logs are used because probabilities of long sequences get tiny, and because adding logs is the same as multiplying probabilities:

- **Probability of a whole sequence** = exponential of the sum of its token logprobs.
- **Perplexity** = exponential of the negative average logprob. Higher means the model was less sure on average ([OpenAI cookbook](https://cookbook.openai.com/examples/using_logprobs)).

### What APIs expose

Some APIs return the logprob of each generated token, and the top few alternatives at each position. OpenAI's chat API returns up to the 20 most likely tokens per position ([API reference](https://platform.openai.com/docs/api-reference/chat/create), read December 2026). With open-weight models the full distribution is available.

Providers limit this for a reason. [Carlini et al. (2024)](https://arxiv.org/abs/2403.06634) showed that with enough logprob and logit-bias queries, an outsider could reconstruct the final layer of a production model, recovering the full final-layer matrix of two older OpenAI models for under $20 in queries. The paper discusses defences, and limiting what an API returns is the obvious one.

### What logprobs are good for

- **Classification.** Ask a question with a one-token answer ("yes" or "no", "A" to "D"). The probability on each option is a usable score, and a threshold can be set on it.
- **Flagging weak spots.** A low-probability token in the middle of a name, number or code identifier marks a place where the model was guessing.
- **Deciding whether to answer.** In retrieval systems, a model can be asked whether the retrieved text is sufficient, and the logprob used to decide whether to answer or search again.
- **Evaluation.** Perplexity on held-out text. See [intrinsic metrics](../07-evaluation/intrinsic-metrics.md).

## Calibration

A model is **calibrated** if its stated probabilities match how often it is right. Among all answers given 70% confidence, about 70% should be correct ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)).

Calibration is separate from accuracy:

- A model that is right 60% of the time and always says "60%" is perfectly calibrated and not very accurate.
- A model that is right 95% of the time and always says "100%" is accurate and overconfident.

### Measuring it

1. Collect many predictions, each with a confidence and a right-or-wrong label.
2. Sort them into bins by confidence (0.5 to 0.6, 0.6 to 0.7, and so on).
3. In each bin, compare the average confidence with the actual accuracy.

Plotting accuracy against confidence gives a **reliability diagram**. A calibrated model lies on the diagonal.

**Expected calibration error (ECE)** condenses this to one number: the gap between confidence and accuracy in each bin, averaged with each bin weighted by how many predictions fall in it. Zero is perfect.

![Diagram: two plots of how often a model is right against the confidence it states. In the first, a calibrated model follows the diagonal and an overconfident one lies well below it. In the second, temperature scaling moves the overconfident model's points sideways to the diagonal](../../visuals/diagrams/theory/04-generation/reliability-diagram.svg)

Diagram: left, two simulated models. The gap between a point and the diagonal is the error in that bin: when the overconfident model says 85%, it is right 68% of the time (yellow). Right, the repair described next. It changes the stated confidence and not the answers, so each point moves sideways, almost onto the diagonal. The numbers come from the code in [Seeing it in numbers](#seeing-it-in-numbers). Only bins above 50% are drawn, but the errors count all of them. Source: [logprobs_calibration_and_uncertainty_diagrams.py](../../visuals/src/theory/04-generation/logprobs_calibration_and_uncertainty_diagrams.py).

### A simple repair: temperature scaling

Guo et al. found that modern deep networks were poorly calibrated, mostly overconfident, and that one fix worked surprisingly well: divide the logits by a single number $T$, chosen on held-out data, before the softmax.

- $T > 1$ softens the probabilities and corrects overconfidence.
- It does not change which answer is ranked first, so accuracy is untouched.

This is the same temperature as in [sampling](decoding-and-sampling.md), used for a different purpose.

## How calibrated are LLMs?

### Base models: well calibrated on next-token prediction

A model trained with cross-entropy is being trained to output correct probabilities. That is what the loss rewards. So a pretrained model tends to be well calibrated **on the task it was trained on**: predicting the next token.

[Kadavath et al. (2022)](https://arxiv.org/abs/2207.05221) found that larger models were well calibrated on multiple-choice and true-or-false questions, provided the question was presented in the right format.

### Chat tuning damages it

The [GPT-4 technical report](https://arxiv.org/pdf/2303.08774) shows the effect in one figure. On a set of multiple-choice questions:

| Model | ECE |
|---|---|
| GPT-4 after pretraining only | 0.007 |
| GPT-4 after post-training | 0.074 |

The report states that post-training hurt calibration significantly. The model's answers became more accurate and helpful, but its probabilities stopped tracking how often it was right.

A 2026 benchmark over 685,000 responses reports the same pattern more generally: instruction tuning pushes token probabilities towards 0 and 1, which collapses the confidence distribution and weakens token-level signals ([Müller et al., 2026](https://arxiv.org/abs/2602.00279)).

### Reasoning training damages it further

Reinforcement learning on verifiable rewards pays for correct final answers and nothing else. [Lee and Lee (2026)](https://arxiv.org/abs/2610.11352) report that this can degrade calibration severely, producing overconfidence, and that existing calibration-aware training methods give back some reasoning performance. This is recent work and the fixes are not settled.

### The problem with long answers

A token logprob answers the question "how likely is this **token**?", not "how likely is this **claim** to be true?". These come apart:

- A fact can be phrased many ways. Probability is spread across phrasings, so each individual wording has low probability even when the model is sure of the fact.
- Most tokens in a sentence are grammar and filler, predicted with high confidence. They drown out the one token that carries the claim.
- The first token of an answer may be uncertain only because the model had several good ways to begin.

So sequence probability and perplexity are poor measures of whether a long answer is correct.

## Other ways to estimate uncertainty

| Method | How it works | Needs | Weakness |
|---|---|---|---|
| Token probability | Read the logprob of the answer token | Logprob access; short answers | Fails on free text; hurt by chat tuning |
| Verbalised confidence | Ask the model to state a confidence | Nothing | Tends towards overconfidence |
| P(True) | Show the model its own answer and ask if it is correct. Read the probability of "True" | Logprob access | Extra call; needs calibration on new tasks |
| Consistency | Sample several answers and measure agreement | Several calls | Cost; confident errors are consistent too |
| Semantic entropy | Consistency, with answers grouped by meaning first | Several calls plus a meaning comparison | Cost |
| Probes on activations | Train a small classifier on internal activations to predict correctness | Model internals | Needs labelled data; may not transfer |

### Verbalised confidence

Simply asking "how confident are you, from 0 to 100?" works better than might be expected, and worse than hoped.

- For chat-tuned models, [Tian et al. (2023)](https://arxiv.org/abs/2305.14975) found that stated confidences were typically **better** calibrated than the models' own token probabilities, often cutting calibration error by half. This fits the finding that chat tuning damages the token probabilities.
- [Xiong et al. (2024)](https://arxiv.org/abs/2306.13063) found that models are overconfident when stating confidence, apparently imitating how people express it, and that sampling several responses and checking their agreement helps.

### Self-evaluation

Kadavath et al. studied two forms:

- **P(True)**: the model proposes an answer, then is asked whether that answer is true. Showing it several of its own sampled answers before asking improved the judgement.
- **P(IK)**, "probability that I know": predicting whether it can answer a question at all, before answering. Models learned this well on familiar tasks but were poorly calibrated on new ones.

### Semantic entropy

[Farquhar et al. (2024)](https://www.nature.com/articles/s41586-024-07421-0) addressed the phrasing problem directly.

1. Sample several answers to the same question.
2. Group answers that mean the same thing. Two answers are in the same group if each one logically implies the other, as judged by a language model.
3. Compute the entropy over **groups**, not over strings.

If the model says "Paris", "It's Paris" and "The capital is Paris", that is one meaning and the entropy is zero. If it names a different city each time, entropy is high.

![Diagram: two sets of ten differently worded answers, outlined by meaning. Ten ways of saying Paris make one group, and five cities make five groups of two. Entropy by wording is 2.30 for both sets. Entropy by meaning is 0.00 for the first and 1.61 for the second](../../visuals/diagrams/theory/04-generation/semantic-entropy.svg)

Diagram: ten sampled answers to "What is the capital of France?", twice. Counting wordings gives the same entropy both times, because all ten differ. Counting groups with one meaning (yellow) separates a model that keeps agreeing with itself from one that is guessing. The answers are made up, and the four entropies are those printed by the code below. Source: [logprobs_calibration_and_uncertainty_diagrams.py](../../visuals/src/theory/04-generation/logprobs_calibration_and_uncertainty_diagrams.py).

Across 30 combinations of task and model, semantic entropy separated correct from incorrect answers with an AUROC of 0.790, against 0.691 for plain entropy and 0.698 for P(True). (AUROC is 0.5 for a useless detector and 1.0 for a perfect one.)

The authors are clear about the limit: this detects **inconsistent** errors. A model that gives the same wrong answer every time, because it learned something false, has low entropy and is not caught.

The 2026 benchmark mentioned above found that for long, multi-step scientific answers, consistency of the final answer was the only method of the four tested that gave well-calibrated estimates. Token-based and verbalised methods failed.

## Seeing it in numbers

```python
import numpy as np

rng = np.random.default_rng(0)

# Part 1: from logprobs to useful numbers.
logprobs = np.array([-0.05, -0.20, -2.30, -0.01, -0.69])     # one per generated token
print("Part 1: reading logprobs")
print("  token probabilities :", np.round(np.exp(logprobs), 3))
print(f"  probability of the whole sequence : {np.exp(logprobs.sum()):.3f}")
print(f"  perplexity                        : {np.exp(-logprobs.mean()):.2f}")
print(f"  least certain token               : index {logprobs.argmin()} (p = {np.exp(logprobs.min()):.2f})")

# Part 2: calibration. Simulate 20,000 answers with a stated confidence each.
def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total

n = 20_000
true_p = rng.uniform(0.3, 1.0, n)                 # chance each answer is right
correct = rng.random(n) < true_p
logit = np.log(true_p / (1 - true_p))
calibrated = true_p
overconfident = 1 / (1 + np.exp(-2.5 * logit))    # same ranking, pushed towards 0 and 1

print("\nPart 2: reliability table (stated confidence -> actual accuracy)")
print("  bin        calibrated   overconfident")
for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
    row = []
    for conf in (calibrated, overconfident):
        m = (conf > lo) & (conf <= lo + 0.1)
        row.append(f"{correct[m].mean():.2f}")
    print(f"  {lo:.1f}-{lo + 0.1:.1f}      {row[0]}          {row[1]}")
print(f"  ECE        {ece(calibrated, correct):.3f}         {ece(overconfident, correct):.3f}")

# Part 3: temperature scaling repairs calibration without changing the ranking.
def fix(conf, T):
    z = np.log(conf / (1 - conf)) / T
    return 1 / (1 + np.exp(-z))
best_T = min(np.arange(1.0, 4.01, 0.25), key=lambda T: ece(fix(overconfident, T), correct))
print(f"\nPart 3: best temperature = {best_T}, ECE after scaling = "
      f"{ece(fix(overconfident, best_T), correct):.3f}")

# Part 4: semantic entropy. Ten sampled answers, grouped by meaning.
def entropy(counts):
    p = np.array(counts) / sum(counts)
    return abs(float(-(p * np.log(p)).sum()))
print("\nPart 4: entropy over strings vs over meanings")
print(f"  10 different wordings, all meaning 'Paris' : strings {entropy([1] * 10):.2f}, meanings {entropy([10]):.2f}")
print(f"  10 answers naming 5 different cities       : strings {entropy([1] * 10):.2f}, meanings {entropy([2] * 5):.2f}")
```

Output:

```text
Part 1: reading logprobs
  token probabilities : [0.951 0.819 0.1   0.99  0.502]
  probability of the whole sequence : 0.039
  perplexity                        : 1.92
  least certain token               : index 2 (p = 0.10)

Part 2: reliability table (stated confidence -> actual accuracy)
  bin        calibrated   overconfident
  0.5-0.6      0.55          0.50
  0.6-0.7      0.65          0.58
  0.7-0.8      0.76          0.61
  0.8-0.9      0.85          0.68
  0.9-1.0      0.95          0.86
  ECE        0.004         0.119

Part 3: best temperature = 2.5, ECE after scaling = 0.004

Part 4: entropy over strings vs over meanings
  10 different wordings, all meaning 'Paris' : strings 2.30, meanings 0.00
  10 answers naming 5 different cities       : strings 2.30, meanings 1.61
```

Walking through it:

1. **Part 1** takes five token logprobs. Exponentiating gives the probabilities. The sequence probability, 0.039, is small even though four of five tokens were confident: probabilities multiply. The minimum picks out the token where the model was guessing.
2. **Part 2** simulates 20,000 answers. Each has a true chance of being right, `true_p`. The `calibrated` model reports that chance exactly. The `overconfident` model reports a number pushed towards the extremes, with the **same ranking**.
3. `ece` bins predictions by confidence and compares confidence with accuracy in each bin, weighting by bin size.
4. The table shows the difference. When the calibrated model says 0.8 to 0.9, it is right 85% of the time. When the overconfident model says 0.8 to 0.9, it is right 68% of the time.
5. ECE is 0.004 for the calibrated model and 0.119 for the overconfident one.
6. **Part 3** searches for the temperature that minimises ECE. Dividing the overconfident model's logits by 2.5 restores calibration almost perfectly. This works so neatly because the simulated distortion was itself a single multiplication. Real miscalibration is messier.
7. **Part 4** computes entropy for ten sampled answers. Counted as strings, ten different wordings look maximally uncertain (2.30) whether they agree or not. Grouped by meaning, ten wordings of "Paris" have entropy 0, and five different cities have 1.61.

All numbers are simulated. They illustrate the definitions, not any real model.

## Using uncertainty in a system

- **Selective answering.** Answer only above a confidence threshold. Accuracy on answered questions rises as coverage falls. The right threshold depends on the cost of an error against the cost of not answering.
- **Routing.** Send low-confidence cases to a stronger model or a person. See [model routing and cascades](../../hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md).
- **Triggering retrieval.** Search only when the model is unsure.
- **Calibrate on your own data.** Whatever signal is used, check it against labelled examples from the real task. Calibration measured on one benchmark does not carry over automatically.

## Two kinds of uncertainty

- **About the world** (often called aleatoric): the question has no single answer. "Name a fruit" has many correct continuations, and a spread-out distribution is the right response.
- **About the model's knowledge** (epistemic): there is one right answer and the model does not know it.

A token distribution mixes both. High entropy at a position might mean ignorance or might mean freedom of choice. This is another reason raw logprobs are hard to interpret for open-ended text, and why grouping by meaning helps: it removes the freedom-of-wording part.

## Trade-offs

| Signal | Cost | Works for | Main risk |
|---|---|---|---|
| Token logprobs | Free with the response | Short, constrained answers | Miscalibrated after chat and reasoning training |
| Stated confidence | A few extra tokens | Any answer | Overconfident |
| Sampling and agreement | Several times the cost | Any answer, including long ones | Misses consistent errors |
| Internal probes | Training a probe | Open-weight models | May not generalise |

## Common confusions

- **"A confident tone means the model is sure."** Tone is style. It is not connected to the probabilities.
- **"High token probability means the statement is true."** It means the token was a likely continuation. A common misconception can be a very likely continuation.
- **"Calibrated means accurate."** A calibrated model knows how often it is wrong. It can still be wrong often.
- **"Low sequence probability means a bad answer."** Long answers always have low probability, and there are many ways to phrase a correct one.
- **"Asking the model for a percentage gives its real internal probability."** The stated number is generated text. It is a separate signal from the token probabilities and can disagree with them.
- **"Temperature 0 makes the model more certain."** It makes the choice deterministic. The underlying distribution is unchanged.
- **"If the model gives the same answer every time, it is right."** Consistency catches guesses. It does not catch things the model has learned wrongly.

## Related concepts

- [Probability essentials](../01-foundations/probability-essentials.md): softmax, log-probabilities, entropy.
- [Autoregressive generation loop](autoregressive-generation-loop.md): where the per-token distribution comes from.
- [Decoding and sampling](decoding-and-sampling.md): temperature, used here for calibration.
- [Hallucination](../05-capabilities/hallucination.md): the failure that uncertainty estimates try to catch.
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md): perplexity as an evaluation measure.
- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md): the post-training that shifts calibration.
- [Reinforcement learning for reasoning](../03-training/reinforcement-learning-for-reasoning.md): training on answer correctness alone.
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md): reading confidence from activations.
- [Model routing and cascades](../../hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md): acting on confidence.

## Sources

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- Kadavath et al. (2022), [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)
- OpenAI (2023), [GPT-4 Technical Report](https://arxiv.org/pdf/2303.08774)
- Tian et al. (2023), [Just Ask for Calibration](https://arxiv.org/abs/2305.14975)
- Xiong et al. (2024), [Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs](https://arxiv.org/abs/2306.13063)
- Farquhar et al. (2024), [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0)
- Müller et al. (2026), [Semantic Calibration Prevails Where Token Confidence Fails: Benchmarking Long-Form Scientific QA](https://arxiv.org/abs/2602.00279)
- Lee and Lee (2026), [RL-ARC: Calibrating Large Reasoning Models via Reasoning-guided Uncertainty](https://arxiv.org/abs/2610.11352)
- Carlini et al. (2024), [Stealing Part of a Production Language Model](https://arxiv.org/abs/2403.06634)
- Hills and Anadkat (2023), [Using logprobs](https://cookbook.openai.com/examples/using_logprobs) (OpenAI Cookbook)
- OpenAI, [Chat completions API reference](https://platform.openai.com/docs/api-reference/chat/create) (read December 2026)
