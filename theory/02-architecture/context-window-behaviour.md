# Context window behaviour

## In one sentence

The context window is the hard limit on how many tokens a model can take in at once, and well before that limit is reached, accuracy depends on how long the input is, where the important part sits, and what else is competing for attention.

## Why it matters

- A model that accepts a million tokens does not use a million tokens equally well. Advertised size and usable size are different numbers.
- Where information is placed in a prompt changes the answer. This is cheap to get right and easy to get wrong.
- The decision between "put everything in the prompt" and [retrieval](../05-capabilities/retrieval-augmented-generation.md) depends on this behaviour.
- Agents fill their context as they work, so they degrade over a long task unless the context is managed. See [context engineering and memory](../05-capabilities/context-engineering-and-memory.md).

## What the window is

The context window is everything the model can refer to while producing a response, including the response itself ([Anthropic documentation](https://platform.claude.com/docs/en/build-with-claude/context-windows), read December 2026).

What counts towards it:

- The system prompt.
- Every earlier message in the conversation.
- Tool definitions and tool results.
- The output being generated, including hidden reasoning tokens.

The model has no memory outside this. A chat application that appears to "remember" is resending the history on every turn.

What happens at the limit depends on the provider. In Anthropic's API, an input that alone exceeds the window is rejected with an error. If input plus the requested output would exceed it, newer models accept the request and stop when the limit is hit.

### Sizes, as of December 2026

Figures from a [third-party comparison page](https://www.morphllm.com/llm-context-window-comparison) updated December 2026. Check the provider's documentation before relying on them.

| Model family | Context window | Maximum output |
|---|---|---|
| GPT-6 series | 1.05 million | 128,000 |
| Claude 5 series | 1 million | 128,000 |
| Gemini 4 | 1,048,576 | 65,536 (Carbon) |
| DeepSeek V4 | 1 million | 384,000 |
| Llama 4 Scout | 10 million (advertised) | not listed |

The same page notes that no published benchmark shows quality holding near Llama 4 Scout's advertised length.

Two details to notice:

- Output is capped separately and much lower than input.
- Whether the output shares the input's budget varies. Google's documentation says Gemini 4 shares one budget across input, thinking and output, while earlier Gemini models had separate input and output budgets ([Gemini long context guide](https://ai.google.dev/gemini-api/docs/long-context)).

## Three different limits

"Context length" is used for three things. Keeping them apart removes most confusion.

| Limit | What sets it | What happens beyond it |
|---|---|---|
| **Maximum** | The provider's configuration, memory and cost | Request is rejected or truncated |
| **Trained** | The longest sequences seen in training | Position handling breaks; output can become nonsense |
| **Effective** | How well the model actually uses distant or crowded information | Quiet loss of accuracy |

The first is a number on a pricing page. The third is the one that matters for results, and it has no single value: it depends on the task.

![Diagram: three bars on one axis of tokens. Maximum ends at a hard edge, after which text is rejected or cut short. Trained ends at a hard edge, after which output can become nonsense, and an arrow says that either of the two can be longer. Effective is shorter and fades out with no edge, marked quiet loss of accuracy.](../../visuals/diagrams/theory/02-architecture/three-length-limits.svg)

Diagram: what happens as a context grows past each limit. The first two have a definite edge. The effective length (yellow) has none, so nothing warns you when you pass it. The lengths are made up, and only the order of the effective limit follows from the evidence below: it is usually well short of the other two. Source: [context_window_behaviour_diagrams.py](../../visuals/src/theory/02-architecture/context_window_behaviour_diagrams.py).

## Position effects

### Lost in the middle

[Liu et al. (2023)](https://arxiv.org/pdf/2307.03172) gave models a question and a set of documents, exactly one of which held the answer, and moved that document around.

- Accuracy was highest when the answer was at the **beginning or end** of the context and lowest in the **middle**. Plotted against position, it forms a U.
- For GPT-3.5-Turbo the drop was more than 20%. In the worst cases, with 20 or 30 documents, accuracy fell below the 56.1% the model scored with **no documents at all**.
- A version of the same model with a larger window showed nearly identical behaviour on inputs that fitted both. A bigger window did not mean better use of it.

![Diagram: accuracy of GPT-3.5-Turbo against the place of the answer among 20 documents. It is 75.8% at place 1, 57.2% at 5, 53.8% at 10, 55.4% at 15 and 63.2% at 20. A dashed line at 56.1% marks the score with no documents, and the middle of the curve dips below it.](../../visuals/diagrams/theory/02-architecture/lost-in-the-middle.svg)

Diagram: GPT-3.5-Turbo with 20 documents. In the yellow stretch the right answer is in the prompt, and the model does worse than it did with no documents. Only the five dots were measured, and the axis starts at 50%, which makes the dip look deeper. The figures are from Tables 1 and 6 of [Liu et al. (2023)](https://arxiv.org/pdf/2307.03172), which counts places from 0. Source: [context_window_behaviour_diagrams.py](../../visuals/src/theory/02-architecture/context_window_behaviour_diagrams.py).

The same shape has been found in how attention is distributed. [Hsieh et al. (2024)](https://arxiv.org/abs/2406.16008) report that models give more attention to tokens at the start and end regardless of relevance, and that correcting for this bias improved retrieval-augmented answers by up to 15 percentage points.

The human-memory names for the two ends are **primacy** (the start is favoured) and **recency** (the end is favoured). [Guo and Vosoughi (2024)](https://arxiv.org/abs/2406.15981) found these effects widespread across models and tasks, with varying strength, and only partly fixable by prompting.

### Is it fixed in newer models?

Simple retrieval has improved a great deal. Position sensitivity on harder tasks has not gone away.

A 2026 study placed a reasoning problem at different positions inside filler and found large drops for some models when the problem sat in the middle. In one case accuracy on a maths benchmark at 64,000 tokens went from 94% with the task at the end to 0% with it in the middle ([Zhang et al., 2026](https://arxiv.org/pdf/2605.23170v1)). The filler mattered: with worked solutions as filler, 76% of middle-position errors matched an answer from the filler.

The same paper audited 11 long-context benchmarks and found none that controlled position, filler content and length together. So public long-context scores may not reveal this failure. Its samples were small (50 per condition), so the individual figures carry wide error bars.

## Length effects

Hold the task fixed, add more tokens, and performance falls. This has been measured several ways.

| Study | What was varied | Finding |
|---|---|---|
| [Levy, Jacoby and Goldberg (2024)](https://arxiv.org/abs/2402.14848) | Padding added around the same reasoning question | Reasoning degraded at lengths far below the technical maximum |
| [RULER](https://arxiv.org/abs/2404.06654) (2024) | Synthetic tasks beyond simple lookup, at growing lengths | Of 17 models claiming at least 32,000 tokens, only half held up at 32,000 |
| [BABILong](https://arxiv.org/abs/2406.10149) (2024) | Reasoning over facts scattered in long text | Popular models effectively used 10 to 20% of the context |
| [NoLiMa](https://arxiv.org/abs/2502.05167) (2025) | Needles with no word overlap with the question | At 32,000 tokens, 11 of 13 models fell below half their short-context score |
| [Chroma "Context Rot"](https://research.trychroma.com/context-rot) (2025) | Input length, with task difficulty held constant, across 18 models | Performance degraded consistently as input grew |

**Context rot** is the informal name, from the Chroma report, for this gradual decline.

### Why the classic test hides it

The original **needle in a haystack** test hides one odd sentence in a long document and asks for it ([test repository](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)). Modern models pass it almost perfectly.

RULER's authors call it a superficial measure. The needle is unlike everything around it and the question repeats its wording, so finding it is a matching problem. NoLiMa removes the word overlap, forcing the model to make an inference to connect question and needle, and the scores drop sharply: GPT-4o went from 99.3% on short contexts to 69.7% at 32,000 tokens.

## What actually causes the decline

Length is the easy thing to measure, but several results suggest it is not the main cause.

### Competition matters more than length

- Chroma found that a single **distractor** (a passage that resembles the answer but is wrong) reduced accuracy, and four reduced it further.
- Chroma also found that the less the needle resembled the question, the faster accuracy fell with length.
- A 2026 study on a small open model separated the two factors directly. Neutral filler left retrieval accuracy at 0.97 to 1.00 up to 32,000 tokens. Statements formatted like the evidence, at the same positions, cut it to 0.16 to 0.33. How much attention stayed on the true evidence explained up to 58% of the variation in loss, while length explained at most 8% ([Liu, 2026](https://arxiv.org/abs/2611.04169)). This is a single-author preprint on one small model, so treat it as suggestive.

### The softmax has a fixed budget

There is a simple mechanical reason for both effects. Attention weights come from a softmax, so they sum to 1. Every extra token takes a share, however small.

For the relevant token to keep half of the attention among $n$ irrelevant ones whose scores are spread with standard deviation $\sigma$, its score must exceed theirs by about

$$\ln n + \frac{\sigma^2}{2}$$

(my derivation, using the average of $e^z$ for a normally distributed $z$). The needed margin grows only with the logarithm of the length. That is why pure length is survivable. A rival token that scores nearly as high as the needle is another matter: it takes a share comparable to the needle's own.

The simulation below shows both.

```python
import numpy as np

rng = np.random.default_rng(0)

def weight_on_needle(needle_score, n_filler, n_rivals=0, rival_score=0.0, trials=200):
    """Average attention weight one head puts on the single relevant token."""
    out = []
    for _ in range(trials):
        filler = rng.normal(0.0, 1.0, n_filler)            # scores of irrelevant tokens
        rivals = np.full(n_rivals, rival_score)            # tokens that look relevant
        scores = np.concatenate([[needle_score], filler, rivals])
        scores -= scores.max()
        w = np.exp(scores) / np.exp(scores).sum()          # softmax
        out.append(w[0])
    return float(np.mean(out))

print("Needle scores 10; everything else is neutral filler")
for n in (1_000, 10_000, 100_000, 1_000_000):
    print(f"  {n:>9,} filler tokens: weight on needle {weight_on_needle(10.0, n, trials=20):.3f}")

print("\nScore the needle needs to keep half the attention (theory: ln(n) + 0.5)")
for n in (1_000, 10_000, 100_000, 1_000_000):
    print(f"  {n:>9,} filler tokens: {np.log(n) + 0.5:5.2f}")

print("\n10,000 filler tokens, plus rivals that score 9 (needle scores 10)")
for r in (0, 1, 4, 16):
    print(f"  {r:>2} rivals: weight on needle {weight_on_needle(10.0, 10_000, r, 9.0):.3f}")
```

Output:

```text
Needle scores 10; everything else is neutral filler
      1,000 filler tokens: weight on needle 0.931
     10,000 filler tokens: weight on needle 0.572
    100,000 filler tokens: weight on needle 0.118
  1,000,000 filler tokens: weight on needle 0.013

Score the needle needs to keep half the attention (theory: ln(n) + 0.5)
      1,000 filler tokens:  7.41
     10,000 filler tokens:  9.71
    100,000 filler tokens: 12.01
  1,000,000 filler tokens: 14.32

10,000 filler tokens, plus rivals that score 9 (needle scores 10)
   0 rivals: weight on needle 0.572
   1 rivals: weight on needle 0.472
   4 rivals: weight on needle 0.310
  16 rivals: weight on needle 0.131
```

Walking through it:

1. `weight_on_needle` models one attention head. The needle has a fixed score. Filler tokens get random scores centred on zero. The softmax turns scores into weights.
2. With the needle at score 10, it holds 93% of the attention among 1,000 filler tokens. Among a million, it holds about 1%. Nothing about the needle changed. It was outvoted.
3. The second block gives the score needed to keep half the attention. Going from 1,000 to a million tokens raises it from 7.4 to 14.3. A thousand times more text needs only about 7 more units of score.
4. The third block adds rivals scoring 9, just below the needle's 10. Sixteen rivals among 10,000 filler tokens leave the needle with 0.131. That is almost as low as the 0.118 left by raising the filler from 10,000 to 100,000: sixteen near-matches cost about as much as 90,000 extra tokens of filler.

This is a model of one head with made-up scores, not a measurement of a real LLM. Real models have many heads and layers and can sharpen their scores. It illustrates why length alone costs little and competition costs a lot.

![Animation: a bar of total attention 1 in which the needle's share shrinks as filler grows and as rivals are added](../../visuals/gifs/theory/02-architecture/softmax-budget-dilution.gif)

Animation: the simulation above as one bar of length 1. Growing the filler from 1,000 to 1,000,000 tokens squeezes the needle's share from 0.931 to 0.013. Back at 10,000 filler tokens, sixteen rivals scoring 9 leave it with 0.131, close to what 100,000 filler tokens left (0.118). The red slice is the rivals' share, which the code does not print: the number of rivals times $e^{-1}$ times the needle's share. Source: [context_window_behaviour.py](../../visuals/src/theory/02-architecture/context_window_behaviour.py).

### Training exposure

A model trained mostly on short sequences has had little practice at attending far back. [An et al. (2024)](https://arxiv.org/abs/2410.18745) found that the effective context of open models was typically under half their training length, and traced it to the training data: short distances between tokens are seen far more often than long ones. Shifting position indices at inference so that well-trained positions are reused improved two large open models by over 10 points on long-context benchmarks with no retraining.

## Going beyond the trained length

A separate question is what happens when a model is given more tokens than it ever saw in training.

1. **It usually fails.** With [RoPE](positional-encoding.md), positions beyond the trained range produce rotation angles the model has never seen. [Chen et al. (2023)](https://arxiv.org/abs/2306.15595) show this can produce catastrophically high attention scores.
2. **Some position schemes extrapolate by design.** ALiBi adds a penalty to attention scores that grows with distance instead of adding position vectors. A model trained on 1,024 tokens matched, at 2,048, a sinusoidal model trained on 2,048 ([Press, Smith and Lewis, 2021](https://arxiv.org/abs/2108.12409)).
3. **Interpolation works better than extrapolation.** Position Interpolation squeezes the new, longer range of positions into the old trained range, then fine-tunes briefly. It extended RoPE models to 32,768 tokens with under 1,000 fine-tuning steps.
4. **YaRN refines this**, needing 10 times fewer tokens and 2.5 times fewer steps than earlier methods ([Peng et al., 2023](https://arxiv.org/abs/2309.00071)).

![Diagram: the same text of 4,096 tokens placed twice on a line of positions. When extrapolating, the second half lies past 2,048, in a red zone of angles never seen. When interpolating, lines lead every token to a place half as far along, so all of them lie inside the trained range.](../../visuals/diagrams/theory/02-architecture/position-interpolation.svg)

Diagram: one text, given positions in two ways. Lines join the same token in both rows. Squeezed to half the spacing (yellow), even the last token gets a position from the trained range. The price is that neighbours now sit half a step apart, closer than in training, which is why a short fine-tune follows. The lengths are an example I chose, and each dot stands for 128 tokens. Source: [context_window_behaviour_diagrams.py](../../visuals/src/theory/02-architecture/context_window_behaviour_diagrams.py).

For most users this is handled by the model provider. It matters when running open models with a context setting above the documented one.

### Attention sinks

One more oddity. Models place a large share of attention on the first few tokens even when those tokens carry no meaning. [Xiao et al. (2024)](https://arxiv.org/abs/2309.17453) call these **attention sinks**: a place to put attention when nothing is relevant, needed because the weights must sum to 1.

The practical consequence: a sliding window that drops the oldest tokens breaks the model, and keeping just the first few restores it. With that fix, models ran stably over 4 million tokens of streaming text.

## Practical guidance

| Advice | Basis |
|---|---|
| Put long documents first and the question last | Anthropic reports up to 30% better responses in its tests ([prompting guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/long-context-tips)). Google gives the same advice for Gemini |
| Put the most important instructions at the start or end, not buried mid-prompt | The U-shaped curve |
| Remove near-duplicates and outdated versions of the same fact | Distractors hurt more than length |
| Ask the model to quote the relevant passages before answering | Anthropic's guide. It turns one hard step into retrieval followed by reasoning |
| For many separate lookups, use many small requests | Google notes accuracy is weaker with multiple needles, and that reliably retrieving 100 items may need 100 requests |
| Do not judge a model's long-context ability by needle-in-a-haystack scores | RULER and NoLiMa |
| Test with your own material at your own lengths | Effective length depends on the task |

## Long context or retrieval?

[Li et al. (2024)](https://arxiv.org/abs/2407.16833) compared the two on public datasets. With enough resources, putting everything in context gave better average results. Retrieval was much cheaper. A hybrid that routes each query to one or the other kept most of the quality at lower cost.

Three things have changed since:

- Windows are larger, so more tasks fit.
- [Prompt caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) makes re-reading a long fixed prefix much cheaper.
- The evidence on distractors has grown, which favours selecting what goes in.

A reasonable reading: a long window is the simplest option when the material is clean and fits comfortably. Retrieval or curation is better when the material is large, noisy or full of near-duplicates.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Put everything in the window | Nothing is missed by a retriever; simple | Higher cost and latency; more distractors; position effects |
| Retrieve a small subset | Cheap; focused | A missed passage cannot be recovered |
| Summarise or compact old context | Keeps long tasks going | Detail is lost for good |
| Larger window from the provider | More fits | Does not by itself improve use of what fits |

## Common confusions

- **"A 1 million token window means 1 million tokens of reliable recall."** It means the request will be accepted. Reliable use depends on the task and is usually much shorter.
- **"Lost in the middle is solved."** Simple lookup largely is. Reasoning over material in the middle, especially among similar-looking text, still fails in recent studies.
- **"Passing needle in a haystack proves long-context ability."** It proves the model can match a distinctive sentence. Harder variants give much lower scores.
- **"More context is always safer than less."** Irrelevant context is mostly harmless. Plausible but wrong context is harmful. Adding material is not free.
- **"The model remembers earlier conversations."** Only what is resent in the window. Memory features work by putting stored text back into it.
- **"Input and output have the same limit."** Output caps are separate and far smaller.
- **"Context length and trained length are the same."** A provider can expose a window the model handles poorly, and techniques like YaRN can extend a model past what it was first trained on.

## Related concepts

- [Long-context attention variants](long-context-attention-variants.md): making long windows affordable.
- [Positional encoding](positional-encoding.md): RoPE and ALiBi, which decide what happens beyond the trained length.
- [Self-attention](self-attention.md): the softmax that creates the fixed budget.
- [Retrieval-augmented generation](../05-capabilities/retrieval-augmented-generation.md): the alternative to filling the window.
- [Context engineering and memory](../05-capabilities/context-engineering-and-memory.md): managing what goes into the window over a long task.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): prompt structure.
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): why one test can mislead.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): what a long window costs in memory.
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): what it costs in money.

## Sources

- Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/pdf/2307.03172)
- Hsieh et al. (2024), [Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization](https://arxiv.org/abs/2406.16008)
- Guo and Vosoughi (2024), [Serial Position Effects of Large Language Models](https://arxiv.org/abs/2406.15981)
- Zhang et al. (2026), [Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks](https://arxiv.org/pdf/2605.23170v1)
- Levy, Jacoby and Goldberg (2024), [Same Task, More Tokens](https://arxiv.org/abs/2402.14848)
- Hsieh et al. (2024), [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)
- Kuratov et al. (2024), [BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack](https://arxiv.org/abs/2406.10149)
- Modarressi et al. (2025), [NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://arxiv.org/abs/2502.05167)
- Hong, Troynikov and Huber (2025), [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://research.trychroma.com/context-rot)
- Liu (2026), [Length Is Cheap, Competition Is Not: Attention Predicts Context Rot in Retrieval](https://arxiv.org/abs/2611.04169)
- An et al. (2024), [Why Does the Effective Context Length of LLMs Fall Short?](https://arxiv.org/abs/2410.18745)
- Press, Smith and Lewis (2021), [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)
- Chen et al. (2023), [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)
- Peng et al. (2023), [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)
- Xiao et al. (2024), [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- Li et al. (2024), [Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach](https://arxiv.org/abs/2407.16833)
- Kamradt, [Needle In A Haystack test repository](https://github.com/gkamradt/LLMTest_NeedleInAHaystack)
- Anthropic, [Context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows) and [long context prompting tips](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/long-context-tips) (read December 2026)
- Google, [Gemini API: Long context](https://ai.google.dev/gemini-api/docs/long-context) (read December 2026)
- Morph, [LLM Context Window Comparison](https://www.morphllm.com/llm-context-window-comparison) (updated December 2026)
