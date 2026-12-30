# Speculative decoding

## In one sentence

A cheap "draft" source guesses the next few tokens, and the large model checks all the guesses in one parallel pass, so several tokens can be produced for the price of roughly one large-model step.

## Why it matters

- Normal generation needs one full pass through the large model per token. This is the main cause of slow replies.
- Speculative decoding cuts the number of large-model passes without changing which outputs the model produces (in its standard form).
- It needs no retraining of the large model. The first two papers reported speed-ups of 2 to 3 times on models of 11 billion and 70 billion parameters.

## The problem it solves

During generation, each new token requires reading every weight of the model once (see [KV caching](kv-caching.md)).

- This step is limited by memory traffic, not arithmetic (see [the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)).
- So the arithmetic units sit partly idle. [Leviathan et al. (2022)](https://arxiv.org/pdf/2211.17192) make this point directly: inference from large models is often bottlenecked on memory bandwidth and communication, so spare compute may be available.

The question is how to use that spare compute when each token depends on the one before it.

## The key observation

Checking is cheaper than generating.

- **Generating** five tokens takes five passes, one after the other, because token 2 cannot be chosen until token 1 is known.
- **Checking** five proposed tokens takes one pass. Feed all five in at once, and the model returns its own next-token distribution at every position, exactly as it does when reading a prompt.

[Chen et al. (2023)](https://arxiv.org/pdf/2302.01318) state the same thing in terms of time: scoring a short continuation in parallel takes about as long as sampling a single token from the large model.

So if something cheap can guess the next few tokens well, the large model only needs to confirm them.

The name comes from processors. Speculative execution means doing work before knowing whether it is needed, and discarding it if not. Branch prediction is the well-known example.

## How it works, step by step

Two models are involved. Following the papers:

- the **target** model is the large one, with next-token distribution $p$,
- the **draft** model is the small one, with distribution $q$,
- $\gamma$ is the number of tokens drafted per round.

One round:

1. **Draft.** The draft model generates $\gamma$ tokens in the ordinary way, one at a time. This is fast because the model is small.
2. **Verify.** The target model runs once over the text plus all $\gamma$ drafted tokens. This gives $\gamma + 1$ distributions: one for each drafted position, and one for the position after the last draft.
3. **Accept from the left.** Go through the drafted tokens in order. Accept each one according to the rule in the next section.
4. **Stop at the first rejection.** Throw away that token and everything after it, since the later drafts were built on a wrong token.
5. **Add one token from the target.** At the position of the rejection, sample a replacement from a corrected distribution. If nothing was rejected, sample a bonus token from the last distribution.
6. **Repeat** from the new end of the text.

Every round therefore produces between 1 and $\gamma + 1$ tokens for one target-model pass. The worst case is the same number of target passes as normal decoding, plus the wasted drafting.

One practical detail: the target model's cache entries for rejected tokens must be discarded too, since those tokens are not part of the final text.

![Animation: a draft model guessing four tokens and the large model checking them in one pass](../../visuals/gifs/hardware-engineering/02-inference-optimisation/speculative-decoding-draft-verify.gif)

Animation: two rounds with $\gamma = 4$ and greedy decoding. In round 1 the third guess is wrong, so two drafted tokens are kept, the large model supplies its own third token, and the fourth guess is thrown away. In round 2 all four guesses match and the large model adds a bonus token. The result is 8 tokens for 2 large-model passes instead of 8. Green tokens came from the draft model and blue ones from the large model. For the ordinary loop, with one token per pass, see the animation in [Autoregressive generation loop](../../theory/04-generation/autoregressive-generation-loop.md#the-loop). Source: [speculative_decoding.py](../../visuals/src/hardware-engineering/02-inference-optimisation/speculative_decoding.py).

## The acceptance rule

### Greedy decoding

If the target model always picks its top token, the rule is simple: accept a drafted token if it is the token the target would have picked.

### Sampling

With sampling there is no single "right" token, so the rule compares probabilities. For a drafted token $x$:

- if $q(x) \le p(x)$, accept it,
- if $q(x) > p(x)$, accept it with probability $p(x) / q(x)$.

In one line: accept with probability $\min(1, p(x)/q(x))$.

On rejection, sample from the **residual** distribution, which is $\max(0, p - q)$ rescaled to sum to 1. It contains only the tokens the draft model under-weighted.

![Diagram: bars for four tokens, the draft model beside the large model: 0.30 and 0.50, 0.40 and 0.30, 0.10 and 0.15, 0.20 and 0.05. The part that both share adds up to 0.75. The draft is too high by 0.10 and 0.15, and too low by 0.20 and 0.05.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/accept-or-resample.svg)

Diagram: the two distributions from the runnable check below. Blue is what both models share, and it is accepted. Where the draft's bar is taller, the extra part is rejected. The replacement is drawn only from tokens whose draft bar is too short (yellow). What is lost and what is missing are always the same amount, here 0.25, so the large model's bars are filled exactly. Source: [speculative_decoding_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/speculative_decoding_diagrams.py).

Temperature, top-k and top-p fit into this without special handling. Leviathan et al. note that each of them just changes the distribution being sampled, so apply them to $p$ and $q$ first and then use the rule.

### Why the output distribution is unchanged

The chance of ending up with token $x$ has two parts:

1. Drafted and accepted: $q(x) \times \min(1, p(x)/q(x)) = \min(p(x), q(x))$.
2. Something was rejected, then $x$ was drawn from the residual. The rejection probability and the residual's scaling factor cancel, leaving $\max(0, p(x) - q(x))$.

Add them: $\min(p, q) + \max(0, p - q) = p$. This holds whichever of $p(x)$ and $q(x)$ is larger.

So the output follows the target model's distribution exactly, however bad the draft model is. A bad draft costs speed, not quality.

## A runnable check

```python
import numpy as np
rng = np.random.default_rng(0)

# 1. Two next-token distributions over a 4-token vocabulary
p = np.array([0.50, 0.30, 0.15, 0.05])   # target (large) model
q = np.array([0.30, 0.40, 0.10, 0.20])   # draft (small) model

# 2. One speculative step: draft proposes, target accepts or resamples
def speculative_sample(p, q):
    x = rng.choice(len(q), p=q)                  # draft's guess
    if rng.random() < min(1.0, p[x] / q[x]):     # accept with probability min(1, p/q)
        return x, True
    residual = np.maximum(p - q, 0.0)            # where the draft under-weighted
    return rng.choice(len(p), p=residual / residual.sum()), False

# 3. Check: the outputs follow the target distribution, not the draft's
n = 200_000
draws = [speculative_sample(p, q) for _ in range(n)]
tokens = np.array([d[0] for d in draws])
accepted = np.array([d[1] for d in draws])
print("empirical:", np.round(np.bincount(tokens, minlength=4) / n, 3))
print("target p :", p)

# 4. Acceptance rate equals the overlap of the two distributions
alpha = np.minimum(p, q).sum()
print("acceptance: measured", round(accepted.mean(), 3), "| predicted", round(alpha, 3))

# 5. Tokens per target-model call, and speed-up, for draft length gamma and cost ratio c
def tokens_per_call(alpha, gamma):
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)

def speedup(alpha, gamma, c):
    return tokens_per_call(alpha, gamma) / (gamma * c + 1)

for a in (0.5, 0.7, 0.9):
    print(f"alpha={a}: tokens/call={tokens_per_call(a, 5):.2f}",
          f"speed-up(c=0.05)={speedup(a, 5, 0.05):.2f}",
          f"speed-up(c=0.3)={speedup(a, 5, 0.3):.2f}")
```

Output:

```
empirical: [0.5   0.3   0.15  0.049]
target p : [0.5  0.3  0.15 0.05]
acceptance: measured 0.749 | predicted 0.75
alpha=0.5: tokens/call=1.97 speed-up(c=0.05)=1.57 speed-up(c=0.3)=0.79
alpha=0.7: tokens/call=2.94 speed-up(c=0.05)=2.35 speed-up(c=0.3)=1.18
alpha=0.9: tokens/call=4.69 speed-up(c=0.05)=3.75 speed-up(c=0.3)=1.87
```

Walking through it:

1. **Block 1.** The two models disagree on purpose. The draft model's favourite is token 1, the target's is token 0.
2. **Block 2.** This is the whole rule for one position. Token 3 is a good case to follow: the draft proposes it 20% of the time, the target wants it 5% of the time, so it is accepted one time in four.
3. **Block 3.** After 200,000 draws, the token frequencies match the target's distribution, not the draft's. This is the "no change in output" property, measured.
4. **Block 4.** The acceptance rate is the overlap between the two distributions: $\sum_x \min(p(x), q(x)) = 0.30 + 0.30 + 0.10 + 0.05 = 0.75$. The closer the draft is to the target, the more is accepted.
5. **Block 5.** These are the two formulas from the next section. Note the last column: with an expensive draft model and a low acceptance rate, the "speed-up" is 0.79, which is a slowdown.

## How much faster?

Leviathan et al. give two formulas. Call $\alpha$ the average acceptance rate.

**Tokens per target-model pass:**

$$\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

**Speed-up in wall-clock time:**

$$\frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

Here $c$ is the time for one draft-model step divided by the time for one target-model step. The formula assumes the target can check $\gamma + 1$ positions as quickly as one.

![Diagram: speed-up against acceptance rate for five drafted tokens. With a cheap draft model the curve passes through 1.57, 2.35 and 3.75 at rates of 0.5, 0.7 and 0.9. With an expensive one it passes through 0.79, 1.18 and 1.87. Below a speed-up of 1, drafting makes things slower.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/speed-up-curve.svg)

Diagram: the second formula with $\gamma = 5$. The percentages are $c$, the cost of one draft step relative to one step of the large model. Drafting pays only to the right of the break-even points (yellow), which I calculated from the formula. A cheap draft model may be wrong four times in five and still break even. An expensive one has to be right most of the time. Source: [speculative_decoding_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/speculative_decoding_diagrams.py).

Reading the formulas:

| Lever | Effect |
|---|---|
| Higher acceptance rate $\alpha$ | More tokens per pass. This is the dominant factor. |
| Cheaper draft (smaller $c$) | Less time spent guessing. |
| Longer draft (larger $\gamma$) | More tokens when guesses are good, more waste when they are not. The best $\gamma$ rises with $\alpha$ and falls with $c$. |

A point that is easy to miss: speculative decoding does **more** total arithmetic than normal decoding, because rejected drafts are wasted work. It is faster in wall-clock time because the extra work runs in parallel on hardware that was otherwise waiting on memory.

Published measurements:

| Paper | Target | Draft | Result |
|---|---|---|---|
| [Leviathan et al.](https://arxiv.org/pdf/2211.17192) | T5-XXL, 11 billion parameters | T5-small, 77 million | 2.6 times faster with sampling and 3.4 times with greedy decoding, on translation |
| [Leviathan et al.](https://arxiv.org/pdf/2211.17192) | T5-XXL | A bigram lookup table | $\alpha \approx 0.2$, still 1.25 times faster at $\gamma = 3$ |
| [Chen et al.](https://arxiv.org/pdf/2302.01318) | Chinchilla, 70 billion | 4 billion, 8 layers | 14.1 ms per token down to between 5.7 and 7.5 ms, a 1.9 to 2.5 times speed-up |

Both sets of numbers were measured at a batch size of 1. That matters, as explained below.

Chen et al. also show what makes a good draft model: theirs was wide but only 8 layers deep, giving 1.8 ms per token against the target's 14.1 ms.

## Where the drafts come from

The draft does not have to come from a second language model. Anything that guesses well and cheaply will do.

| Draft source | Idea | Extra training? | Example |
|---|---|---|---|
| Separate small model | A smaller model from the same family | No, if one exists | [Leviathan et al.](https://arxiv.org/pdf/2211.17192), [Chen et al.](https://arxiv.org/pdf/2302.01318) |
| Copy from the prompt | Find the last few generated tokens in the prompt and propose what followed them there | No | [Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding) |
| Copy from a datastore | The same idea, searching a large store of text or code | No | [REST](https://arxiv.org/pdf/2311.08252) |
| Extra output heads | Small heads on the target's final layer predict positions 2, 3, 4 ahead | Yes, heads only | [Medusa](https://arxiv.org/pdf/2401.10774) |
| Small network on the target's internal vectors | Predict the target's next internal vector, not the next token | Yes, small network only | [EAGLE](https://arxiv.org/pdf/2401.15077) |
| The target's own early layers | Draft by exiting early or skipping layers, verify with the full model | Sometimes | [LayerSkip](https://arxiv.org/pdf/2404.16710), [Draft & Verify](https://arxiv.org/pdf/2309.08168) |
| Multi-token prediction modules | Modules trained with the model to predict further ahead | Yes, during pretraining | [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) |

Some notes on these:

- **Copying works best when the output repeats the input.** Code editing, summarising and question answering over documents all re-use spans of the prompt. The prompt lookup author reports 2 to 4 times speed-ups on such tasks, measured on one 7-billion-parameter model with greedy decoding.
- **Self-drafting saves memory.** A separate draft model needs its own weights and its own KV cache. Methods that draft with the target model itself avoid that. Draft & Verify reports up to 1.99 times, and LayerSkip up to 2.16 times on summarisation.
- **Reported speed-ups are not directly comparable.** Each paper uses its own hardware, models and tasks. EAGLE reports 2.7 to 3.5 times on a 70-billion-parameter chat model, and REST 1.62 to 2.36 times on 7- and 13-billion-parameter models.

### Drafting a tree, not a line

A single draft sequence fails at its first wrong token. An alternative is to propose several candidates per position, arranged as a tree, and verify all branches in one pass using an attention mask that lets each branch see only its own ancestors.

![Diagram: on the left, a tree of seven drafted tokens after the prompt The cat: sat leads to on and down, on leads to the and a, and is leads to asleep. On the right, a grid with one row per token. Each row is filled only at the prompt, at the tokens above it in the tree and at itself.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/draft-tree.svg)

Diagram: seven guesses go through the large model together, numbered in the order they sit in the input. A row of the grid shows what that token may see: the prompt (grey), its ancestors and itself. Tokens 1 and 2 are rival guesses for the same place, so neither sees the other. One branch is accepted (yellow) and the rest are thrown away. The words are made up. Source: [speculative_decoding_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/speculative_decoding_diagrams.py).

- [SpecInfer](https://arxiv.org/pdf/2305.09781) organises drafts as a "token tree" and verifies it in parallel.
- [Medusa](https://arxiv.org/pdf/2401.10774) builds its tree from the top few predictions of each extra head.

This raises the chance that some branch survives, at the cost of a larger verification pass.

## Multi-token prediction

Multi-token prediction means training a model to predict several future tokens from each position, not just the next one. It connects to speculative decoding because the extra predictions are a ready-made draft.

- **The early version.** [Stern et al. (2018)](https://arxiv.org/pdf/1811.03115) proposed predicting several steps in parallel, then keeping the longest prefix that a scoring model agrees with. This is the draft-and-verify pattern, four years before the name.
- **As a training objective.** [Gloeckle et al. (2024)](https://arxiv.org/pdf/2404.19737) trained models with several output heads on a shared trunk. They report better results on coding benchmarks, and up to 3 times faster inference for a 4-token model when the extra heads are used for self-drafting.
- **In a production model.** [DeepSeek-V3](https://arxiv.org/pdf/2412.19437) adds sequential prediction modules during training, mainly to improve the main model. At inference they can be discarded, or re-used for speculative decoding.

## When it helps and when it hurts

The method spends spare compute. If there is none, it has nothing to spend.

| Situation | Effect |
|---|---|
| One request, or few, per GPU | Best case. The GPU is memory-bound and has idle arithmetic capacity. |
| Large batches under heavy load | The GPU is already busy. Verifying $\gamma + 1$ positions per request multiplies the work, and the extra tokens may not pay for it. |
| Output closely follows the input | High acceptance, large gains, even from simple copying. |
| Creative or high-temperature output | Lower acceptance. Leviathan et al. measured lower speed-ups with sampling than with greedy decoding. |
| Draft model too slow or too different | Can be slower than not speculating at all, as the snippet's last column shows. |

Two sources on the serving side:

- The [vLLM documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/) describes speculative decoding as a way to reduce the time between tokens under medium-to-low request rates on memory-bound workloads.
- [Liu et al.](https://arxiv.org/pdf/2406.14066) observe that speculative decoding can degrade serving performance if added without tuning. Their system measures conditions at run time and adjusts how much to speculate.

It combines naturally with [continuous batching](batching-and-paged-attention.md), but the two compete for the same spare capacity.

## Lossless in theory, nearly so in practice

- **The standard rule preserves the distribution.** That is the result derived above.
- **Arithmetic is not exact.** The [vLLM documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/) describes its implementation as lossless up to the precision limits of the hardware, and notes that floating-point differences and batch size can still cause small variations in output.
- **Some variants trade exactness for speed.** Medusa's "typical acceptance" accepts any reasonably likely token. Its authors present it as an alternative to the exact rule, not an equivalent. Check which rule a system uses before assuming identical output.

## Trade-offs

| Benefit | Cost |
|---|---|
| Fewer large-model passes per token | More total arithmetic and energy per token |
| Same output distribution (standard rule) | A second model, or extra heads, to obtain, load and keep in step with the target |
| No retraining of the target (for separate drafts, copying) | Speed-up varies with the text, so latency is less predictable |
| Works with greedy decoding and with sampling | Gains shrink as batch size and load grow |

## Common confusions

- **It is not distillation.** [Distillation](../../theory/03-training/distillation-and-synthetic-data.md) replaces the large model with a small one. Here the large model still decides every token.
- **The draft model does not need to be accurate for the output to be right.** Accuracy of the draft affects speed only.
- **It does not reduce compute.** It reduces waiting. Total work goes up.
- **It is not the same as the "speculative" in beam search or sampling several replies.** Those explore alternatives to choose between. This produces one sequence, the same one normal decoding would.
- **Accepting a token is not a quality judgement.** The rule is a statistical device that makes the final distribution come out as $p$.
- **It does not speed up reading the prompt.** That is what [prompt caching](prompt-and-prefix-caching.md) is for.

## Related concepts

- [Decoding and sampling](../../theory/04-generation/decoding-and-sampling.md): the sampling methods this must reproduce.
- [KV caching](kv-caching.md): why one decode step is memory-bound.
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): compute-bound versus memory-bound.
- [Batching and PagedAttention](batching-and-paged-attention.md): the other way to use spare capacity.
- [Probability essentials](../../theory/01-foundations/probability-essentials.md): distributions and sampling.
- [Prompt and prefix caching](prompt-and-prefix-caching.md): the matching optimisation for the prompt.
- [Model routing and cascades](model-routing-and-cascades.md): choosing a cheaper model outright instead of drafting with one.
- [Inference economics](../05-serving-systems/inference-economics.md): what faster decoding is worth.

## Sources

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/pdf/2211.17192) (Leviathan et al., 2022)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/pdf/2302.01318) (Chen et al., 2023)
- [Blockwise Parallel Decoding for Deep Autoregressive Models](https://arxiv.org/pdf/1811.03115) (Stern et al., 2018)
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/pdf/2401.10774) (Cai et al., 2024)
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/pdf/2401.15077) (Li et al., 2024)
- [LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding](https://arxiv.org/pdf/2404.16710) (Elhoushi et al., 2024)
- [Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding](https://arxiv.org/pdf/2309.08168) (Zhang et al., 2023)
- [REST: Retrieval-Based Speculative Decoding](https://arxiv.org/pdf/2311.08252) (He et al., 2023)
- [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/pdf/2305.09781) (Miao et al., 2023)
- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/pdf/2404.19737) (Gloeckle et al., 2024)
- [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437) (DeepSeek-AI, 2024)
- [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](https://arxiv.org/pdf/2406.14066) (Liu et al., 2024)
- [Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding](https://arxiv.org/pdf/2401.07851) (Xia et al., 2024)
- [Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding) (Saxena, 2023)
- [Speculative decoding, vLLM documentation](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- [Assisted Generation: a new direction toward low-latency text generation](https://huggingface.co/blog/assisted-generation) (Gante, 2023)
