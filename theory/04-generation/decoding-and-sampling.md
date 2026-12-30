# Decoding and sampling

## In one sentence

The model outputs a probability for every possible next token, and the decoding strategy is the rule for turning those probabilities into one chosen token.

## Why it matters

- The same model can sound robotic, sensible or unhinged depending only on these settings.
- Settings such as temperature and top-p appear in every LLM API, so it pays to know exactly what they do.
- Always picking the most likely token sounds ideal, but it produces noticeably worse long-form text.

## The generation loop

1. Run the model on the tokens so far. Get one score (logit) per vocabulary entry.
2. Convert scores to probabilities with softmax.
3. Choose one token using a decoding strategy.
4. Append it and go back to step 1, until a stop token or a length limit.

Everything in this file is about step 3.

The loop itself is animated in [Autoregressive generation loop](autoregressive-generation-loop.md#the-loop).

## Strategy 1: greedy

- Pick the single most likely token every time.
- Deterministic: the same prompt always gives the same output.
- Fine for short, factual outputs. For longer text it can fall into repetition, as the [Hugging Face generation guide](https://huggingface.co/docs/transformers/generation_strategies) notes.

## Strategy 2: beam search

- Keep several candidate sequences (beams) alive at once.
- At each step, extend every beam and keep the ones with the highest overall probability.
- It can find a sequence that greedy misses, because a slightly less likely first token may lead to a much more likely continuation.
- For example, take the start "The" ([Hugging Face: How to generate text](https://huggingface.co/blog/how-to-generate)). Greedy picks "nice" (0.5) and then "woman" (0.4), an overall probability of $0.5 \times 0.4 = 0.20$. Two beams also keep "dog" (0.4), which leads to "has" (0.9). That sequence scores $0.4 \times 0.9 = 0.36$, so it wins.
- It suits tasks where the output is tightly tied to the input, such as speech recognition or image captioning ([Hugging Face generation guide](https://huggingface.co/docs/transformers/generation_strategies)).

![Diagram: probability flowing from the word The to two choices of first word and then of second word. Nice takes 0.5 of it, and woman takes 0.4 of that, which leaves 0.20 for the pair. Dog takes 0.4, and has takes 0.9 of that, which leaves 0.36](../../visuals/diagrams/theory/04-generation/beam-search-tree.svg)

Diagram: the example above with every height to scale, so a taller box is a more likely piece of text. Greedy search takes the taller box at the first step, and never sees that "dog has" (yellow) ends up taller than "nice woman". "Other words" stands for many words, each less likely than the one shown. Their shares are what is left over (my arithmetic). Source: [decoding_and_sampling_diagrams.py](../../visuals/src/theory/04-generation/decoding_and_sampling_diagrams.py).

### Why maximising probability fails for open-ended text

[Holtzman et al. (2020)](https://arxiv.org/pdf/1904.09751) showed that the most probable text is often bland and repetitive:

- Once a phrase repeats, the model assigns even higher probability to repeating it again. This is a feedback loop.
- Human writing does not sit at maximum probability. People regularly choose less predictable, more informative words.

So for chat and writing, models sample instead.

## Strategy 3: pure sampling

- Draw the next token at random, in proportion to its probability.
- Problem: the vocabulary has tens of thousands of tokens. Each unlikely token has a tiny probability, but together this "unreliable tail" holds real mass. Sooner or later a nonsense token is drawn and the text goes off the rails.

The fixes below all reshape or trim the distribution before drawing.

## Temperature

Divide every logit by a number $t$ before the softmax:

$$p_i = \frac{\exp(z_i / t)}{\sum_j \exp(z_j / t)}$$

| Temperature | Effect |
|---|---|
| $t \to 0$ | Approaches greedy |
| $t < 1$ | Sharper: likely tokens become more likely |
| $t = 1$ | The model's own distribution |
| $t > 1$ | Flatter: unlikely tokens get more chance |

Worked example with logits $[4.0, 3.5, 1.0, 0.5, -2.0]$:

| | Token A | Token B | Token C | Token D | Token E |
|---|---|---|---|---|---|
| $t = 1$ | 0.592 | 0.359 | 0.029 | 0.018 | 0.001 |

Lowering $t$ would push more mass onto A. Raising it would spread mass towards C, D and E.

![Animation: the five probabilities changing shape as the temperature slider moves](../../visuals/gifs/theory/04-generation/temperature-reshapes-distribution.gif)

Animation: the same five logits at four temperatures. At $t = 0.5$ token A rises from 0.592 to 0.729. Near $t = 0$ it takes everything, which is greedy decoding. At $t = 2$ the bars flatten to 0.449, 0.350, 0.100, 0.078 and 0.022, and one of eight samples lands on token C. The order of the bars never changes. Source: [decoding_and_sampling.py](../../visuals/src/theory/04-generation/decoding_and_sampling.py).

## Top-k

- Keep only the $k$ most likely tokens, set the rest to zero, renormalise, then sample.
- [Fan et al. (2018)](https://arxiv.org/pdf/1805.04833) used $k = 10$ for story generation and found it much better than beam search.
- Weakness: $k$ is fixed. When the model is confident, $k$ lets in poor candidates. When many tokens are reasonable, $k$ cuts good ones off.

## Top-p (nucleus sampling)

- Sort tokens by probability. Keep the smallest set whose probabilities add up to at least $p$. Renormalise and sample.
- The set grows when the model is unsure and shrinks when it is confident. This fixes top-k's weakness ([Holtzman et al., 2020](https://arxiv.org/pdf/1904.09751)).

With the example above and $p = 0.9$: A and B together hold 0.951, so only A and B are kept.

## Min-p

- Find the top token's probability $p_{\max}$. Keep every token with probability at least $p_{\text{base}} \times p_{\max}$.
- The cut-off scales with the model's confidence, as with top-p, but it is defined relative to the favourite token.
- [Nguyen et al. (2025)](https://arxiv.org/pdf/2407.01082) designed it for high temperatures, where top-p lets in too many weak tokens. They suggest $p_{\text{base}}$ of 0.05 to 0.1 as a starting point.

With the example and $p_{\text{base}} = 0.1$: the threshold is $0.0592$, so again only A and B survive.

![Animation: top-k, top-p and min-p each cutting the tail of five probability bars and rescaling what is left](../../visuals/gifs/theory/04-generation/top-p-truncate-renormalise.gif)

Animation: the five bars from the temperature animation above. Top-k 2, top-p 0.9 and min-p 0.1 all keep only A and B here, and the two survivors are rescaled to 0.622 and 0.378 so that they sum to 1. The distribution is then flattened (temperature 1.4, a setting the note does not print): top-p and min-p both widen to let C in, while top-k still keeps exactly two. The line beside each rule shows what it keeps. Source: [decoding_and_sampling.py](../../visuals/src/theory/04-generation/decoding_and_sampling.py).

## Comparison

| Strategy | Random? | What it keeps | Adapts to confidence? |
|---|---|---|---|
| Greedy | No | Top 1 | n/a |
| Beam search | No | Best few sequences | n/a |
| Temperature | Yes | Everything, reweighted | No |
| Top-k | Yes | $k$ most likely | No |
| Top-p | Yes | Smallest set with mass $\ge p$ | Yes |
| Min-p | Yes | Tokens within a factor of the top one | Yes |

In practice these are combined: temperature first, then one or more truncation rules.

## All of them in one function

```python
import numpy as np

def sample_next(logits, temperature=1.0, top_k=None, top_p=None, min_p=None, rng=np.random.default_rng()):
    if temperature == 0:                                  # greedy: no randomness
        return int(np.argmax(logits))
    z = logits / temperature                              # 1. temperature rescales logits
    probs = np.exp(z - z.max()); probs /= probs.sum()     # 2. softmax
    keep = np.ones_like(probs, dtype=bool)
    order = np.argsort(-probs)                            # tokens from most to least likely
    if top_k is not None:                                 # 3a. keep the k most likely
        keep[order[top_k:]] = False
    if top_p is not None:                                 # 3b. keep the smallest set with mass >= p
        cum = np.cumsum(probs[order])
        cutoff = np.searchsorted(cum, top_p) + 1
        keep[order[cutoff:]] = False
    if min_p is not None:                                 # 3c. drop tokens far below the favourite
        keep &= probs >= min_p * probs.max()
    probs = np.where(keep, probs, 0.0); probs /= probs.sum()   # 4. renormalise
    return int(rng.choice(len(probs), p=probs))           # 5. draw
```

## Common confusions

- **Temperature 0 is greedy, not "more accurate".** It removes randomness. It does not make the model's top choice more correct.
- **Sampling settings do not change the model.** They only change how its output distribution is used.
- **Top-p of 1.0 and top-k equal to the vocabulary size both mean "off".**
- **The order of operations matters.** Applying temperature before truncation changes which tokens survive top-p and min-p.

## Related concepts

- [Transformer overview](../02-architecture/transformer-overview.md)
- [Tokenisation](../01-foundations/tokenisation.md)
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): makes each step of the loop cheap.
- [Speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md): produces several tokens per step without changing the output distribution.
- [Structured output and constrained decoding](structured-output-and-constrained-decoding.md): masking logits so the output fits a format.
- [Reasoning models and test-time compute](reasoning-models-and-test-time-compute.md): sampling several answers and voting or verifying.
- [Watermarking and provenance](../08-safety/watermarking-and-provenance.md): planting a detectable signal by changing the sampling step
- [The autoregressive generation loop](autoregressive-generation-loop.md): the loop that sampling sits inside.
- [Logprobs, calibration and uncertainty](logprobs-calibration-and-uncertainty.md): what the probabilities mean.

## Sources

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/pdf/1904.09751) (Holtzman et al., 2020)
- [Hierarchical Neural Story Generation](https://arxiv.org/pdf/1805.04833) (Fan, Lewis, Dauphin, 2018)
- [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/pdf/2407.01082) (Nguyen et al., 2025)
- [Generation strategies, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/generation_strategies)
- [How to generate text: using different decoding methods for language generation with Transformers](https://huggingface.co/blog/how-to-generate) (von Platen, 2020)
