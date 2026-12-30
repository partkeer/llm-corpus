# Autoregressive generation loop

## In one sentence

An LLM writes text by repeating one small cycle (run the model, pick one token, append it to the input) until something tells it to stop, and almost every practical property of LLMs, from cost to latency to streaming, follows from that cycle.

## Why it matters

- The model itself only ever predicts **one next token**. Everything that looks like writing a paragraph is a loop wrapped around it.
- The loop explains the bill: output tokens cost more than input tokens because each one needs its own pass.
- It explains latency: a pause before the first token, then a steady stream.
- It explains several behaviours: models cannot go back and revise, errors compound, and responses can be cut off mid-sentence.
- API parameters such as `max_tokens`, `stop` and `stream` are controls on this loop.

## The loop

"Autoregressive" means each output is fed back in as input for the next step.

1. **Tokenise.** Turn the prompt into token ids. See [tokenisation](../01-foundations/tokenisation.md).
2. **Forward pass.** Run the model on the sequence. It returns **logits**: one score for every token in the vocabulary, for the next position.
3. **Choose.** Turn the logits into one token id, by taking the top one or by sampling. See [decoding and sampling](decoding-and-sampling.md).
4. **Check for stop.** If a stop condition is met, finish.
5. **Append.** Add the chosen token to the sequence and go back to step 2.
6. **Detokenise.** Turn the new token ids back into text, usually as they arrive.

Two facts about this loop are easy to miss.

- **The model has no state between steps other than the text.** The only thing passed from one step to the next is the growing token sequence. (The KV cache, covered below, is a saved copy of work already done, not extra information.)
- **Choosing is outside the model.** The network produces scores. A separate piece of code decides which token to take. That is why temperature can be changed per request without touching the model.

![Animation: the generation loop adding one token per trip until the end token appears](../../visuals/gifs/theory/04-generation/generation-loop-append.gif)

Animation: the prompt "the dog" goes round the loop six times. Each trip the model gives a score for every token in a ten-token vocabulary, a separate step takes the top one, and that token joins the sequence that is fed back in. The sixth choice is `<eos>`, so the loop stops with the stop reason `end_turn`. The scores come from the toy model in [The loop in code](#the-loop-in-code). Two hardware animations start from this picture: [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md#how-it-works-step-by-step) shows what is saved between trips, and [speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md#how-it-works-step-by-step) shows several tokens accepted in one trip. Source: [autoregressive_generation_loop.py](../../visuals/src/theory/04-generation/autoregressive_generation_loop.py).

## Training and generation are different procedures

The same network is used in two ways.

| | Training | Generation |
|---|---|---|
| Input | A full piece of real text | The prompt, plus what the model has written so far |
| Passes | One pass gives a prediction at every position at once | One pass per new token |
| What each position sees before it | The **true** earlier tokens | The model's **own** earlier tokens |
| Parallel across positions | Yes | No |

Feeding in the true earlier tokens during training is called **teacher forcing**, covered in [language modelling objective](../01-foundations/language-modelling-objective.md).

The training column is animated in that note, under [One sequence gives many training examples](../01-foundations/language-modelling-objective.md#one-sequence-gives-many-training-examples): one pass, with a prediction and a loss at every position.

The gap between the two columns has a name, **exposure bias**. In training the model never sees its own mistakes. In generation it must continue from them. [Bengio et al. (2015)](https://arxiv.org/abs/1506.03099) described how this lets errors accumulate along a sequence.

![Diagram: the sentence "The cat sat on the mat" in two lanes. In both, the model wrongly predicts "in" after "The cat sat". In training the true token "on" goes in next, and the later predictions are right. In generation "in" goes in next, and the model continues with "a box"](../../visuals/diagrams/theory/01-foundations/teacher-forcing.svg)

Diagram: how one wrong guess plays out under each column of the table. In training the true token goes in next (yellow, top), so the words after it are not affected. In generation the wrong guess goes in (yellow, bottom), and the model builds on it. The sentence and the mistake are made up, and a real model does not always drift like this. Source: [language_modelling_objective_diagrams.py](../../visuals/src/theory/01-foundations/language_modelling_objective_diagrams.py).

In practice large LLMs cope well, but the effect is visible. Once a model has written something wrong, it tends to continue as if it were true, because the wrong text is now part of the input and the most probable continuation of a confident statement is more of the same. See [hallucination](../05-capabilities/hallucination.md).

## Stop conditions

The loop has no natural end. Something must stop it.

| Condition | Who decides | What it looks like |
|---|---|---|
| End-of-sequence token | The model | It predicts a special token meaning "finished". The loop sees it and stops |
| Maximum output tokens | The caller | A hard cap. Output is cut wherever it happens to be |
| Stop sequence | The caller | A string that ends generation as soon as it appears |
| Tool call | The model | It emits a tool request. The loop pauses for the application to run it |
| Context window full | The system | No room for another token |
| Safety refusal or filter | The provider | Generation is halted or blocked |

### The end-of-sequence token

The model learns to stop the same way it learns everything else: by predicting the next token. Training text has an end marker after each document or each chat turn, so the model learns when that marker is likely. In chat models the marker is the end-of-turn token from the [chat template](../03-training/instruction-tuning-and-chat-templates.md).

This means stopping is a prediction and can be wrong. A model can end too early, or fail to end and ramble until the cap.

### Reading the stop reason

APIs report why the loop ended. Always check it.

| Meaning | Anthropic `stop_reason` | OpenAI `finish_reason` |
|---|---|---|
| Model finished naturally | `end_turn` | `stop` |
| Hit the output cap | `max_tokens` | `length` |
| Hit a caller's stop sequence | `stop_sequence` | `stop` |
| Wants to call a tool | `tool_use` | `tool_calls` |
| Blocked or declined | `refusal` | `content_filter` |
| Ran out of context window | `model_context_window_exceeded` | |

Sources: [Anthropic stop reasons](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) and [OpenAI chat API reference](https://platform.openai.com/docs/api-reference/chat/create), both read December 2026.

The practical rule: a response that ended on the length cap is **incomplete**. If it was meant to be JSON, it is probably invalid. Hidden reasoning tokens count towards the cap too, so a reasoning model can spend the whole budget thinking and return no visible answer. See [reasoning models and test-time compute](reasoning-models-and-test-time-compute.md).

Open-source libraries have their own defaults. Hugging Face's `generate()` returns at most 20 new tokens unless told otherwise, which regularly surprises new users ([Hugging Face text generation guide](https://huggingface.co/docs/transformers/main/en/llm_tutorial)).

## The loop in code

A complete loop around a toy model. The "model" here just counts which word follows each pair of words in four short sentences. The loop around it is the real thing.

```python
import numpy as np

# A tiny stand-in for an LLM: next-word scores from counting which word follows each pair.
corpus = ("the cat sat on the mat . <eos> the dog sat on the rug . <eos> "
          "the dog sat on the mat . <eos> the cat saw the dog . <eos>").split()
vocab = sorted(set(corpus))
tok = {w: i for i, w in enumerate(vocab)}
counts = {}
for a, b, c in zip(corpus, corpus[1:], corpus[2:]):
    counts.setdefault((tok[a], tok[b]), np.full(len(vocab), 0.01))[tok[c]] += 1

def model(ids):
    """Return logits for the next token. A real LLM looks at all of ids; this toy uses the last two."""
    return np.log(counts.get((ids[-2], ids[-1]), np.ones(len(vocab))))

def generate(prompt, max_new_tokens, temperature=0.0, stop=None, seed=0):
    rng = np.random.default_rng(seed)
    ids = [tok[w] for w in prompt.split()]            # 1. tokenise
    new = []
    while True:
        logits = model(ids)                           # 2. forward pass -> logits
        if temperature == 0:
            nxt = int(np.argmax(logits))              # 3. choose: greedy ...
        else:
            p = np.exp(logits / temperature); p /= p.sum()
            nxt = int(rng.choice(len(vocab), p=p))    #    ... or sample
        if vocab[nxt] == "<eos>":                     # 4. stop: model chose to end
            return new, "end_turn"
        ids.append(nxt); new.append(vocab[nxt])       # 5. append and go round again
        if stop and vocab[nxt] == stop:               # 4. stop: caller's stop sequence
            return new[:-1], "stop_sequence"
        if len(new) >= max_new_tokens:                # 4. stop: length cap
            return new, "max_tokens"

for kwargs in [dict(max_new_tokens=20),
               dict(max_new_tokens=4),
               dict(max_new_tokens=20, stop="on"),
               dict(max_new_tokens=20, temperature=1.0, seed=1)]:
    words, reason = generate("the dog", **kwargs)
    print(f"{str(kwargs):<52} -> {' '.join(words):<28} [{reason}]")

# Work done by the loop: token positions processed to produce n_out tokens after a prompt.
def positions(n_prompt, n_out, cache):
    if cache:                                         # prompt once, then one new token per step
        return n_prompt + (n_out - 1)
    return sum(n_prompt + i for i in range(n_out))    # re-read everything each step

print()
for n_prompt, n_out in [(1_000, 100), (1_000, 1_000), (100_000, 1_000)]:
    a, b = positions(n_prompt, n_out, False), positions(n_prompt, n_out, True)
    print(f"prompt {n_prompt:>7,}, output {n_out:>5,}: no cache {a:>12,} positions, "
          f"with KV cache {b:>8,}  ({a / b:,.0f}x)")
```

Output:

```text
{'max_new_tokens': 20}                               -> sat on the mat .             [end_turn]
{'max_new_tokens': 4}                                -> sat on the mat               [max_tokens]
{'max_new_tokens': 20, 'stop': 'on'}                 -> sat                          [stop_sequence]
{'max_new_tokens': 20, 'temperature': 1.0, 'seed': 1} -> sat on the rug .             [end_turn]

prompt   1,000, output   100: no cache      104,950 positions, with KV cache    1,099  (95x)
prompt   1,000, output 1,000: no cache    1,499,500 positions, with KV cache    1,999  (750x)
prompt 100,000, output 1,000: no cache  100,499,500 positions, with KV cache  100,999  (995x)
```

Walking through it:

1. The first block builds the toy model. `counts` records, for each pair of words, how often each word came next. `model(ids)` returns the log of those counts as logits. A real LLM would run a transformer over all of `ids` here.
2. In `generate`, step 1 turns the prompt into ids. Everything after that is the `while True` loop.
3. Step 2 calls the model. Step 3 picks a token: the highest-scoring one if temperature is 0, otherwise a random draw from the temperature-adjusted probabilities.
4. The three `return` statements are the three stop conditions: the model produced `<eos>`, the caller's stop word appeared, or the cap was reached. Each returns a different reason.
5. **Run 1** (no limits that bite): the loop produces "sat on the mat ." and then the model predicts `<eos>`. Reason: `end_turn`.
6. **Run 2** (cap of 4): the same text is cut before the full stop. Reason: `max_tokens`. Nothing in the output itself says it is incomplete. Only the reason does.
7. **Run 3** (stop word "on"): generation ends when "on" appears, and the stop word is not included.
8. **Run 4** (temperature 1): a different seed gives a different sentence. Same model, same prompt.
9. The last block counts work. Without a cache, every step re-reads the whole sequence, so producing 1,000 tokens after a 1,000-token prompt processes about 1.5 million token positions. With a KV cache it processes about 2,000.

## Why the loop is affordable: prefill and decode

Read naively, the loop reruns the whole model over the whole sequence for each new token. That would make long outputs quadratically expensive.

The fix is the [KV cache](../../hardware-engineering/02-inference-optimisation/kv-caching.md). In a causal model, an earlier token's internal values never change when later tokens are added. So they are computed once and kept.

This splits generation into two phases with very different characters:

| | Prefill | Decode |
|---|---|---|
| What happens | The whole prompt is processed in one pass | One new token per pass |
| Parallel across tokens | Yes | No |
| Limited by | Compute | Memory bandwidth |
| Sets | Time to first token | Tokens per second |
| Billed as | Input tokens | Output tokens |

That is why output tokens are priced several times higher than input tokens, and why a long prompt delays the first word but barely slows the rest. The numbers are worked through in [inference arithmetic](../../hardware-engineering/02-inference-optimisation/inference-arithmetic.md).

![Diagram: Two timelines. In the first, one request waits in a queue, goes through prefill and then produces ten evenly spaced tokens, with brackets for time to first token, inter-token latency and end-to-end latency. In the second, four overlapping requests share the GPU, and a frame picks out a stretch of time in which 11 tokens arrive.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/request-timeline.svg)

Diagram: the two phases on a timeline. Prefill (violet) reads the whole prompt in one pass and ends with the first token. After that, every decode step (blue) gives one token (yellow) at an even pace. In the lower half four requests share the GPU, and throughput counts the tokens of all of them. The times are made up. Source: [inference_arithmetic_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/inference_arithmetic_diagrams.py).

## Streaming

Because tokens are produced one at a time, they can be sent one at a time.

- APIs do this with **server-sent events**: one long-lived HTTP response that delivers a series of small messages.
- In Anthropic's API a stream starts with a `message_start` event, delivers text in `content_block_delta` events, and ends with `message_stop` ([streaming documentation](https://platform.claude.com/docs/en/build-with-claude/streaming)).
- Streaming does not make generation faster. It makes the wait visible as progress.

One detail trips up implementers. A token is not always a whole character: one character can be split across tokens at the byte level. A streaming decoder has to hold back incomplete bytes until the rest arrives.

## Batching and the loop

A server runs many loops at once on one GPU by stacking requests into a batch.

- Requests have different prompt lengths and finish at different times.
- With **continuous batching**, a finished request leaves the batch and a waiting one joins, at any step. See [batching and PagedAttention](../../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md).
- When batching by hand with padding, the padding must go on the **left** for decoder-only models, so that the last position of every row is a real token. The Hugging Face guide lists right-padding as a common mistake.

## Is the output deterministic?

Often people expect temperature 0 to give identical output every time. It usually comes close, but is not guaranteed.

- Floating-point arithmetic on GPUs can give slightly different results depending on batch composition and hardware. A tiny difference can flip a near-tie between two tokens, and from that point the outputs diverge, because the loop feeds each choice back in.
- Providers update model versions and serving software.
- With temperature above 0, a fixed `seed` makes sampling repeatable only if everything else is identical. OpenAI's reference describes a fingerprint field for detecting backend changes that affect this.

## Variations on the loop

The basic loop produces one token per pass of the full model. Several techniques change that while keeping the output distribution the same or nearly so.

| Technique | What changes | Covered in |
|---|---|---|
| Speculative decoding | A small model drafts several tokens; the large model checks them in one pass | [Speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| Constrained decoding | A mask removes tokens that would break a grammar, before the choice | [Structured output and constrained decoding](structured-output-and-constrained-decoding.md) |
| Beam search | Several candidate sequences are kept alive in parallel | [Decoding and sampling](decoding-and-sampling.md) |
| Tool calls | The loop pauses, outside code runs, the result is appended, the loop resumes | [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md) |
| Diffusion generation | Many tokens are produced per pass and refined. Not autoregressive | [Alternative sequence models](../02-architecture/alternative-sequence-models.md) |

Agents add an outer loop around this inner one: generate until a tool call, run the tool, append the result, generate again. The inner loop is unchanged.

## Consequences of generating left to right

- **No revision.** A token, once emitted, is fixed. The model cannot go back and change an earlier word. Reasoning models work around this by drafting in a scratchpad first.
- **Commitment.** The first tokens constrain everything after. A model that starts an answer with "Yes" will tend to justify "Yes".
- **Order matters in prompts and outputs.** Asking for the reasoning before the answer gives the answer access to the reasoning. Asking for the answer first does not.
- **Length is not known in advance.** The model does not plan a length. It decides at each step whether to stop.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Higher output cap | Fewer truncated answers | Higher worst-case cost and latency |
| Stop sequences | Precise control over where output ends | Can cut off valid output containing the sequence |
| Streaming | Better perceived latency; can cancel early | More complex client code; partial output must be handled |
| Greedy decoding | Most repeatable | Can loop or be bland |
| One token per pass | Simple, exact | Latency grows linearly with output length |

## Common confusions

- **"The model generates a whole response."** It generates one token. The response is the loop's doing.
- **"The model remembers what it was thinking for the previous token."** Nothing carries over except the tokens. Internal values are recomputed, or read from a cache that holds exactly what recomputing would give.
- **"The KV cache changes the output."** It is a speed optimisation. The result is the same as recomputing from scratch.
- **"The model knows how long its answer will be."** It predicts an end token when ending seems likely. Length emerges step by step.
- **"A response that stops is a response that finished."** Check the stop reason. A length cap looks the same as a natural ending unless you look.
- **"Streaming is faster."** Total time is the same. The first words arrive sooner.
- **"Temperature 0 guarantees identical outputs."** It removes deliberate randomness. Small numerical differences can still change a token.
- **"Input and output tokens cost the same to compute."** Input tokens are processed together in one parallel pass. Each output token needs its own.

## Related concepts

- [Decoding and sampling](decoding-and-sampling.md): step 3 of the loop in detail.
- [Language modelling objective](../01-foundations/language-modelling-objective.md): how the model learns to predict the next token, and teacher forcing.
- [Instruction tuning and chat templates](../03-training/instruction-tuning-and-chat-templates.md): where end-of-turn tokens come from.
- [Structured output and constrained decoding](structured-output-and-constrained-decoding.md): restricting the choice at each step.
- [Reasoning models and test-time compute](reasoning-models-and-test-time-compute.md): spending more loop iterations before answering.
- [Logprobs, calibration and uncertainty](logprobs-calibration-and-uncertainty.md): what the scores at each step mean.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): why the loop does not recompute everything.
- [Batching and PagedAttention](../../hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md): running many loops at once.
- [Speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md): more than one token per large-model pass.
- [Inference arithmetic](../../hardware-engineering/02-inference-optimisation/inference-arithmetic.md): time and cost of prefill and decode.

## Sources

- Bengio et al. (2015), [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099)
- Hugging Face, [Text generation guide](https://huggingface.co/docs/transformers/main/en/llm_tutorial) (read December 2026)
- Anthropic, [Stop reasons and fallback](https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) (read December 2026)
- Anthropic, [Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming) (read December 2026)
- OpenAI, [Chat completions API reference](https://platform.openai.com/docs/api-reference/chat/create) (read December 2026)
