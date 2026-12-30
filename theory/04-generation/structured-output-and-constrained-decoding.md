# Structured output and constrained decoding

## In one sentence

Constrained decoding guarantees that a model's output fits a required format, such as JSON matching a schema, by removing every token that would break the format before each token is chosen.

## Why it matters

- **Programs read model output.** A missing brace or a misspelt field name crashes the code that parses it.
- **Asking nicely is not a guarantee.** A model told to "reply in JSON" usually does, and occasionally does not. At scale, occasionally is every day.
- **It is what makes tool calls reliable.** The "strict" option in [tool use](../05-capabilities/tool-use-and-function-calling.md) is constrained decoding applied to a tool's arguments.
- **It costs almost nothing when done well,** and can even make generation faster.
- **It has limits that are easy to miss.** A guaranteed shape is not a guaranteed correct answer.

## Three levels of guarantee

| Level | How it works | What you can rely on |
|---|---|---|
| Prompting | Describe the format in the prompt, perhaps with examples | Nothing certain. Depends on the model. |
| JSON mode | The provider ensures the output is valid JSON | Parses as JSON, but fields may be missing, extra or wrongly typed |
| Schema-constrained output | The provider enforces a schema you supply | Parses, and has exactly the fields and types in the schema |

[OpenAI's announcement of Structured Outputs](https://openai.com/index/introducing-structured-outputs-in-the-api/) (August 2024) gives a sense of the gap, on its own test of complex schemas:

- An older model with prompting alone: under 40%.
- A newer model trained specifically to follow schemas: 93%.
- The same model with constrained decoding: 100%.

Training gets most of the way. Only a hard constraint closes the gap, because, as the announcement says, "model behavior is inherently non-deterministic".

## The key idea: mask the logits

Recall the [generation loop](decoding-and-sampling.md): the model produces one score (a logit) per vocabulary entry, the scores become probabilities, and one token is sampled.

Constrained decoding adds one step in the middle.

1. Run the model. Get the logits.
2. **Work out which tokens are allowed next,** given the format and what has been written so far.
3. **Set the logit of every other token to minus infinity.** After softmax, their probability is exactly zero.
4. Sample as usual from what remains, with whatever temperature or top-p is in use.
5. Update the record of where we are in the format, and repeat.

In symbols, if $A$ is the set of allowed tokens and $p(t)$ the model's probability for token $t$:

$$p'(t) = \frac{p(t)}{\sum_{u \in A} p(u)} \text{ for } t \in A, \qquad p'(t) = 0 \text{ otherwise}$$

The allowed tokens keep their relative proportions. The forbidden ones vanish.

The model itself is untouched. No weights change, and the model does not know the mask exists. All the work is in step 2.

![Animation: a mask removing every token that would break the format, step by step](../../visuals/gifs/theory/04-generation/constrained-decoding-mask.gif)

Animation: the format `{"age": N}` drawn as a chain of states, and a vocabulary of 33 tokens with random scores. At each step the tokens that keep the output valid stay green, every other score is set to minus infinity, and one survivor is sampled. A token that covers several characters moves the marker several states. The output is `{"age": 938}`. This is the first run of the code in [Constrained decoding from scratch](#constrained-decoding-from-scratch), which also gives the tallies of 1,000 valid outputs out of 1,000 with the mask and none without. Source: [structured_output_and_constrained_decoding.py](../../visuals/src/theory/04-generation/structured_output_and_constrained_decoding.py).

## Why step 2 is hard

Deciding which characters may come next is a textbook parsing problem. Three things make the token version harder.

- **Tokens are not characters.** A [token](../01-foundations/tokenisation.md) is a chunk of text. One token might be `{"`, another `": `, another `7}`. A single token can finish one part of the format and begin the next.
- **The vocabulary is large.** Llama 3.1 has about 128,000 tokens. Checking each one against the format at every step is far too slow if done naively.
- **The answer changes at every step.** After `{"age": ` a digit is allowed; after one digit, a digit or `}`. OpenAI calls this "dynamic constrained decoding".

[Willard and Louf (2023)](https://arxiv.org/abs/2307.09702) describe the naive approach, checking the whole vocabulary at each step, as a fixed cost of $O(N)$ per token, where $N$ is the vocabulary size. The practical systems below all exist to avoid that.

## Describing the format

Three kinds of description are in use, from least to most expressive.

| Description | Can express | Cannot express | Machine that checks it |
|---|---|---|---|
| Regular expression | Fixed patterns: dates, phone numbers, one of a set of choices | Arbitrary nesting | Finite-state machine: a fixed set of states with allowed moves between them |
| Context-free grammar | Nested structures: JSON, SQL, programming languages | Rules that depend on meaning, such as "this ID must exist" | The same, plus a stack to remember how deep the nesting is |
| JSON Schema | The shape of a JSON object: fields, types, allowed values | Whatever the engine's supported subset leaves out | Compiled into a grammar first |

**Why nesting needs a stack.** To close brackets correctly, the checker must remember how many are open. A finite-state machine has a fixed number of states, so it cannot count to an arbitrary depth. [OpenAI's announcement](https://openai.com/index/introducing-structured-outputs-in-the-api/) gives this as its reason for choosing grammars: finite-state approaches "cannot generally express recursive types".

**A grammar, concretely.** This one is from the [llama.cpp grammar guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), written in its GBNF format. It forces the output to be a bulleted list:

```
root ::= ("- " item)+
item ::= [^\n]+ "\n"
```

- `root` is the whole output: one or more repetitions of `- ` followed by an `item`.
- `item` is one or more characters that are not a newline, then a newline.

**JSON Schema is the usual interface.** Developers write a schema, often generated from a Pydantic or Zod class, and the engine converts it to a grammar. OpenAI states that it converts "the supplied JSON Schema into a context-free grammar".

Grammar-based constraint long predates JSON modes. [PICARD](https://arxiv.org/abs/2109.05093) (Scholak et al., 2021) rejected inadmissible tokens at each step to keep generated SQL valid, and [Geng et al. (2023)](https://arxiv.org/abs/2305.13971) argued that grammars can serve as a general framework for structured language tasks.

## Making it fast

The engines differ in detail but share one strategy: do the expensive work once, before generation, so that each step is a lookup.

**Outlines: an index from state to allowed tokens.** [Willard and Louf (2023)](https://arxiv.org/abs/2307.09702):

- Treat the format as a finite-state machine.
- Before generating anything, try every vocabulary token from every state, and record which tokens are accepted and which state each leads to.
- During generation, the allowed set is a dictionary lookup on the current state: $O(1)$ on average instead of $O(N)$.

The code below implements exactly this.

**XGrammar: split tokens by whether they need the stack.** [Dong et al. (2024)](https://arxiv.org/abs/2411.15100) handle full grammars, where the stack makes a complete index impossible.

- Most tokens can be judged from the current position in the grammar alone. These are **context-independent**, and their validity is precomputed and cached.
- A few tokens run past the end of the current rule, so judging them needs the whole stack. These are **context-dependent** and are checked at run time.
- For Llama 3.1 with a JSON grammar, the context-dependent tokens were under 1% of the vocabulary: 1,134 out of 128,000.
- The paper reports a mask in under 40 microseconds per token.

**llguidance: a fast parser over a token tree.** The [llguidance](https://github.com/guidance-ai/llguidance) library walks a prefix tree of all tokens with an Earley parser (a general parsing algorithm for context-free grammars).

- Its README reports about 50 microseconds of CPU time per mask for a 128,000-token vocabulary, with no significant start-up cost.
- It also states that llguidance powers OpenAI's Structured Outputs for JSON Schema.

**Overlap with the GPU.** The mask is computed on the CPU, and depends only on tokens already generated. XGrammar computes it while the GPU is busy with the forward pass, so the two overlap rather than add.

For scale: a forward pass typically takes milliseconds, and these masks take tens of microseconds.

**The one-off cost.** Preparing a schema takes time on first use.

- OpenAI: typical schemas take under 10 seconds on the first request, complex ones up to a minute; later requests with the same schema reuse the cached result ([announcement](https://openai.com/index/introducing-structured-outputs-in-the-api/)).
- Anthropic: the schema is compiled before the model runs and cached for up to 24 hours since last use ([documentation](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), read December 2026).

Agents make this harder, because the required structure changes within a single response: free text, then a tool call with one schema, then another. [XGrammar-2](https://arxiv.org/abs/2601.04426) (Li et al., 2026) targets this case, switching grammars when a trigger tag appears and reusing cached work across different schemas.

## Constrained decoding from scratch

The format is `{"age": N}` where N is a whole number from 1 to 999. The "model" is **random logits**, not a real model: the point is to show that the mask alone forces valid output, even from a model with no idea what JSON is.

```python
import json, re
import numpy as np

# 1. The format we want, as a regular expression and as a hand-built state machine (DFA).
PATTERN = r'\{"age": [1-9][0-9]{0,2}\}'
PREFIX = '{"age": '                       # states 0..8 walk through this literal text
FIRST, SECOND, THIRD, DONE = 8, 9, 10, 12  # 8: needs first digit; 9, 10, 11: after 1, 2, 3 digits

def step(state, ch):
    """Move the DFA by one character. Return the next state, or None if ch is not allowed."""
    if state < FIRST:
        return state + 1 if ch == PREFIX[state] else None
    if state == FIRST:
        return SECOND if ch in "123456789" else None
    if state in (SECOND, THIRD):
        return state + 1 if ch in "0123456789" else (DONE if ch == "}" else None)
    if state == 11:
        return DONE if ch == "}" else None
    return None                            # DONE: nothing more may follow

# 2. A toy vocabulary. Tokens are chunks of characters, as in a real tokeniser.
VOCAB = ['{', '{"', '"', 'a', 'g', 'e', 'ge', 'age', '":', '": ', ':', ' ', '}', '}}', '7}', '42', '100',
         'name', 'the', ' years', 'null', '\n'] + list("0123456789") + ["<eos>"]
EOS = len(VOCAB) - 1

# 3. Precompute the index once: for every state, which tokens are allowed and where they lead.
def walk(state, token):
    for ch in token:
        state = step(state, ch)
        if state is None:
            return None
    return state

INDEX = {s: {} for s in range(DONE + 1)}
for s in INDEX:
    for tid, tok in enumerate(VOCAB[:-1]):
        end = walk(s, tok)
        if end is not None:
            INDEX[s][tid] = end
INDEX[DONE][EOS] = DONE                    # once the pattern is complete, only <eos> is allowed

# 4. Generation. The "model" is random logits (NOT a real model): it has no idea about JSON.
def generate(rng, constrained, max_tokens=12):
    state, out = 0, ""
    for _ in range(max_tokens):
        logits = rng.normal(size=len(VOCAB))
        if constrained:
            mask = np.full(len(VOCAB), -np.inf)
            mask[list(INDEX[state])] = 0.0   # 0 for allowed tokens, -inf for the rest
            logits = logits + mask
        probs = np.exp(logits - logits.max())
        tid = rng.choice(len(VOCAB), p=probs / probs.sum())
        if tid == EOS:
            break
        out += VOCAB[tid]
        if constrained:
            state = INDEX[state][tid]
    return out

def valid(text):
    return re.fullmatch(PATTERN, text) is not None

print("allowed tokens per state:", {s: len(INDEX[s]) for s in INDEX})
print("state 0 allows:", [VOCAB[t] for t in INDEX[0]])
print("state 9 allows:", [VOCAB[t] for t in INDEX[9]])
for constrained in (False, True):
    rng = np.random.default_rng(0)
    outs = [generate(rng, constrained) for _ in range(1000)]
    label = "constrained  " if constrained else "unconstrained"
    print(f"{label}: {sum(map(valid, outs))}/1000 valid; first three: {outs[:3]}")
print("parsed:", json.loads(outs[0]))
```

Output:

```
allowed tokens per state: {0: 2, 1: 1, 2: 2, 3: 2, 4: 1, 5: 3, 6: 1, 7: 1, 8: 12, 9: 13, 10: 12, 11: 1, 12: 1}
state 0 allows: ['{', '{"']
state 9 allows: ['}', '7}', '42', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
unconstrained: 0/1000 valid; first three: ['\n', '59ge70', '5":":75\nnullage years3name100']
constrained  : 1000/1000 valid; first three: ['{"age": 938}', '{"age": 831}', '{"age": 874}']
parsed: {'age': 938}
```

Walking through it:

1. **`step`** is the finite-state machine, written by hand. States 0 to 7 walk through the fixed text `{"age": `. State 8 needs a first digit, which may not be zero. States 9 and 10 accept another digit or the closing brace. State 11 has three digits and accepts only the brace. State 12 means finished.
2. **`VOCAB`** is a toy vocabulary with multi-character tokens, as real tokenisers have. Note `'": '`, which covers three characters, and `'7}'`, which is a digit and a brace in one token.
3. **`walk`** feeds a whole token through the machine one character at a time. If any character is rejected, the token is rejected.
4. **`INDEX`** is the precomputed table: for each state, the allowed tokens and the state each leads to. This is the Outlines idea. It is built once, before any generation.
5. **The first lines of output** show the index at work. State 0 allows only `{` and `{"`. State 9 allows any digit, `}`, and the multi-character tokens `7}` and `42`, each of which crosses more than one step of the pattern.
6. **`generate`** draws random logits. When constrained, it adds a mask that is 0 for allowed tokens and minus infinity for the rest, then samples normally.
7. **Results:** without the mask, none of 1,000 outputs is valid. With it, all 1,000 are, and the first parses as JSON.
8. **`<eos>`** (end of sequence) is allowed only in the finished state, so the output cannot stop early or run on.

A real engine differs in scale, not in kind: a vocabulary a few thousand times larger, a state machine built automatically from the schema, and a stack for nesting.

## A side benefit: skipping forced tokens

Sometimes the format leaves only one possibility. After `{"` in the example above, the next characters must be `age": `.

If only one continuation is valid, the model does not need to be asked. The engine can insert those tokens directly and skip the forward passes. This is called **fast-forwarding**.

- [JSONSchemaBench](https://arxiv.org/abs/2501.10868) (Geng et al., 2025) found constrained decoding could speed up generation by 50% compared with unconstrained decoding, and attributes the best result, from the Guidance engine, to fast-forwarding.
- [DOMINO](https://arxiv.org/abs/2403.06988) (Beurer-Kellner et al., 2024) combined precomputation with speculative insertion of this kind, reporting "virtually no overhead" and in some cases almost a 2× speed-up.

The same benchmark shows the opposite is possible: two other engines were substantially slower than unconstrained generation. Implementation matters.

## What the guarantee does not cover

| Limit | Detail |
|---|---|
| Wrong values | The shape is enforced, not the content. OpenAI's own example: the model can still get a step wrong in a mathematical solution. |
| Truncation | If generation hits the token limit, the JSON is cut off mid-object and will not parse. |
| Refusals | A model may decline for safety reasons, and the refusal does not match the schema. OpenAI returns it in a separate field. |
| Partial schema support | Every engine supports a subset of JSON Schema. Unsupported features are rejected or silently not enforced. |
| Rules outside the schema | "End date after start date" or "this customer ID exists" cannot be expressed. Validate them in your own code. |

Details from the [OpenAI](https://developers.openai.com/api/docs/guides/structured-outputs) and [Anthropic](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) documentation (read December 2026):

- OpenAI's strict mode requires every object to set `additionalProperties` to false and every field to be listed as required. An optional field is expressed by allowing `null` as its value.
- Anthropic notes that string lengths are not enforced, and that in rare cases a response might still not match the schema.
- Both say to check why generation stopped before parsing.

**Coverage varies a lot between engines.** [JSONSchemaBench](https://arxiv.org/abs/2501.10868) tested six engines on about 10,000 real-world schemas. On its hardest set of schemas from GitHub, the best open-source engine produced compliant output for 41% of schemas and the weakest for 3%. A schema that works in one engine may be rejected, or loosely enforced, in another.

## Does constraining the output hurt the answer?

This has been argued both ways. The disagreement is instructive.

**The claim.** [Tam et al. (2024)](https://arxiv.org/abs/2408.02442), in "Let Me Speak Freely?", reported "a significant decline in LLMs' reasoning abilities under format restrictions", with stricter formats doing more damage. They also found that classification tasks could improve under JSON mode.

**The rebuttal.** [Will Kurt at .txt](https://blog.dottxt.ai/say-what-you-mean.html) re-ran three of the tasks with Llama 3 8B and found structured output slightly ahead on each: 0.78 against 0.77, 0.77 against 0.73, and 0.44 against 0.41. His criticisms:

- The structured and unstructured runs used different prompts, so the comparison was not like for like.
- Some structured prompts never described the format the model was supposed to produce.

**A detail from the original paper explains much of the gap.** In one model's JSON-mode responses, 100% put the `answer` field before the `reason` field. The model was committing to an answer and then writing a justification, which turns [chain-of-thought reasoning](reasoning-models-and-test-time-compute.md) into direct answering.

**Later evidence.**

- [JSONSchemaBench](https://arxiv.org/abs/2501.10868) measured accuracy on three reasoning tasks with and without constraints. Every constrained engine matched or beat the unconstrained baseline, the best by about three percentage points.
- [The Constraint Tax](https://arxiv.org/abs/2605.26128) (Ray, 2026), a single-author preprint on models under 3 billion parameters, found the opposite for small models and answer-only schemas. Hard constraints raised schema validity from 61.5% to 100% but lowered answer accuracy from 19.7% to 11.0%. Its recommendation: "reason free, constrain late".

**A reading that fits all four.**

- A schema with no room to think removes the model's working. A weak model suffers most.
- A schema that places a reasoning field before the answer field keeps the working, and the constraint then costs little or helps.
- The prompt must still describe the format. The mask stops wrong tokens, but it does not tell the model what is wanted.

## A subtler cost: the mask distorts probabilities

Masking is local. It looks one token ahead and asks "can this still lead to something valid?" It does not ask how likely a valid ending is.

A worked example (my arithmetic). Suppose the model, unconstrained, behaves like this:

- It starts with token A 60% of the time. After A, only 10% of its continuations are valid.
- It starts with token B 40% of the time. After B, every continuation is valid.

What the model "wants", restricted to valid outputs:

- Valid outputs starting with A: 0.60 × 0.10 = 0.06.
- Valid outputs starting with B: 0.40 × 1.00 = 0.40.
- So A should begin 0.06 / 0.46 ≈ 13% of valid outputs, and B about 87%.

What constrained decoding does:

- At the first step, both A and B can lead to something valid, so neither is masked. A is chosen 60% of the time.
- After A, the mask forces the model down paths it considered unlikely.

So A-outputs appear 60% of the time when they should appear 13% of the time. The output is always valid, but it is over-sampling the model's least confident region.

![Diagram: the model starts with A 60% of the time and with B 40% of the time. Only 10% of what follows A is valid, and all of what follows B. Two bars compare the mix of valid outputs: the model wants 13% A and 87% B, and the mask gives 60% A and 40% B](../../visuals/diagrams/theory/04-generation/mask-distortion.svg)

Diagram: the worked example above, with every height to scale. Most of branch A (yellow) leads to invalid text, so A deserves only a thin slice of the valid outputs. The mask lets A through at the first token and only then steers it to a valid ending. A therefore keeps its full 60%. Source: [structured_output_and_constrained_decoding_diagrams.py](../../visuals/src/theory/04-generation/structured_output_and_constrained_decoding_diagrams.py).

[Park et al. (2024)](https://arxiv.org/abs/2405.21047) name the goal of sampling from the correct distribution **grammar-aligned decoding**, and show that ordinary constrained decoding can produce outputs "with likelihoods that are not proportional to the ones given by the LLM". Their fix uses earlier samples to estimate how likely each prefix is to end validly.

In practice the distortion is small when the model already intends to follow the format, which is why describing the format in the prompt matters.

## Practical guidance

- **Describe the format in the prompt as well.** In llama.cpp the schema ["is only used to constrain the model output and is not injected into the prompt"](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). The [vLLM documentation](https://docs.vllm.ai/en/latest/features/structured_outputs/) says that including the schema in the prompt "can improve the results notably in most cases". Hosted APIs may add this for you: Anthropic states that its API adds a system prompt explaining the output format.
- **Put reasoning before the answer.** Fields are generated in schema order. A `reasoning` field placed first gives the model its working space; placed last, it is a justification written after the fact.
- **Or use two steps.** Let the model answer freely, then convert that answer to the schema in a second call. Tam et al. found this performed nearly identically to unrestricted answers on most models.
- **Use enumerations for classification.** Restricting a field to a fixed list of labels removes a whole class of parsing errors.
- **Keep schemas simple.** Name fields clearly, avoid deep nesting, and check which features your engine enforces.
- **Check the stop reason before parsing,** and allow enough output tokens for the whole object.
- **Validate anyway.** Check values and business rules in code.
- **Keep the schema stable.** Anthropic notes that changing the output format invalidates the [prompt cache](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) for that conversation.

## With tools and reasoning models

- **Strict tool calls use the same machinery.** Anthropic's documentation says strict tool use "uses the same grammar pipeline" as JSON outputs.
- **Thinking is left unconstrained.** For [reasoning models](reasoning-models-and-test-time-compute.md), the schema applies to the final answer. Anthropic states that the schema does not apply to thinking, and vLLM activates the constraint only once the reasoning section has ended.
- **Grammars beyond JSON.** OpenAI's [custom tools](https://developers.openai.com/api/docs/guides/function-calling) can constrain free-text tool input with a grammar or a regular expression, for cases such as SQL where JSON is the wrong shape.

## Where to find it

| System | What it offers | Engine, where stated |
|---|---|---|
| [OpenAI API](https://developers.openai.com/api/docs/guides/structured-outputs) | JSON Schema output; strict function calls; grammars for custom tools | llguidance for JSON Schema, according to the [llguidance README](https://github.com/guidance-ai/llguidance) |
| [Anthropic API](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) | JSON outputs; strict tool use | Not named; described as a grammar pipeline |
| [Gemini API](https://ai.google.dev/gemini-api/docs/structured-output) | JSON Schema output | Not stated |
| [vLLM](https://docs.vllm.ai/en/latest/features/structured_outputs/) | Choice, regex, JSON Schema, grammar, structural tags | XGrammar or Guidance, selected automatically by default |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) | GBNF grammars; JSON Schema converted to GBNF | Built in; llguidance optional |
| [Outlines](https://github.com/dottxt-ai/outlines) | Python library for regex, JSON Schema and grammars | Its own index-based method |

(Read December 2026. Engines change often.)

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Prompt only | Works everywhere; full freedom | No guarantee; needs retries and repair code |
| JSON mode | Always parses | Shape not guaranteed |
| Schema-constrained | Shape guaranteed | Schema subset; first-request compile time; possible distortion |
| Answer-only schema | Shortest output | No room to reason; can lower accuracy, especially for small models |
| Reasoning field first | Keeps accuracy | More output tokens |
| Two-step (free, then format) | Reasoning untouched | Two calls |
| Regex rather than grammar | Simple and fast | No nesting |

## Common confusions

- **Constrained decoding does not retrain or change the model.** It filters the model's choices at each step.
- **Valid is not the same as correct.** The guarantee is about shape.
- **JSON mode is not schema enforcement.** It promises parseable JSON and nothing about fields.
- **The model does not see the schema unless it is also in the prompt.** The mask blocks tokens silently.
- **Temperature still applies.** Sampling happens after the mask, among the allowed tokens.
- **A constraint is not always a slowdown.** With fast-forwarding it can reduce the number of forward passes.
- **It is different from [speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md).** That speeds up generation without changing the output distribution; this changes which outputs are possible.
- **A stricter schema is not always better.** Forcing a bare answer removes the reasoning that would have produced a good one.

## Related concepts

- [Decoding and sampling](decoding-and-sampling.md): the loop that masking plugs into
- [Tokenisation](../01-foundations/tokenisation.md): why tokens and characters do not line up
- [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md): strict tool arguments
- [Reasoning models and test-time compute](reasoning-models-and-test-time-compute.md): why room to think matters
- [Serving engines compared](../../hardware-engineering/05-serving-systems/serving-engines-compared.md): which engines support grammars
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md)
- [Cost of constrained decoding](../../hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md): where the time goes, and how engines keep it small.

## Sources

- [Introducing Structured Outputs in the API](https://openai.com/index/introducing-structured-outputs-in-the-api/) (OpenAI, 2024)
- [Structured outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs) and [function calling guide](https://developers.openai.com/api/docs/guides/function-calling) (OpenAI, read December 2026)
- [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) (Anthropic, read December 2026)
- [Structured output](https://ai.google.dev/gemini-api/docs/structured-output) (Google Gemini API, read December 2026)
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (Willard and Louf, 2023)
- [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100) (Dong et al., 2024)
- [XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs](https://arxiv.org/abs/2601.04426) (Li et al., 2026)
- [llguidance](https://github.com/guidance-ai/llguidance) (Guidance AI, read December 2026)
- [GBNF grammar guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) (llama.cpp, read December 2026)
- [Structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) (vLLM, read December 2026)
- [PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models](https://arxiv.org/abs/2109.05093) (Scholak et al., 2021)
- [Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning](https://arxiv.org/abs/2305.13971) (Geng et al., 2023)
- [Guiding LLMs The Right Way: Fast, Non-Invasive Constrained Generation (DOMINO)](https://arxiv.org/abs/2403.06988) (Beurer-Kellner et al., 2024)
- [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) (Park et al., 2024)
- [Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models](https://arxiv.org/abs/2408.02442) (Tam et al., 2024)
- [Say What You Mean: A Response to 'Let Me Speak Freely'](https://blog.dottxt.ai/say-what-you-mean.html) (Kurt, 2024)
- [JSONSchemaBench: Generating Structured Outputs from Language Models](https://arxiv.org/abs/2501.10868) (Geng et al., 2025)
- [The Constraint Tax](https://arxiv.org/abs/2605.26128) (Ray, 2026)
