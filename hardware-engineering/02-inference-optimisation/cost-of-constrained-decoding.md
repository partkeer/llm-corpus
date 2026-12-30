# Cost of constrained decoding

## In one sentence

Guaranteeing that output follows a format means working out, before every token, which of roughly a hundred thousand vocabulary entries are still allowed, and the engineering question is how to do that in microseconds on a CPU so that it never holds up a GPU working in milliseconds.

The idea itself, and what it guarantees, is covered in [structured output and constrained decoding](../../theory/04-generation/structured-output-and-constrained-decoding.md). This note is about what it costs.

## Why it matters

- Structured output is on by default for tool calls and agents. Any overhead applies to a large share of all generation.
- The mask is computed on the CPU, one sequence at a time, while the model runs on the GPU in a batch. A slow mask stalls the whole batch.
- The cost has three separate parts with different remedies: compiling the format, computing each mask, and applying it.
- Done well, constraining output can make generation faster, not slower.

## Where the time goes

| Stage | When | Typical scale | Paid by |
|---|---|---|---|
| Compile the format | Once per new schema or grammar | Milliseconds to tens of seconds | The first request, as time to first token |
| Compute the mask | Every token, every sequence | Microseconds to milliseconds | Every step |
| Apply the mask | Every token | Small, but crosses from CPU to GPU | Every step |
| Skip forced tokens | Whenever the format leaves one choice | Saves whole model passes | A saving |

## Why the naive mask is slow

At each step the engine must decide, for every token in the vocabulary, whether appending it keeps the output valid.

The theory note has an animation of this decision on a 33-token vocabulary, under [The key idea: mask the logits](../../theory/04-generation/structured-output-and-constrained-decoding.md#the-key-idea-mask-the-logits).

Three things make this harder than it sounds.

- **Vocabulary size.** Around 128,000 tokens in current models.
- **Tokens are not characters.** A token may be several characters, and may straddle a boundary in the format: `"},` closes a string, closes an object and starts the next item in one token. Each must be checked character by character.
- **Nesting.** Formats like JSON need a stack to track open brackets, so the set of possible states is unbounded and cannot all be worked out in advance.

Checking every token character by character costs about a millisecond per mask at realistic sizes (my arithmetic, in the code below). The llguidance documentation gives a similar figure for its unoptimised path: about 1.5 ms for a full mask on a typical JSON schema.

A millisecond sounds small. A decode step is itself only milliseconds to tens of milliseconds, and the mask is needed for every sequence in the batch.

## Making the mask fast

### Precompute per state

For a format with a finite set of states, such as a regular expression, the mask for each state can be computed once and stored. At run time the mask is a table lookup.

This was the approach of [Outlines](https://arxiv.org/abs/2307.09702) (Willard and Louf, 2023). The cost moves to compile time, and to memory: one mask of 128,000 bits per state.

### Split tokens by whether they need the stack

For nested formats, [XGrammar](https://arxiv.org/html/2411.15100) (Dong et al., 2024) observes that most tokens can be judged from the current position in the grammar alone. Only a few depend on what is further down the stack.

- The first kind are precomputed and cached per grammar position.
- The second kind are checked at run time, and there are few of them.
- Storing whichever is shorter, the accepted list or the rejected list, cut the cache for one JSON grammar from 160 MB to under half a megabyte.

Reported result: under 40 microseconds per token for JSON, and up to 100 times faster than earlier engines on general grammars.

### Walk a trie of the vocabulary

[llguidance](https://github.com/guidance-ai/llguidance) (read December 2026) takes the opposite approach and precomputes almost nothing.

- The vocabulary is arranged as a prefix tree, so tokens sharing a prefix share the work of checking it. If `"na` is invalid, every token starting with it is rejected in one step.
- A fast lexer handles the character-level rules, and a parser handles nesting.
- A further shortcut, which the authors call the slicer, applies to common cases.

![Diagram: seven tokens spelled out letter by letter. On the left each token is checked separately, and five of them fail at the same letter a, for 24 characters checked. On the right the tokens share their beginnings in a tree, the letter a fails once, and everything after it is skipped, for 8 characters checked.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/vocabulary-trie.svg)

Diagram: seven tokens, for a format that allows only the fields "note" and "number". Checked one at a time, five tokens fail at the same letter (yellow). In the tree that letter is read and rejected once, and the grey letters behind it are never looked at. The tokens and the format are made up, and the character counts are my arithmetic for them. Source: [cost_of_constrained_decoding_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/cost_of_constrained_decoding_diagrams.py).

Reported result: about 50 microseconds per mask on average with a 128,000-token vocabulary, with under 1% of masks taking over 1 ms, and no significant start-up cost.

### The pattern

Every fast engine does the same two things: share work across tokens, and move work from each step to an earlier time. They differ in how far they move it.

## Compile time

The more an engine precomputes, the longer the first request with a new format waits.

| Engine | Reported compile time | Source |
|---|---|---|
| Outlines | 3.48 s median on one benchmark set; 22 s on a SQL grammar | JSONSchemaBench; Arjmandi |
| XGrammar | Over 1,000 ms on tool-calling formats | XGrammar-2 paper |
| XGrammar-2 | About 10 ms | XGrammar-2 paper |
| llguidance, llama.cpp | Close to zero: computed during generation | JSONSchemaBench |
| OpenAI API | Under 10 s typically, up to a minute for complex schemas, then cached | OpenAI |
| Anthropic API | Compiled before the model runs, cached for up to 24 hours | Anthropic |

Sources: [Geng et al. (2025)](https://arxiv.org/html/2501.10868), [Arjmandi (2026)](https://arxiv.org/html/2607.11951v1), [Li et al. (2026)](https://arxiv.org/html/2601.04426). The API figures are from [OpenAI's announcement](https://openai.com/index/introducing-structured-outputs-in-the-api/) (2024) and [Anthropic's documentation](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) (read December 2026).

### Why compile time now matters more

With a fixed schema, compilation happens once and is cached. Agents break that assumption.

- Tool definitions differ between applications and change between turns.
- A format that allows "free text, then optionally one of these tool calls" must switch grammars mid-output.

XGrammar-2 targets this case. It compiles in about 10 ms, switches sub-grammar when the model emits a registered tag, and reuses cached masks across grammars that share structure. Its authors report an end-to-end gap to unconstrained generation of no more than 6%.

## The batch problem

The model produces logits for the whole batch in one GPU step. The masks come from the CPU, one per constrained sequence.

- If masks are computed one after another, mask time is multiplied by the batch size. Forty microseconds becomes 2.5 ms at batch 64, a quarter of a 10 ms step.
- The GPU cannot start the next step until every sequence has sampled its token. One slow mask delays all.

Remedies:

- **Threads.** Compute masks for different sequences in parallel on separate cores.
- **Overlap.** Start computing the next mask while the GPU is running the model. XGrammar's authors describe designing the grammar engine together with the serving engine for this, and report nearly zero added time per token in their setup.
- **Bound the worst case.** Averages hide the tail. A mask that takes 10 ms once in a hundred thousand tokens still stalls a batch.

![Diagram: three timelines of two model steps, each with a GPU row and a CPU row. With masks made one after another, the GPU waits 2.56 ms after each 10 ms step. With 16 threads it waits 0.16 ms. With masks made while the model step runs, there is no wait.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/masks-per-batch.svg)

Diagram: two steps for a batch of 64, at 40 microseconds per mask and 10 ms per model step, drawn to scale. The GPU has to wait (yellow) until the last mask is ready. More threads shorten the wait, and making the masks while the model runs hides it. The last timeline is ideal: copying the mask and choosing the token are left out of all three. Source: [cost_of_constrained_decoding_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/cost_of_constrained_decoding_diagrams.py).

A single-author 2026 preprint adds a further effect: compiling a new schema uses enough CPU to slow other requests sharing the batch, by about a third for the duration of the compile in its measurement ([Arjmandi, 2026](https://arxiv.org/html/2607.11951v1)).

## Applying the mask

The mask must reach the logits.

- Logits live on the GPU. The mask is built on the CPU. Either the mask is copied to the GPU and applied there, or the logits are copied to the CPU and sampled there.
- A mask for 128,000 tokens is 16 kilobytes as bits. The copy is small. The synchronisation between the two devices is what costs.
- Applying it is one addition of minus infinity to the forbidden entries. See [decoding and sampling](../../theory/04-generation/decoding-and-sampling.md).

## The saving: forced tokens

A format often leaves only one valid continuation. After `{"na` in a schema with one field called `name`, the next characters are fixed.

An engine can insert those tokens directly and skip the model's sampling for them. The model still has to process them at some point, but as input, which is far cheaper than generating them. See [inference arithmetic](inference-arithmetic.md).

- JSONSchemaBench found constrained decoding could be 50% faster than unconstrained generation for this reason. In one table the unconstrained model took 15.4 ms per output token and the Guidance engine 6.4 ms.
- The saving depends on the schema. Long fixed field names help. Free-text fields do not.

## What it costs overall

With a modern engine, on a cached schema:

| Component | Size |
|---|---|
| Compile | Zero, once cached |
| Mask | Tens of microseconds per token per sequence |
| Model step | Milliseconds |
| Net | A few percent slower, or faster where tokens are forced |

The costs that remain are at the edges:

- The first request with a new schema.
- Complex or deeply nested grammars, where per-token cost rises. XGrammar-2's authors measured a competing engine at over 1,000 microseconds per token on one tool-calling format.
- Large batches on machines with few CPU cores.
- Unsupported schema features, which the engine either rejects or silently ignores. This is a correctness cost, covered in the theory note.

vLLM handles the variety by offering several engines and choosing between them per request ([vLLM documentation](https://docs.vllm.ai/en/latest/features/structured_outputs/), read December 2026).

## Counting the work in code

```python
import math

# A tiny vocabulary and a format: an integer in square brackets, such as [42].
VOCAB = ["[", "]", "0", "1", "7", "42", "100", "[1", "7]", "]]", "a", "cat", " ", "[cat", "1a", "007"]

def step(state, ch):
    """A three-state machine: before '[', inside the number, after ']'. None means invalid."""
    if state == "start":
        return "digits0" if ch == "[" else None
    if state in ("digits0", "digits"):               # digits0: no digit seen yet
        if ch.isdigit():
            return "digits"
        return "done" if ch == "]" and state == "digits" else None
    return None                                      # nothing may follow the closing bracket

def walk(state, token):
    """Feed a token's characters through the machine. Returns (end state, character steps used)."""
    steps = 0
    for ch in token:
        state = step(state, ch)
        steps += 1
        if state is None:
            break
    return state, steps

STATES = ["start", "digits0", "digits", "done"]

# Method 1: at every generation step, test every vocabulary token.
def naive_mask(state):
    work, allowed = 0, []
    for token in VOCAB:
        end, steps = walk(state, token)
        work += steps
        if end is not None:
            allowed.append(token)
    return allowed, work

# Method 2: do that once per state when the format is compiled, then look masks up.
compile_work, table = 0, {}
for s in STATES:
    table[s], w = naive_mask(s)
    compile_work += w

print("Allowed tokens per state")
for s in STATES:
    print(f"  {s:<8} {table[s]}")

output = ["[", "42", "7", "]"]                       # tokens the model emits
state, naive_total = "start", 0
for token in output:
    allowed, work = naive_mask(state)
    assert token in allowed
    naive_total += work
    state, _ = walk(state, token)
print(f"\nCharacter steps for {len(output)} tokens: naive {naive_total}, "
      f"table {compile_work} once at compile time then {len(output)} lookups")

# Scale it up: what the same two methods cost with a real vocabulary.
V, AVG_CHARS, NS_PER_STEP = 128_000, 4, 2            # tokens, characters per token, nanoseconds per step
naive_us = V * AVG_CHARS * NS_PER_STEP / 1000
print(f"\nReal vocabulary: naive mask about {naive_us:,.0f} microseconds per token "
      f"({V:,} tokens x {AVG_CHARS} characters x {NS_PER_STEP} ns)")

# Budget: how mask time compares with the model's own step time.
print("\nMask time against a 10 ms decode step")
print(f"{'mask per sequence':>18} {'batch':>6} {'threads':>8} {'mask ms':>8} {'share of step':>14}")
for mask_us in (40, 1000):
    for batch, threads in ((1, 1), (64, 1), (64, 16), (256, 16)):
        mask_ms = mask_us * math.ceil(batch / threads) / 1000
        print(f"{mask_us:>15} us {batch:>6} {threads:>8} {mask_ms:>8.2f} {mask_ms / 10:>13.0%}")
```

Output:

```text
Allowed tokens per state
  start    ['[', '[1']
  digits0  ['0', '1', '7', '42', '100', '7]', '007']
  digits   [']', '0', '1', '7', '42', '100', '7]', '007']
  done     []

Character steps for 4 tokens: naive 89, table 81 once at compile time then 4 lookups

Real vocabulary: naive mask about 1,024 microseconds per token (128,000 tokens x 4 characters x 2 ns)

Mask time against a 10 ms decode step
 mask per sequence  batch  threads  mask ms  share of step
             40 us      1        1     0.04            0%
             40 us     64        1     2.56           26%
             40 us     64       16     0.16            2%
             40 us    256       16     0.64            6%
           1000 us      1        1     1.00           10%
           1000 us     64        1    64.00          640%
           1000 us     64       16     4.00           40%
           1000 us    256       16    16.00          160%
```

Walking through it:

1. `VOCAB` is a toy vocabulary of 16 tokens. The format is an integer in square brackets.
2. `step` is the format as a state machine: before the bracket, inside the number, after the closing bracket. `walk` feeds one token through it character by character and counts the steps.
3. `naive_mask` tests every token from the current state. Its `work` is the number of character steps.
4. The table method runs `naive_mask` once for each of the four states, when the format is compiled.
5. The printed table shows the masks. From `start` only `[` and `[1` are allowed. Multi-character tokens such as `7]` are allowed when every character fits.
6. Generating four tokens costs 89 character steps the naive way. The table costs 81 steps once, then four lookups. For longer outputs the table wins by a growing margin.
7. Scaled to a real vocabulary, the naive method is about a millisecond per token. The figure of 2 nanoseconds per character step is an assumption.
8. The last table compares mask time with a 10 ms decode step. At 40 microseconds per mask, one thread and batch 64, masking adds a quarter to the step. With 16 threads it adds 2%.
9. At 1,000 microseconds per mask, even 16 threads leave the mask as 40% of the step at batch 64. This is why engines aim for tens of microseconds.

The toy format has four states and no nesting. Real grammars need the stack-aware methods described above.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Precompute all masks | Fastest per token | Long compile; memory; limited to simpler formats |
| Compute on the fly | No compile time; handles any grammar | More work per token; a longer tail |
| Cache compiled schemas | Compile once | Stale or cold cache on new schemas |
| Mask threads | Scales with batch | Needs CPU cores beside the GPU |
| Forced-token insertion | Skips model sampling | More engine complexity |
| Supporting less of JSON Schema | Faster, simpler engine | Schemas rejected or partly enforced |

## Common confusions

- **"Constrained decoding slows generation."** With a current engine it costs a few percent, and can be faster where the format forces tokens.
- **"The mask is computed on the GPU."** It is computed on the CPU and applied to logits from the GPU.
- **"Compile time is a one-off."** Only if the schema repeats. Agents with changing tool sets compile often.
- **"Average mask time is what matters."** The slowest mask in the batch sets the step time.
- **"A bigger vocabulary costs nothing."** Naive mask cost grows in proportion to it.
- **"The cost is in the model."** The model does the same work. The cost is in the bookkeeping around it.
- **"Fast means correct."** Speed and schema coverage are measured separately, and engines differ on both.

## Related concepts

- [Structured output and constrained decoding](../../theory/04-generation/structured-output-and-constrained-decoding.md): what is being enforced and why.
- [Decoding and sampling](../../theory/04-generation/decoding-and-sampling.md): where the mask is applied.
- [Tool use and function calling](../../theory/05-capabilities/tool-use-and-function-calling.md): the main consumer.
- [Inference arithmetic](inference-arithmetic.md): the step time the mask must fit inside.
- [Batching and paged attention](batching-and-paged-attention.md): why one slow sequence delays others.
- [Tokenisation](../../theory/01-foundations/tokenisation.md): why tokens and characters do not line up.
- [Serving engines compared](../05-serving-systems/serving-engines-compared.md): which engines use which masking library.
- [Prompt and prefix caching](prompt-and-prefix-caching.md): another per-schema cache with a warm-up cost.

## Sources

- Willard and Louf (2023), [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
- Dong et al. (2024), [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/html/2411.15100)
- Li et al. (2026), [XGrammar-2: Dynamic and Efficient Structured Generation Engine for Agentic LLMs](https://arxiv.org/html/2601.04426)
- Guidance AI, [llguidance](https://github.com/guidance-ai/llguidance) (read December 2026)
- Geng et al. (2025), [JSONSchemaBench: A Rigorous Benchmark of Structured Outputs for Language Models](https://arxiv.org/html/2501.10868)
- Arjmandi (2026), [GRID: Grammar-Railed Decoding for Enterprise SQL Generation](https://arxiv.org/html/2607.11951v1)
- vLLM, [Structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) (read December 2026)
- OpenAI (2024), [Introducing Structured Outputs in the API](https://openai.com/index/introducing-structured-outputs-in-the-api/)
- Anthropic, [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) (read December 2026)
