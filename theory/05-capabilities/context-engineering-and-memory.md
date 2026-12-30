# Context engineering and memory

## In one sentence

Context engineering is the practice of deciding what goes into the model's context window at each step of a long task, and memory is the set of techniques for keeping information outside the window and bringing back only what is needed.

## Why it matters

- A model has no memory beyond its context window. Anything it "remembers" was put there by the surrounding software.
- Agents fill their windows fast. Every tool result, file and error message is appended, and the window is finite.
- Accuracy falls as the window fills, well before the hard limit. See [context window behaviour](../02-architecture/context-window-behaviour.md).
- In an agent, input tokens dominate cost. One production team reports an input-to-output ratio of around 100 to 1.
- The quality of an agent often depends more on how its context is managed than on which model it uses.

## From prompt engineering to context engineering

**Prompt engineering** is about wording one instruction well. **Context engineering** is broader: curating and maintaining the best set of tokens across the whole run, including everything that is not the prompt ([Anthropic, 2025](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)).

What competes for space in the window:

| Component | Typical behaviour over a long run |
|---|---|
| System prompt | Fixed |
| Tool definitions | Fixed, sometimes large |
| Retrieved documents | Added on demand |
| Conversation history | Grows steadily |
| Tool calls and results | Grows fastest |
| Model reasoning | Grows, often discarded |
| Notes and plans | Small, rewritten |

The guiding idea from Anthropic's guide is an **attention budget**: the model has a limited capacity to attend, and each added token draws on it. The goal is the smallest set of high-value tokens that makes the desired outcome likely.

## Four moves

A widely used way to organise the techniques, from the [LangChain team](https://blog.langchain.com/context-engineering-for-agents/), is by four verbs: **write** information outside the window, **select** what to bring in, **compress** what is there, and **isolate** work in separate windows.

![Diagram: a context window in the middle, holding a stack of text blocks, with four arrows. Write goes from the window out to notes and files. Select goes from search and memory into the window. Compress goes from a long block of old turns to a short summary. Isolate goes from a second window back to the first, carrying only a summary](../../visuals/diagrams/theory/05-capabilities/four-context-moves.svg)

Diagram: the four moves (yellow) and what each does to the window. Writing copies something out so that it can be dropped later. Compressing puts a short block in place of a long one, so in practice the two are never there together. With isolation, a second window does the reading and sends back only its summary. Block heights are not to scale. Source: [context_engineering_and_memory_diagrams.py](../../visuals/src/theory/05-capabilities/context_engineering_and_memory_diagrams.py).

### 1. Write: keep information outside the window

- **Scratchpads and notes.** The agent writes progress, decisions and open questions to a file and re-reads it when needed. Anthropic calls this structured note-taking.
- **The file system as memory.** The Manus team treats files as context that is unlimited in size, persistent and directly usable by the agent. A long web page can be dropped from the window as long as its URL or file path stays, because it can be fetched again ([Manus, 2025](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)).
- **A to-do list that is rewritten.** Manus has its agent keep rewriting a task list. This puts the overall plan at the **end** of the context, where recent tokens get the most attention, and counters drift on long tasks.

### 2. Select: bring in only what is needed

- **Just-in-time retrieval.** Instead of loading all possibly relevant data up front, give the agent lightweight references (file paths, queries, links) and tools to load them when needed. This mirrors how a person uses a filing system instead of memorising it.
- **Retrieval over a store.** Embedding search, keyword search or both. See [retrieval-augmented generation](retrieval-augmented-generation.md).
- **Tool selection.** Large tool sets confuse models and cost tokens. Showing only relevant tools helps, with a caveat on caching covered below.

### 3. Compress: shrink what is there

Two different operations go by this name.

**Clearing** removes content without replacing its meaning.

- Old tool results are the usual target: they are large and mostly irrelevant once acted on.
- Anthropic's API can do this automatically, replacing the oldest tool results with placeholders once input passes a threshold, 100,000 tokens by default ([context editing documentation](https://platform.claude.com/docs/en/build-with-claude/context-editing), read December 2026).
- It is cheap and loses nothing that can be fetched again.

**Compaction** replaces history with a summary.

- When the conversation nears the limit, the model writes a summary, and a new window starts from that summary plus the most recent messages.
- Anthropic offers this as a server-side feature: older turns are replaced by a summary block once input tokens reach a set trigger ([compaction documentation](https://platform.claude.com/docs/en/build-with-claude/compaction), read December 2026).
- It is lossy. Whatever the summary leaves out is gone. Anthropic's guidance is to tune the summarising prompt for recall first, so nothing important is dropped, then trim.

### 4. Isolate: give sub-tasks their own windows

A **sub-agent** is a separate model call with a fresh window. It does a piece of work and returns a short result.

- The sub-agent may use tens of thousands of tokens exploring. The main agent receives a condensed summary, often 1,000 to 2,000 tokens.
- The exploration never enters the main window.

The cost is real. Anthropic reports that its multi-agent research system uses about 15 times the tokens of a chat, against about 4 times for a single agent, and that it pays off for valuable tasks that parallelise well ([Anthropic, 2025](https://www.anthropic.com/engineering/multi-agent-research-system)).

There is also a coordination risk. A [Cognition essay](https://cognition.ai/blog/dont-build-multi-agents) argues that splitting work across agents is fragile: each action carries implicit decisions, and agents that do not see each other's full context make conflicting ones. The two positions are compatible. Isolation suits independent, read-heavy sub-tasks such as research. It suits tightly coupled work, such as editing one codebase, much less well.

## The interaction with caching

Context management and [prompt caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) pull against each other.

A cache works on the **prefix**. If the start of the prompt is identical to the previous call's, that part is cheap. Change one token and everything after it must be processed again at full price.

The Manus team calls cache hit rate the single most important metric for a production agent. Their rules:

1. **Keep the prefix stable.** No timestamps or other changing content near the start of the system prompt.
2. **Append only.** Do not edit earlier actions or results. Make serialisation deterministic, so the same data always produces the same tokens.
3. **Do not add or remove tools mid-run.** Tool definitions sit near the start, so changing them invalidates everything after. Manus keeps all tools defined and blocks unavailable ones at decoding time, by masking their tokens. See [structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md).

![Diagram: the same prompt sent twice. With the time at the start, the second request reuses nothing. With the time at the end, it reuses the tools, system prompt, documents and history.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/cache-friendly-prompt.svg)

Diagram: rule 1 in practice, for one prompt sent twice, a minute apart. The time is the only thing that changes. At the start it forces the server to process everything again (blue). At the end, the rest of the prompt is reused (yellow). The lengths are made up, and the user's new message is left out. Source: [prompt_and_prefix_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching_diagrams.py).

Clearing and compaction both break the append-only rule. Anthropic's documentation says so directly: clearing tool results invalidates the cached prefix, so clear enough at once to make that worthwhile. The practical consequence is to edit rarely and in large steps, not a little on every turn.

## Simulating the policies

A toy agent run of 80 steps. Each step adds a 150-token action and a 3,000-token tool result. Three policies are compared, with and without prefix caching.

```python
# Simulate an 80-step agent run under three context policies.
# Context is a list of (label, tokens) segments. Each step = one model call on the whole list.
SYSTEM, ACTION, RESULT, STEPS = 5_000, 150, 3_000, 80
LIMIT, KEEP, STUB, SUMMARY = 60_000, 5, 20, 2_000
CACHED_PRICE = 0.1                                   # cached input costs a tenth of fresh input

def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += x[1]
    return n

def run(policy):
    ctx, prev = [("system", SYSTEM)], []
    peak = total = cost = 0.0
    for step in range(STEPS):
        size = sum(t for _, t in ctx)
        if size > LIMIT and policy == "clear":       # blank all but the newest tool results
            results = [i for i, (label, _) in enumerate(ctx) if label.startswith("result")]
            for i in results[:-KEEP]:
                ctx[i] = (f"stub{i}", STUB)
        if size > LIMIT and policy == "compact":     # replace the history with a summary
            ctx = [("system", SYSTEM), (f"summary{step}", SUMMARY)] + ctx[-2 * KEEP:]
        size = sum(t for _, t in ctx)
        cached = common_prefix(ctx, prev)            # unchanged prefix is read from cache
        peak, total = max(peak, size), total + size
        cost += cached * CACHED_PRICE + (size - cached)
        prev = list(ctx)
        ctx += [(f"action{step}", ACTION), (f"result{step}", RESULT)]
    return peak, total, cost

print(f"{'policy':<22} {'peak context':>13} {'input tokens':>14} {'cost, no cache':>15} {'cost, cached':>13}")
for policy, name in [("keep", "keep everything"), ("clear", "clear old results"), ("compact", "compact to summary")]:
    peak, total, cost = run(policy)
    print(f"{name:<22} {peak:>13,.0f} {total:>14,.0f} {total:>15,.0f} {cost:>13,.0f}")

out = STEPS * ACTION
print(f"\noutput tokens in the whole run: {out:,}  "
      f"(input-to-output ratio with everything kept: {run('keep')[1] / out:,.0f} to 1)")
```

Output:

```text
policy                  peak context   input tokens  cost, no cache  cost, cached
keep everything              253,850     10,354,000      10,354,000     1,263,865
clear old results             59,650      3,204,980       3,204,980       626,597
compact to summary            58,550      3,025,100       3,025,100       609,815

output tokens in the whole run: 12,000  (input-to-output ratio with everything kept: 863 to 1)
```

Walking through it:

1. The context is a list of labelled segments. Each step is one model call on the whole list, so the cost of a step is the size of the list.
2. `common_prefix` finds how many tokens at the start are identical to the previous call. Those are cache hits, charged at a tenth of the normal price.
3. **Keep everything**: the window grows to 254,000 tokens and the run processes 10.4 million input tokens to produce 12,000 output tokens. That is a ratio of 863 to 1.
4. **Clear old results**: when the window passes 60,000 tokens, all but the five newest tool results are replaced by 20-token stubs. Peak size stays under 60,000 and total input falls by about 70%.
5. **Compact**: the history is replaced by a 2,000-token summary plus the last few steps. The totals are similar to clearing.
6. The caching column changes the picture. With caching, keeping everything costs only about twice as much as the other two, not three times as much, because an append-only context is almost entirely cache hits.
7. Clearing and compacting each break the cache at the moment they happen: the first changed segment and everything after it is charged in full on that call. They still come out ahead because they happen only a few times.

So with caching, the money argument for trimming is weaker than it first looks. The stronger argument is quality: a 254,000-token window full of stale tool output is where [context rot](../02-architecture/context-window-behaviour.md) sets in. The simulation says nothing about quality, and its sizes are invented.

![Animation: three bars for the size of an agent's context over 80 steps: one only grows, the other two rise to a limit of 60,000 tokens and fall back](../../visuals/gifs/theory/05-capabilities/context-policies-keep-clear-compact.gif)

Animation: the simulation above, one bar per policy, with the bar's length showing the size of the context at each step. "Keep everything" grows to 253,850 tokens. The other two rise to the 60,000-token limit, fall back and rise again, peaking at 59,650 and 58,550. Compacting leaves a short summary block beside the system prompt. The sizes are the simulation's invented ones. What a full window does to attention is animated under [The softmax has a fixed budget](../02-architecture/context-window-behaviour.md#the-softmax-has-a-fixed-budget). Source: [context_engineering_and_memory.py](../../visuals/src/theory/05-capabilities/context_engineering_and_memory.py).

## What the evidence says about trimming

- **Less can be better.** In a 2026 study of a long tool-using workflow, keeping the full history gave 71.0% task completion. Keeping only the last five tool call and result pairs gave 79.0% with 64% fewer tokens. Adding a summary of what was dropped gave 91.6% ([Lodha et al., 2026](https://arxiv.org/html/2606.10209)). The authors note this is one class of enterprise task.
- **Compaction is not free.** A 2026 study of data-analysis agents found compaction changed average accuracy by at most two points, helped on the longest tasks and hurt on short ones, by up to 8 points. It also multiplied output tokens 2.3 to 3.5 times and raised cost 1.2 to 1.8 times, because agents kept going for longer ([Sourati et al., 2026](https://arxiv.org/pdf/2610.20959)).
- **Input dominates.** In the first study, input tokens were over 99.7% of all tokens used. An industry paper makes the same point: agents spend orders of magnitude more tokens re-reading context than generating ([Ghosh et al., 2026](https://aclanthology.org/2026.emnlp-industry.129.pdf)).

One further observation from the Manus team runs against the instinct to tidy: **leave errors in**. When a failed action and its error message stay in the context, the model is less likely to repeat the mistake. Removing failures removes the evidence.

## Memory across sessions

Everything above concerns one long run. **Long-term memory** carries information from one conversation to the next.

### The building blocks

All memory systems follow the same three steps, named in the [LongMemEval](https://arxiv.org/abs/2410.10813) paper as indexing, retrieval and reading:

1. **Index**: decide what to store and in what form.
2. **Retrieve**: find the relevant stored items for the current situation.
3. **Read**: place them in the window and use them.

### Designs

| Design | How it works | Source |
|---|---|---|
| Tiered memory | Treat the window like RAM and external storage like disk. The model calls functions to move data between them | [MemGPT](https://arxiv.org/abs/2310.08560) |
| Memory stream with reflection | Store every observation as text. Periodically have the model write higher-level reflections over them. Retrieve when planning | [Generative Agents](https://arxiv.org/abs/2304.03442) |
| Extracted facts | After each exchange, extract salient facts, merge them with what is stored, and retrieve by similarity | [Mem0](https://arxiv.org/abs/2504.19413) |
| Files the model edits | The model reads and writes plain files in a memory directory through a tool | [Anthropic memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) |

The file-based approach has become common in coding agents because it is transparent: the memory is text that a person can read and correct. In Anthropic's version the file operations run on the application's side, and the documentation warns that every path must be validated so the model cannot be induced to read or write outside the memory directory.

### How well it works

Memory is harder than it looks. LongMemEval tests five abilities: extracting information, reasoning across sessions, reasoning about time, handling updated facts, and declining to answer when the information was never given. Commercial assistants and long-context models showed a 30% accuracy drop when information had to be remembered across sustained interactions.

Selective memory can beat brute force on cost. The Mem0 authors report 91% lower tail latency and over 90% lower token cost than passing the full history, by their own measurement.

### What goes wrong

- **Stale facts.** A stored fact that has since changed is retrieved and trusted.
- **Wrong retrieval.** A memory that looks similar but is irrelevant acts as a distractor.
- **Errors made permanent.** A mistaken inference written to memory is read back later as established fact.
- **Injection that persists.** If untrusted content can influence what is written to memory, a [prompt injection](../08-safety/jailbreaks-and-prompt-injection.md) can outlive the conversation it arrived in.
- **Privacy.** Stored personal details need the same care as any other user data.

## Practical guidance

| Advice | Reason |
|---|---|
| Keep the start of the context byte-for-byte stable | Cache hits |
| Design tools to return short, relevant output | Tool results are the fastest-growing part |
| Prefer references (paths, ids) over contents | Contents can be reloaded on demand |
| Clear old tool results before summarising | Clearing loses less than summarising |
| Edit context in large, infrequent steps | Each edit breaks the cache once |
| Keep a short, rewritten plan near the end | Recent tokens get the most attention |
| Keep failures visible | The model learns from them within the run |
| Use sub-agents for independent, read-heavy work | The exploration stays out of the main window |
| Make memory inspectable | Wrong memories need to be found and fixed |

## Trade-offs

| Technique | Gain | Cost |
|---|---|---|
| Append-only context | Maximum cache hits; nothing lost | Window fills; accuracy degrades |
| Clearing tool results | Large savings; little meaning lost | Breaks the cache; needs re-fetchable data |
| Compaction | Lets a task run past the window | Lossy; can extend runs and raise cost |
| Sub-agents | Clean main window; parallel work | Many more tokens; coordination errors |
| Long-term memory | Continuity across sessions | Stale or wrong memories; privacy and security exposure |

## Common confusions

- **"The model learns from our conversation."** Its weights do not change. Continuity comes from text being put back into the window.
- **"A bigger window removes the need for context engineering."** A bigger window raises the ceiling. Accuracy still falls as it fills, and cost still scales with what is sent.
- **"Compaction is safe because the model writes a good summary."** A summary is a lossy guess at what will matter later.
- **"More context is always more helpful."** Stale and near-duplicate material competes with what matters.
- **"Trimming context always saves money."** With prefix caching, an unchanged long context is cheap to resend, and editing it has a one-off cost.
- **"Memory is retrieval-augmented generation."** They share machinery. Memory adds the hard parts: deciding what to write, updating it and forgetting.
- **"Sub-agents share the main agent's context."** They start fresh, with only what they are handed. That is the point, and also the risk.

## Related concepts

- [Context window behaviour](../02-architecture/context-window-behaviour.md): why a full window performs worse.
- [Retrieval-augmented generation](retrieval-augmented-generation.md): the selection machinery.
- [Tool use and function calling](tool-use-and-function-calling.md): where most agent context comes from.
- [In-context learning and prompting](in-context-learning-and-prompting.md): the single-prompt view.
- [Code generation and coding agents](code-generation-and-coding-agents.md): the main place these techniques are applied.
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): measuring whether an agent's context handling works.
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): untrusted text in the window and in memory.
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): why a stable prefix is cheap.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): what the cache physically is.

## Sources

- Rajasekaran et al., Anthropic (2025), [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- LangChain (2025), [Context Engineering](https://blog.langchain.com/context-engineering-for-agents/)
- Ji, Manus (2025), [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- Hadfield et al., Anthropic (2025), [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- Yan, Cognition (2025), [Don't Build Multi-Agents](https://cognition.ai/blog/dont-build-multi-agents)
- Anthropic, [Compaction](https://platform.claude.com/docs/en/build-with-claude/compaction), [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) and [Memory tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) documentation (read December 2026)
- Lodha et al. (2026), [Less Context, Better Agents: Efficient Context Engineering for Long-Horizon Tool-Using LLM Agents](https://arxiv.org/html/2606.10209)
- Sourati et al. (2026), [Same Context, Different Agents: A Behavioral Study of Semantic Layers, Multi-Agent Orchestration and Memory Compaction in Data Agents](https://arxiv.org/pdf/2610.20959)
- Ghosh et al. (2026), [SCOPE: Stratum-Coordinated Optimization Pipeline for Efficient Agent Context](https://aclanthology.org/2026.emnlp-industry.129.pdf)
- Packer et al. (2023), [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- Park et al. (2023), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
- Chhikara et al. (2025), [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)
- Wu et al. (2025), [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813)
