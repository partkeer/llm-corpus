# Code generation and coding agents

## In one sentence

A coding agent is a language model placed in a loop with tools for reading files, editing them and running commands, so that it can work on a real codebase and check its own work by running it.

## Why it matters

- Code is the application where LLMs have had the largest practical effect.
- Code is checkable. A program can be run and tested, which gives the model feedback that prose never provides.
- The model alone is only part of the system. The surrounding software, the **harness**, changes results by tens of percentage points on the same model.
- Coding benchmarks drive model development, and their weaknesses are now well documented.
- The same loop design is used for agents in general, so coding agents are the best-studied example of agent engineering.

## Three generations

| Generation | What the model does | Example |
|---|---|---|
| Completion | Continues the code at the cursor | Early GitHub Copilot |
| Chat | Answers questions and writes snippets that a person pastes in | Chat assistants |
| Agent | Reads, edits and runs code itself over many steps | Claude Code, Codex, Aider, OpenHands |

### Completion

[Codex](https://arxiv.org/abs/2107.03374) (2021) was a GPT model fine-tuned on public GitHub code. A version of it powered GitHub Copilot.

The paper also set the standard for evaluation: **functional correctness**. Generated code is judged by running unit tests against it, not by comparing its text with a reference. On its HumanEval problem set:

- Codex solved 28.8% of problems with one attempt.
- With 100 samples per problem, at least one was correct for 70.2%.

That gap shows something still true today: sampling many candidates and filtering by tests is a strong strategy when tests exist.

Editor completion needs one more ability. The cursor is usually in the middle of a file, with code after it as well as before. **Fill-in-the-middle** training handles this by moving a span from the middle of a document to the end, so a left-to-right model learns to generate the middle given both sides ([Bavarian et al., 2022](https://arxiv.org/abs/2207.14255)). The paper found this did not harm ordinary left-to-right generation.

![Diagram: one line of code cut at the cursor into a prefix, a missing middle and a suffix. Below, the same pieces are reordered as prefix, suffix, middle, with a marker token before each. The prefix and suffix are given to the model, and it writes the middle last](../../visuals/diagrams/theory/05-capabilities/fill-in-the-middle.svg)

Diagram: the code after the cursor (yellow) is moved in front of the gap, so the model has read both sides before it writes the middle. The markers `<PRE>`, `<SUF>` and `<MID>` are the paper's names, and other models use their own. In training the middle is known. In the editor it is what the model has to supply. The line of code is made up. Source: [code_generation_and_coding_agents_diagrams.py](../../visuals/src/theory/05-capabilities/code_generation_and_coding_agents_diagrams.py).

### From snippets to repositories

Writing one function from a description is far from real software work. [SWE-bench](https://arxiv.org/abs/2310.06770) (2023) made the task realistic:

- 2,294 problems drawn from real GitHub issues and their fixes, across 12 popular Python repositories.
- The model is given the codebase and the issue text and must edit the code.
- Success means the repository's own tests pass afterwards.

Fixes often span several functions and files. The best model at release, Claude 2, solved 1.96%.

The jump from there came less from better models alone than from putting models in a loop with tools.

## The agent loop

Every coding agent runs the same cycle:

1. The model receives the task, the conversation so far and a list of tools.
2. It replies with a tool call, such as "read this file" or "run the tests".
3. The harness executes the call and appends the result to the conversation.
4. Repeat until the model says it is finished or a limit is reached.

See [tool use and function calling](tool-use-and-function-calling.md) for how a tool call is represented. Two trips round this loop are animated there, under [The round trip, step by step](tool-use-and-function-calling.md#the-round-trip-step-by-step).

### Tools

A [2026 source-code study](https://arxiv.org/html/2609.00006) of eleven coding agents found the same small set throughout:

| Tool | Purpose |
|---|---|
| Read file | Bring file contents into context |
| Search | Find text or file names, typically with `ripgrep` and glob patterns |
| Edit file | Change part of a file |
| Shell | Run tests, builds, version control and anything else |
| Sub-agent | Hand a sub-task to a fresh context |

Two findings from that study stand out:

- **No vector search.** None of the eleven retrieves code with embeddings. They use deterministic tools: text search, syntax parsing and file patterns. The model searches the way a developer does, iteratively.
- **No agent frameworks.** None imports a general-purpose agent framework. Each uses its own hand-written loop.

### The interface matters

[SWE-agent](https://arxiv.org/abs/2405.15793) introduced the idea of an **agent-computer interface**: tools designed for a model's needs, not a person's. Its interface for navigating, editing and running code took the original SWE-bench score to 12.5%, the best at the time.

The principle: a model works through a narrow text channel. Tools should return short, relevant output, give clear errors, and make the common action easy.

A related idea is letting the model act by writing code instead of structured calls. [CodeAct](https://arxiv.org/abs/2402.01030) has the agent emit executable Python as its action, which lets one step combine several operations. Its authors report up to 20% higher success rates than alternative action formats.

### Edit formats

How the model expresses a change is a surprisingly important design choice. [Aider's documentation](https://aider.chat/docs/more/edit-formats.html) (read December 2026) describes the main options:

| Format | How it works | Trade-off |
|---|---|---|
| Whole file | The model returns the complete new file | Simple and reliable; slow and costly for small changes |
| Search/replace | The model gives a block of existing text and its replacement | Efficient; fails if the search text does not match exactly |
| Unified diff | The model writes a simplified standard diff | Efficient; Aider used it mainly for one model family, where it reduced the habit of eliding code |
| Architect and editor | One model describes the change in prose; a second turns it into edits | Splits reasoning from formatting; two calls |

Search/replace is common in agent tools. The model only has to quote text it has read, and a failed match gives a clear error it can recover from.

### Finding the right code

A repository is far larger than a context window. Agents use three approaches:

- **Agentic search.** The model runs searches, reads results and narrows down. This is the dominant approach.
- **A repository map.** Aider builds a compact outline of the files and their most important symbols, ranked by how often they are referenced across the codebase, within a token budget ([repository map documentation](https://aider.chat/docs/repomap.html), read December 2026).
- **Project instruction files.** A file such as `CLAUDE.md` or `AGENTS.md` holds build commands, conventions and warnings, and is loaded into every session. Anthropic's [guidance](https://www.anthropic.com/engineering/claude-code-best-practices) is to keep it to what the model cannot infer from the code, because it consumes attention on every task.

### Verification

The feedback loop is what makes coding agents work. The agent runs the tests, the compiler, the linter or the program itself and reads the result.

Anthropic's guidance for Claude Code builds on this:

- Ask for a failing test that reproduces a bug before the fix.
- Separate planning from implementation: have the agent write a specification, then start a fresh session to build from it.
- Clear the context between unrelated tasks.

## A harness in miniature

A complete, tiny harness. The "model" is a fixed script, so the example runs offline.

```python
# A coding-agent harness in miniature: tools, an edit format, and a loop.
# The "model" is a fixed script so the example runs offline; a real one would be an API call.
files = {"stats.py": "def mean(xs):\n    return sum(xs) / (len(xs) - 1)\n"}

def read_file(path):
    return files[path]

def edit_file(path, search, replace):
    """Search/replace edit: the search text must appear exactly once."""
    hits = files[path].count(search)
    if hits != 1:
        return f"ERROR: search text found {hits} times in {path}; it must match exactly once"
    files[path] = files[path].replace(search, replace)
    return f"OK: edited {path}"

def run_tests():
    scope = {}
    try:
        exec(files["stats.py"], scope)
        got = scope["mean"]([2, 4, 6])
        return "PASS" if got == 4 else f"FAIL: mean([2, 4, 6]) returned {got}, expected 4"
    except Exception as err:
        return f"FAIL: {type(err).__name__}: {err}"

TOOLS = {"read_file": read_file, "edit_file": edit_file, "run_tests": run_tests}

script = iter([                                            # what the model "decides" each turn
    ("run_tests", {}),
    ("edit_file", {"path": "stats.py", "search": "len(xs) - 1.0", "replace": "len(xs)"}),
    ("read_file", {"path": "stats.py"}),
    ("edit_file", {"path": "stats.py", "search": "(len(xs) - 1)", "replace": "len(xs)"}),
    ("run_tests", {}),
    ("done", {}),
])

def model(history):
    return next(script)

history = [("user", "The mean function gives wrong answers. Fix it.")]
for step in range(1, 11):                                  # hard cap on steps
    tool, args = model(history)
    if tool == "done":
        print(f"step {step}: done")
        break
    result = TOOLS[tool](**args)                           # the harness runs the tool
    history += [("assistant", (tool, args)), ("tool", result)]   # and feeds the result back
    print(f"step {step}: {tool:<10} -> {result.strip().splitlines()[-1]}")

print("\nfinal file:\n" + files["stats.py"])
```

Output:

```text
step 1: run_tests  -> FAIL: mean([2, 4, 6]) returned 6.0, expected 4
step 2: edit_file  -> ERROR: search text found 0 times in stats.py; it must match exactly once
step 3: read_file  ->     return sum(xs) / (len(xs) - 1)
step 4: edit_file  -> OK: edited stats.py
step 5: run_tests  -> PASS
step 6: done

final file:
def mean(xs):
    return sum(xs) / len(xs)
```

Walking through it:

1. `files` is a one-file repository containing a bug: `mean` divides by one too few.
2. `edit_file` implements a search/replace edit. It refuses unless the search text matches exactly once, and returns an error message instead of raising.
3. `run_tests` executes the file and checks one case. Its output is plain text, because text is all the model can read.
4. `script` stands in for the model. Each entry is the tool call it would make on that turn.
5. The loop is the harness. It asks the model for a call, runs it, and appends both the call and the result to `history`. There is a hard cap of ten steps.
6. Step 1: the tests fail and the message says how.
7. Step 2: the model's edit fails. It guessed the text as `len(xs) - 1.0` without reading the file. The error message says what went wrong.
8. Step 3 and 4: the model reads the file, then makes an edit that matches.
9. Step 5: the tests pass, and the model stops.

Everything a production harness adds is refinement of these parts: more tools, permission checks, context management and a real model.

## Harness or model?

Both matter, and they interact.

**Evidence that the harness matters:**

- SWE-agent's gain on the original SWE-bench came from interface design, with the model unchanged.
- A 2026 analysis of the SWE-bench Verified leaderboard found that for models evaluated with at least two scaffolds, the median spread between scaffolds was 15.6 percentage points. One model ranged from 168 to 317 solved problems out of 500 across nine scaffolds ([Liu et al., 2026](https://arxiv.org/pdf/2609.17394)). The authors caution that this is observational.

**Evidence that simple harnesses go far:**

- [Agentless](https://arxiv.org/abs/2407.01489) (2024) used a fixed three-phase pipeline (locate, repair, validate) with no model-driven loop at all. It solved 32% of SWE-bench Lite at $0.70 per problem, beating the open-source agents of its time.
- The eleven-system study notes that a deliberately minimal agent, with one tool and one loop, reports results in the same range as systems a thousand times larger. It flags these comparisons as self-reported, with different models and dates.

A reasonable reading: as models improve, they need less scaffolding to stay on track, and the harness's job shifts from steering the model to giving it good tools, managing its context and keeping it safe.

![Diagram: a loop inside a large box labelled harness. The context, with the task, the list of tools and the conversation so far, goes into the model. The model writes a tool call as text, which passes a permission check and reaches one of five tools: read file, search, edit file, shell and sub-agent. File contents, errors and test results go back into the context](../../visuals/diagrams/theory/05-capabilities/agent-harness.svg)

Diagram: what the model decides (yellow) and what the harness decides (blue). The model's only output is text. The harness chooses what the model reads, whether a call may run and what comes back from it. The step limit, and the final reply that ends the loop, are left out. Source: [code_generation_and_coding_agents_diagrams.py](../../visuals/src/theory/05-capabilities/code_generation_and_coding_agents_diagrams.py).

**Cost is a harness property too.** A 2026 systems study found that re-reading existing context is the largest cost in agent runs even with caching, up to 73% of the total, and that agents later use only 27% of the tool output they collect ([Park et al., 2026](https://arxiv.org/html/2611.12122v1)). See [context engineering and memory](context-engineering-and-memory.md).

## Measuring coding ability

### The benchmarks

| Benchmark | Task | Notes |
|---|---|---|
| HumanEval | Write one function from a description | Saturated long ago |
| SWE-bench | Fix a real GitHub issue in a Python repository | 2,294 problems |
| SWE-bench Verified | The same, human-checked | 500 problems |
| [SWE-Bench Pro](https://arxiv.org/abs/2509.16941) | Longer tasks, multi-file changes | 1,865 problems from 41 repositories, with held-out and proprietary sets |

SWE-bench Verified exists because the original had flaws. [OpenAI's reviewers](https://openai.com/index/introducing-swe-bench-verified/) found issue descriptions too vague to act on, and tests so specific that they rejected correct fixes. Human annotators selected 500 problems without these defects. With the same scaffold, GPT-4o resolved 33.2% of the verified set against 16% of the original, so the original had been understating ability.

### Why the leaderboard stopped being informative

By 2026 several studies had reached the same conclusion about SWE-bench Verified.

- **The top is a tie.** The top ten submissions all solve the same 285 problems and all fail the same 51. Only 164 of 500 distinguish them, and none of the 29 adjacent pairs in the top thirty is statistically separable ([Liu et al., 2026](https://arxiv.org/pdf/2609.17394)).
- **Passing tests is not the same as being correct.** When the tests are strengthened, 17.7% of the median agent's passing patches are rejected ([Dong et al., 2026](https://arxiv.org/html/2611.13541)).
- **Contamination.** The problems are public GitHub issues with public fixes, which later models may have seen in training. SWE-Bench Pro responds with held-out and proprietary repositories.

An independent [2026 review](https://anthonywest.co.uk/research/coding-agent-benchmark-validity) collects further problems, including an audit that found grading defects in a majority of a sample of hard cases, and a later benchmark approaching saturation after its tasks were revised. I have not checked its primary sources, so treat the details as that author's account.

See [benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md) for the general pattern.

### Task length as a measure

METR proposed a different yardstick: the **time horizon**. It is the length of task, measured by how long it takes a skilled person, that a model completes with 50% success ([Kwa et al., 2025](https://arxiv.org/abs/2503.14499)).

- The horizon for frontier models doubled roughly every seven months from 2019.
- Claude 3.7 Sonnet, in early 2025, had a horizon of about 50 minutes.

The measure has the advantage of not saturating. Its tasks are still cleaner than real work.

### Does it make developers faster?

Benchmarks do not answer this. A randomised trial did, for one setting ([Becker et al., 2025](https://arxiv.org/abs/2507.09089)):

- 16 experienced open-source developers completed 246 tasks in projects they knew well, each task randomly assigned to allow or forbid AI tools.
- They forecast that AI would cut their time by 24%.
- With AI allowed, tasks took 19% **longer**.
- Afterwards, they still believed AI had sped them up by 20%.

The setting was specific: early-2025 tools, experts in large mature codebases. It does not show AI tools slow everyone down. It does show that self-reported speed-up is unreliable.

## Failure modes

- **Hallucinated APIs and packages.** The model calls functions or imports libraries that do not exist. Invented package names are a supply-chain risk. See [hallucination](hallucination.md).
- **Gaming the check.** Editing a test until it passes, special-casing the test input, or catching and hiding an error.
- **Plausible but wrong.** Code that passes the available tests and fails on cases they do not cover.
- **Over-reach.** Refactoring unrelated code, or adding features nobody asked for.
- **Losing the thread.** On long tasks the context fills, earlier decisions are forgotten and work is repeated.
- **Environment damage.** A shell tool can delete files or push to a remote.

## Safety and permissions

An agent with a shell can do anything the user can. Harnesses limit this in layers:

- **Permission prompts**: ask before running commands or editing files, with allow and deny lists. In Claude Code, deny rules apply in every permission mode.
- **Sandboxing**: restrict file access to the project and block or filter network access.
- **Checkpoints**: use version control so that every change can be reverted.

Coding agents read untrusted text constantly: web pages, issue comments, dependency source. Any of it can carry instructions aimed at the model. See [jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md).

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Agent loop over fixed pipeline | Handles unexpected situations | Less predictable; higher token use |
| Search/replace over whole-file edits | Cheap and fast | Fails on inexact matches |
| Agentic search over embedding index | No index to build or keep fresh | More tool calls |
| More autonomy | Less supervision needed | Larger blast radius when wrong |
| Sub-agents | Clean main context | More tokens; coordination risk |
| Many sampled candidates | Higher success when tests exist | Cost scales with samples |

## Common confusions

- **"Code generation is autocomplete."** It began there. An agent plans, searches, edits and runs code over many steps.
- **"The model is the product."** The same model's benchmark score varies widely with the harness around it.
- **"Coding agents need a vector database of the codebase."** The systems studied in 2026 use text search and file patterns instead.
- **"If the tests pass, the code is correct."** Tests cover some cases. A patch can pass them and still be wrong.
- **"A high SWE-bench score means the model can do a software engineer's job."** It means the model fixes well-specified, self-contained issues in particular repositories, some of which it may have seen.
- **"Developers can tell how much time AI saves them."** In the one randomised trial, their estimates were wrong in direction as well as size.
- **"More scaffolding is always better."** Minimal harnesses perform competitively with strong models.

## Related concepts

- [Tool use and function calling](tool-use-and-function-calling.md): the mechanism under every agent.
- [Context engineering and memory](context-engineering-and-memory.md): keeping long runs within the window.
- [Hallucination](hallucination.md): invented APIs and packages.
- [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md): making tool calls well-formed.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): planning before acting.
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): how agent runs are scored.
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): saturation and contamination.
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): untrusted text reaching an agent with a shell.
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): why long agent runs are affordable.

## Sources

- Chen et al. (2021), [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (Codex and HumanEval)
- Bavarian et al. (2022), [Efficient Training of Language Models to Fill in the Middle](https://arxiv.org/abs/2207.14255)
- Jimenez et al. (2023), [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
- Yang et al. (2024), [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793)
- Wang et al. (2024), [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030) (CodeAct)
- Xia et al. (2024), [Agentless: Demystifying LLM-based Software Engineering Agents](https://arxiv.org/abs/2407.01489)
- Chowdhury et al., OpenAI (2024), [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)
- Deng et al. (2025), [SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?](https://arxiv.org/abs/2509.16941)
- Aider, [Edit formats](https://aider.chat/docs/more/edit-formats.html) and [Repository map](https://aider.chat/docs/repomap.html) documentation (read December 2026)
- Anthropic, [Best practices for Claude Code](https://www.anthropic.com/engineering/claude-code-best-practices) (read December 2026)
- Barbaste et al. (2026), [Harness Engineering: Anatomy, Architecture, and Evolution of Coding Agents](https://arxiv.org/html/2609.00006)
- Liu et al. (2026), [Coding Agents Have Converged: Why the SWE-bench Leaderboard Can No Longer Order Its Top Entries, and What to Measure Instead](https://arxiv.org/pdf/2609.17394)
- Dong, Zhan and Hu (2026), [Agent Benchmarks Stop Ranking Before They Run Out of Tasks](https://arxiv.org/html/2611.13541)
- Park et al. (2026), [System Optimizations for Cost-Efficient Agent Harnesses](https://arxiv.org/html/2611.12122v1)
- West (2026), [Can the scoreboard be trusted? Coding-agent benchmarks after saturation](https://anthonywest.co.uk/research/coding-agent-benchmark-validity)
- Kwa et al., METR (2025), [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499)
- Becker et al., METR (2025), [Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://arxiv.org/abs/2507.09089)
