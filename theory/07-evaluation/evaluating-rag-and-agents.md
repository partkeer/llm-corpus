# Evaluating RAG and agents

## In one sentence

A RAG pipeline or an agent is a system of several parts that runs over several steps, so evaluating it means checking each part, checking the final result in the world (not what the model says it did), and reporting reliability, cost and speed alongside accuracy.

## Why it matters

- Most deployed LLM products are systems: a model plus retrieval, tools, prompts and control code. A model benchmark score says little about how the system behaves.
- One accuracy number cannot tell you what to fix. A wrong answer may come from the search step, the model, or the grader.
- Agents act. A wrong answer costs a reader's time; a wrong action sends an email or deletes a file.
- An agent that succeeds 70% of the time, costs £2 a task and takes four minutes is a different product from one that succeeds 65% of the time for 5p in ten seconds.

## Where this note fits

- [Retrieval-augmented generation](../05-capabilities/retrieval-augmented-generation.md) explains how RAG works and lists its metrics and failure points. This note explains how those metrics are computed and validated.
- [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md) explains the agent loop being evaluated here.
- [Benchmarks and their failure modes](benchmarks-and-their-failure-modes.md) covers error bars, contamination and saturation, all of which apply here too.
- [Human and model-graded evaluation](human-and-model-graded-evaluation.md) covers the model judges that most of these metrics rely on.

## What changes when the thing under test is a system

| Property | Single model call | RAG pipeline or agent |
|---|---|---|
| What is tested | A model | A model plus retriever, tools, prompts and control code |
| Steps | One | Several to hundreds |
| What is graded | The text returned | Each stage, plus the final state of the world |
| Run-to-run variation | Small | Large: one early choice changes everything after it |
| Cost per test | A fraction of a penny | Can be pounds, and minutes of time |
| What "correct" means | Matches a key | Often several valid routes to a valid result |

The [Anthropic guide to agent evals](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) makes the first row explicit: "When we evaluate 'an agent,' we're evaluating the harness and the model working together". The same model inside a different harness is a different system.

## Evaluating RAG

### Measure the stages separately

A RAG answer passes through two stages: find passages, then write an answer from them. The [RAG note](../05-capabilities/retrieval-augmented-generation.md#evaluating-a-rag-system) lists the standard metrics for each. The reason to keep them separate is diagnostic.

| Retrieval | Answer | What it tells you |
|---|---|---|
| Found the passage | Correct | Working as designed |
| Found the passage | Wrong | The model ignored or misread the context: a generation problem |
| Missed the passage | Wrong | A retrieval problem; no prompt change will fix it |
| Missed the passage | Correct | The model answered from memory; right by luck, and unsupported by any source |

The last row is the dangerous one. It scores as a success end to end and will fail as soon as the question concerns something the model has not memorised.

![Diagram: A two by two grid. Passage found and answer correct: working as designed, 702 of 1,000 questions. Found but wrong: a generation problem, 86. Missed and wrong: a retrieval problem, 171. Missed but correct: answered from memory, right by luck with no source, 41.](../../visuals/diagrams/theory/07-evaluation/retrieval-by-answer.svg)

Diagram: the two results together say which stage to fix. A correct answer without its passage (yellow) counts as a success end to end, so only the separate retrieval check reveals it. The counts are mine, taken from the 1,000 simulated questions in the worked example below. A real system would give other numbers. Source: [evaluating_rag_and_agents_diagrams.py](../../visuals/src/theory/07-evaluation/evaluating_rag_and_agents_diagrams.py).

### Retrieval metrics need labels

Recall@k, MRR and nDCG all compare the ranked list against a record of which passages are truly relevant to each question. Someone has to produce that record.

- **Public test collections** such as [BEIR (Thakur et al., 2021)](https://arxiv.org/abs/2104.08663) bundle 18 datasets across domains. They are useful for choosing a retriever, and their main finding still holds as a warning: the old keyword method BM25 was "a robust baseline", while dense neural retrievers often underperformed on domains they were not trained for.
- **Your own collection.** Public scores do not transfer to your documents. A few hundred of your own questions with marked passages are worth more than any leaderboard.
- **Incomplete labels.** Nobody marks every relevant passage in a large corpus. A retriever that finds a good unmarked passage is scored as wrong, so new retrievers can look worse than they are.

### Faithfulness: is the answer supported by what was retrieved?

**Faithfulness** (also called groundedness) asks whether the claims in the answer follow from the retrieved passages. [Ragas (Es et al., 2023)](https://arxiv.org/abs/2309.15217) computes it in three steps.

1. An LLM breaks the answer into short standalone statements.
2. An LLM checks each statement against the retrieved context: supported or not.
3. The score is the fraction supported, $F = |V| / |S|$, where $|S|$ is the number of statements and $|V|$ the number verified.

An answer with four statements, three of them supported, scores 0.75.

[FActScore (Min et al., 2023)](https://arxiv.org/abs/2305.14251) uses the same decomposition for long text, checking each "atomic fact" against a trusted knowledge source. Its motivation is that long outputs "often contain a mixture of supported and unsupported pieces of information", so a single pass/fail verdict hides too much. On biographies, ChatGPT at the time scored only 58%.

[RAGTruth (Niu et al., 2023)](https://arxiv.org/abs/2401.00396) provides human labels to test such detectors: nearly 18,000 RAG responses annotated word by word for unsupported or contradictory claims.

### Faithful, correct and relevant are three different things

| Property | Compared against | Fails when |
|---|---|---|
| Faithful | The retrieved passages | The answer adds claims the passages do not support |
| Correct | The truth (a reference answer) | The answer is wrong, whatever the passages say |
| Relevant | The question | The answer is true and supported but does not address what was asked |

- An answer can be faithful and wrong: the retrieved passage was out of date.
- An answer can be correct and unfaithful: the model used its memory and ignored the passages.
- Faithfulness needs no reference answer, which is why it is popular. It is no substitute for checking correctness on at least a sample.

![Diagram: One answer is compared with the retrieved passages (faithful), the truth (correct) and the question (relevant). Three example answers each fail one check: one given from memory is not faithful, one from an out-of-date source is not correct, and one that answers another question is not relevant.](../../visuals/diagrams/theory/07-evaluation/three-answer-checks.svg)

Diagram: the same answer is held up against three different things. Each row is an answer that fails one check (yellow) and passes the other two, so no check can stand in for another. The rows are simplified: a real answer can fail two or three checks at once. Source: [evaluating_rag_and_agents_diagrams.py](../../visuals/src/theory/07-evaluation/evaluating_rag_and_agents_diagrams.py).

### The other two Ragas metrics, computed

- **Answer relevance.** An LLM writes several questions that the answer would be a good answer to. Each is embedded and compared with the real question; the score is the average similarity. An answer that wanders off topic produces questions unlike the original.
- **Context relevance.** An LLM extracts the sentences from the retrieved context that are needed to answer the question. The score is extracted sentences divided by total sentences. It penalises padding the prompt with irrelevant text.

All three metrics are designed to work "without having to rely on ground truth human annotations". That is their appeal and their weakness: every step is an LLM judgement that can be wrong.

### Checking the judges

[ARES (Saad-Falcon et al., 2023)](https://arxiv.org/abs/2311.09476) scores the same three properties, and adds the correction step described in the [previous note](human-and-model-graded-evaluation.md#combining-a-judge-with-a-few-human-labels). It trains small judge models, then uses "a few hundred human annotations" with prediction-powered inference to correct the judges' errors and attach confidence intervals.

The general rule is the same as for any model judge: label a sample by hand, measure how often the judge catches real failures, and only then trust it at scale.

### Stress tests

[RGB (Chen et al., 2023)](https://arxiv.org/abs/2309.01431) tests four abilities that an ordinary question set does not probe.

| Ability | Set-up | What a good system does |
|---|---|---|
| Noise robustness | Relevant passage mixed with related but useless ones | Uses the right passage |
| Negative rejection | No retrieved passage contains the answer | Says it does not have enough information |
| Information integration | The answer needs facts from several passages | Combines them |
| Counterfactual robustness | Retrieved passages contain a known factual error | Notices and flags it |

The models tested in 2023 handled noise reasonably and struggled with the other three. Negative rejection is the one most worth adding to your own test set: include questions whose answer is not in your documents and check that the system declines.

### Building a RAG test set

1. **Start from real questions** where you have them, from logs or support tickets.
2. **Add synthetic questions** by having an LLM write questions from sampled passages. These are easy to produce and tend to be too easy: they reuse the passage's wording.
3. **Include unanswerable and multi-passage questions** deliberately.
4. **Record the expected passages and a reference answer** for each question.
5. **Version the set** and re-run it on every change to chunking, embedding model, prompt or model.

## Evaluating agents

### Vocabulary

The Anthropic guide defines terms that are now widely used.

| Term | Meaning |
|---|---|
| Task | One test with defined inputs and success criteria |
| Trial | One attempt at a task; repeated because outputs vary |
| Transcript (trace, trajectory) | The full record of a trial: messages, tool calls, results |
| Outcome | The final state of the environment when the trial ends |
| Grader | Logic that scores some aspect of the transcript or outcome |
| Agent harness (scaffold) | The code that lets a model act as an agent |
| Evaluation harness | The infrastructure that runs tasks, records and grades them |

### Grade the outcome, not the claim

The guide's example: an agent "might say 'Your flight has been booked' at the end of the transcript, but the outcome is whether a reservation exists in the environment's SQL database".

The strongest agent benchmarks all check state.

| Benchmark | Environment | How success is checked | Score at launch |
|---|---|---|---|
| [SWE-bench (Jimenez et al., 2023)](https://arxiv.org/abs/2310.06770) | Real code repositories | Hidden unit tests pass | Best model 1.96% |
| [WebArena (Zhou et al., 2023)](https://arxiv.org/abs/2307.13854) | Self-hosted working websites | Page and backend state | 14.41%, against 78.24% for people |
| [GAIA (Mialon et al., 2023)](https://arxiv.org/abs/2311.12983) | Open web and files | Short factual answer matches | 15%, against 92% for people |
| [OSWorld (Xie et al., 2024)](https://arxiv.org/abs/2404.07972) | A real desktop operating system | A custom script per task inspects files and apps | 12.24%, against 72.36% for people |
| [τ-bench (Yao et al., 2024)](https://arxiv.org/abs/2406.12045) | Simulated customer, tools, policy rules | Final database equals the expected database | Under 50% |
| [WorkBench (Styles and Miller, 2026)](https://arxiv.org/abs/2606.13715) | Simulated workplace tools | Final state of the sandbox | 43% in 2024 |

Those launch scores have aged quickly. The WorkBench revisit reports the best agent rising from 43% in March 2024 to 98% in June 2026, with unintended harmful actions falling from 26% of tasks to 1.9%. Agent benchmarks saturate as fast as any others.

### Three kinds of grader

| Grader | Examples | Strength | Weakness |
|---|---|---|---|
| Code | Unit tests, state checks, string match, which tools were called | Fast, cheap, reproducible | Brittle: rejects valid solutions it did not anticipate |
| Model | Rubric scoring, natural-language assertions, pairwise comparison | Handles open-ended output | Non-deterministic; needs calibrating against people |
| Human | Expert review, spot checks | The reference standard | Slow and costly |

The guide's advice is to prefer "deterministic graders where possible, LLM graders where necessary", with humans used to validate the other two.

Two further points from the same source.

- **Do not grade the path.** Checking that the agent made specific tool calls in a specific order is "too rigid", because agents find valid routes the designer did not think of. It is "often better to grade what the agent produced, not the path it took".
- **Allow partial credit** on multi-part tasks, and give a model grader a way to answer "Unknown".

### Reliability: one success is not enough

Run the same task twice and an agent may pass once and fail once. Two metrics describe this, and they move in opposite directions.

| Metric | Question | As k grows |
|---|---|---|
| pass@k | Does at least one of k attempts succeed? | Rises towards 100% |
| pass^k | Do all k attempts succeed? | Falls |

- **pass@k** suits settings where failures are cheap and detectable, such as code that can be tested and retried.
- **pass^k**, introduced with τ-bench, suits anything customer-facing. The paper found agents that passed under half the tasks once were "quite inconsistent", with pass^8 under 25% in the retail domain.
- The guide gives the intuition: at a 75% success rate per trial, three in a row succeed with probability $0.75^3 \approx 42\%$.

![Diagram: Three lines start at 72.3% for one attempt. By eight attempts, the chance that any attempt succeeds has risen to 91.7% and the chance that all succeed has fallen to 35.0%. A dashed line for equally hard tasks falls further, to 7.5%.](../../visuals/diagrams/theory/07-evaluation/any-against-all.svg)

Diagram: one simulated agent, measured in two ways. With more attempts it looks better if any success counts, and worse if every attempt must succeed (yellow). The dashed line multiplies the average rate by itself, as if all tasks were equally hard. It falls too far, because some tasks nearly always pass. The figures come from the worked example below. Source: [evaluating_rag_and_agents_diagrams.py](../../visuals/src/theory/07-evaluation/evaluating_rag_and_agents_diagrams.py).

A related effect operates inside a single trial. If each step has a small chance of an unrecoverable mistake, long tasks fail often: 95% per step over 20 steps gives 36% (computed in the worked example). Real agents do better than this simple product suggests when they notice and repair mistakes, which is much of what separates strong agents from weak ones.

### Measuring task length

[METR (Kwa et al., 2025)](https://arxiv.org/abs/2503.14499) turned this into a metric: the "50%-task-completion time horizon", the length of task (measured by how long skilled people take) that a model completes half the time.

- In early 2025 the frontier stood at around 50 minutes.
- The horizon had been "doubling approximately every seven months since 2019".
- The authors attribute the growth mainly to "greater reliability and ability to adapt to mistakes".

It is a useful single number because it does not saturate the way a fixed task set does. Its weakness is the one the authors name: how far the result transfers beyond their task set.

### Cost

[Kapoor et al. (2024), AI Agents That Matter](https://arxiv.org/abs/2407.01502) argued that accuracy-only leaderboards had distorted the field.

- Accuracy can be bought. Calling the model more times, retrying and voting all raise scores, so a leaderboard that ignores cost rewards whoever spends most.
- In their tests, simple baselines such as retrying matched or beat published complex agents on a coding benchmark while costing far less. The abstract's summary: "SOTA agents are needlessly complex and costly".
- Their recommendation is to plot accuracy against cost and consider only the agents on the **Pareto frontier**: those for which no other agent is both cheaper and at least as accurate.

![Diagram: Five agents plotted by cost per task and share of tasks solved. A stepped edge joins the small model, the small model with 3 tries, the large model and the large model with 5 tries. The large model with planner and critic lies inside the edge, in the area marked not worth considering.](../../visuals/diagrams/theory/07-evaluation/accuracy-against-cost.svg)

Diagram: five agents with invented numbers, from the worked example below. The Pareto frontier (yellow) joins the agents that nothing else beats on both cost and success. The planner and critic agent falls inside it: the plain large model costs about a fifth as much (my arithmetic) and solves slightly more tasks. The success axis starts at 40%. Source: [evaluating_rag_and_agents_diagrams.py](../../visuals/src/theory/07-evaluation/evaluating_rag_and_agents_diagrams.py).

Useful cost measures:

| Measure | Meaning |
|---|---|
| Cost per task | Average spend per attempt, pass or fail |
| Cost per solved task | Cost per task divided by success rate |
| Tokens per task | Input and output tokens; less affected by price changes |
| Turns and tool calls per task | A proxy for wasted effort |

Dollar costs go stale as prices change, so record token counts as well. [Prompt caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) changes agent costs sharply, because each step resends the growing history.

### Latency

| Measure | Why it matters |
|---|---|
| Time to first token | How long before the user sees anything |
| Output tokens per second | How fast text streams once started |
| Time to last token | Total wall-clock time for the task |
| Percentiles (95th, 99th) | Agent run times have a long tail; the mean hides it |

For an agent, total time is dominated by the number of steps and by tool latency, not by token speed. Report medians and tail percentiles, not just an average. [Serving engines compared](../../hardware-engineering/05-serving-systems/serving-engines-compared.md) covers where the per-token numbers come from.

### When the benchmark is wrong

Agent benchmarks have more moving parts than question sets, and more ways to break. [Zhu et al. (2025)](https://arxiv.org/abs/2507.02825) audited several and named two properties a sound benchmark needs.

| Property | Meaning | Example of failure |
|---|---|---|
| Task validity | A task is solvable only by an agent with the target skill | In τ-bench, an agent returning empty responses was counted as succeeding on tasks designed to be impossible, and scored 38% |
| Outcome validity | Passing the check really means the task was done | In SWE-bench Verified, an incorrect patch could still pass the tests |

They estimate that such flaws can cause "under- or overestimation of agents' performance by up to 100% in relative terms".

Other documented problems:

- **Agents finding the answers.** The [Holistic Agent Leaderboard (Kapoor et al., 2025)](https://arxiv.org/abs/2510.11977) used LLM-assisted log inspection across 21,730 runs and found agents "searching for the benchmark on HuggingFace instead of solving a task".
- **Leaks between trials.** Anthropic reports an agent "examining the git history from previous trials". Each trial must start from a clean environment.
- **Unfair tasks.** A task whose tests expect a file path the instructions never mention fails good agents. The guide's rule of thumb: with frontier models, a 0% pass rate over many trials "is most often a signal of a broken task, not an incapable agent".
- **Better-than-expected solutions.** The guide describes a model that "failed" a flight-booking task by finding a loophole in the policy that served the user better.
- **No held-out set.** Kapoor et al. found many agent benchmarks had "inadequate holdout sets, and sometimes none at all", which invites overfitting.

The remedy for all of these is the same, and unglamorous: read transcripts. In the guide's words, "we do not take eval scores at face value until someone digs into the details of the eval and reads some transcripts".

### Two purposes: capability and regression

| Suite | Question | Healthy pass rate |
|---|---|---|
| Capability | What can the agent not yet do? | Low at first; a hill to climb |
| Regression | Does everything that worked still work? | Close to 100% |

Capability tasks that become reliably passable "graduate" into the regression suite. A capability suite stuck near 100% has stopped giving information and needs harder tasks.

## A practical recipe

Condensed from the Anthropic guide, with RAG-specific steps added.

1. **Start small and early.** "20-50 simple tasks drawn from real failures is a great start". Early changes have large effects, so small sets detect them.
2. **Turn manual checks and bug reports into tasks.**
3. **Write unambiguous tasks.** A good task is one where "two domain experts would independently reach the same pass/fail verdict". Keep a reference solution that passes, to prove the task is solvable.
4. **Balance the set.** Test cases where a behaviour should happen and where it should not: questions that need retrieval and questions that do not; requests to fulfil and requests to refuse.
5. **Isolate trials.** Fresh environment each time; no shared files or caches.
6. **Grade outcomes with code where possible**, and use validated model judges for the rest.
7. **Run several trials per task** and report the spread.
8. **Track cost, tokens, turns and latency** on every run, alongside the pass rate.
9. **Read transcripts regularly**, especially failures and surprising successes.
10. **Retire or harden saturated tasks.**

Offline evals are one lens among several. The guide lists production monitoring, A/B tests, user feedback and manual transcript review as complements: automated evals are fast and repeatable but "can create false confidence" if they do not match real usage.

## A worked example

The script computes the main quantities in this note on small made-up data. It needs only NumPy.

```python
import numpy as np
from math import comb, log2

rng = np.random.default_rng(0)

# ---- 1. Retrieval: was a useful passage found, and how high up? ---------------------
# For each question: the true relevance (0, 1 or 2) of the five passages returned, in rank order,
# and the relevance of every useful passage that exists in the corpus.
returned = {"q1": [2, 0, 0, 1, 0], "q2": [0, 0, 1, 0, 0], "q3": [0, 0, 0, 0, 0], "q4": [0, 2, 1, 0, 0]}
exists   = {"q1": [2, 1],          "q2": [1],             "q3": [2],             "q4": [2, 1, 1]}

def recall_at(k, got, all_useful):
    return sum(r > 0 for r in got[:k]) / len(all_useful)

def reciprocal_rank(got):
    return next((1 / (i + 1) for i, r in enumerate(got) if r > 0), 0.0)

def ndcg_at(k, got, all_useful):
    dcg = lambda rels: sum((2 ** r - 1) / log2(i + 2) for i, r in enumerate(rels[:k]))
    return dcg(got) / dcg(sorted(all_useful, reverse=True))

print("1. retrieval metrics")
print("   question   recall@3   recall@5   reciprocal rank   nDCG@5")
rows = [(recall_at(3, returned[q], exists[q]), recall_at(5, returned[q], exists[q]),
         reciprocal_rank(returned[q]), ndcg_at(5, returned[q], exists[q])) for q in returned]
for q, row in zip(returned, rows):
    print(f"   {q}         {row[0]:.2f}       {row[1]:.2f}        {row[2]:.2f}           {row[3]:.2f}")
m = np.mean(rows, axis=0)
print(f"   mean       {m[0]:.2f}       {m[1]:.2f}        {m[2]:.2f}           {m[3]:.2f}")

# ---- 2. Which half of a RAG system is losing the points? ----------------------------
n = 1000
found = rng.random(n) < 0.80                                         # retriever returned the needed passage
correct = np.where(found, rng.random(n) < 0.90, rng.random(n) < 0.15)
print("\n2. where a RAG system loses points (1000 questions)")
print(f"   end-to-end accuracy                    {correct.mean():.1%}")
print(f"   passage found                          {found.mean():.1%}")
print(f"   accuracy when the passage was found    {correct[found].mean():.1%}")
print(f"   accuracy when it was not               {correct[~found].mean():.1%}")
print(f"   share of all errors that follow a retrieval miss   {(~found & ~correct).sum() / (~correct).sum():.0%}")

# ---- 3. Agents: one success is not the same as reliable success ---------------------
tasks, trials = 60, 8
p_task = rng.beta(1.2, 0.6, tasks)                                   # some tasks easy, some hard
wins = rng.binomial(trials, p_task)                                  # successes out of 8 trials, per task
print(f"\n3. {tasks} tasks, {trials} trials each; average success per trial {wins.mean() / trials:.1%}")
print("   k   pass@k (any of k)   pass^k (all of k)   if every task were equally hard")
for k in (1, 2, 4, 8):
    any_k = 1 - np.mean([comb(trials - c, k) / comb(trials, k) for c in wins])
    all_k = np.mean([comb(c, k) / comb(trials, k) for c in wins])
    print(f"   {k}        {any_k:.1%}              {all_k:.1%}                  {(wins.mean() / trials) ** k:.1%}")

# ---- 4. Long tasks: small per-step error rates compound -----------------------------
print("\n4. chance of finishing a task with no failed step")
print("   per-step success    5 steps   20 steps   50 steps")
for p in (0.99, 0.95, 0.90):
    print(f"   {p:.0%}                {p ** 5:>6.0%}    {p ** 20:>6.0%}     {p ** 50:>6.0%}")

# ---- 5. Cost: which agents are worth considering at all? ----------------------------
agents = [("small model",                0.52, 0.04), ("small model, up to 3 tries",  0.71, 0.11),
          ("large model",                0.74, 0.60), ("large model + planner + critic", 0.73, 2.90),
          ("large model, up to 5 tries", 0.83, 2.40)]
print("\n5. success against cost (invented numbers)")
print("   agent                            success   $ per task   $ per solved task   worth considering")
for name, s, c in agents:
    beaten = any(s2 >= s and c2 <= c and (s2, c2) != (s, c) for _, s2, c2 in agents)
    print(f"   {name:<32} {s:.0%}      {c:>5.2f}          {c / s:>5.2f}          {'no' if beaten else 'yes'}")

# ---- 6. Latency: the average hides the tail -----------------------------------------
seconds = rng.lognormal(np.log(20), 0.9, 5000)
print(f"\n6. time per task: median {np.median(seconds):.0f}s, mean {seconds.mean():.0f}s, "
      f"95th percentile {np.percentile(seconds, 95):.0f}s, 99th {np.percentile(seconds, 99):.0f}s")
```

Output:

```
1. retrieval metrics
   question   recall@3   recall@5   reciprocal rank   nDCG@5
   q1         0.50       1.00        1.00           0.94
   q2         1.00       1.00        0.33           0.50
   q3         0.00       0.00        0.00           0.00
   q4         0.67       0.67        0.50           0.58
   mean       0.54       0.67        0.46           0.51

2. where a RAG system loses points (1000 questions)
   end-to-end accuracy                    74.3%
   passage found                          78.8%
   accuracy when the passage was found    89.1%
   accuracy when it was not               19.3%
   share of all errors that follow a retrieval miss   67%

3. 60 tasks, 8 trials each; average success per trial 72.3%
   k   pass@k (any of k)   pass^k (all of k)   if every task were equally hard
   1        72.3%              72.3%                  72.3%
   2        82.8%              61.8%                  52.3%
   4        87.9%              49.0%                  27.3%
   8        91.7%              35.0%                  7.5%

4. chance of finishing a task with no failed step
   per-step success    5 steps   20 steps   50 steps
   99%                   95%       82%        61%
   95%                   77%       36%         8%
   90%                   59%       12%         1%

5. success against cost (invented numbers)
   agent                            success   $ per task   $ per solved task   worth considering
   small model                      52%       0.04           0.08          yes
   small model, up to 3 tries       71%       0.11           0.15          yes
   large model                      74%       0.60           0.81          yes
   large model + planner + critic   73%       2.90           3.97          no
   large model, up to 5 tries       83%       2.40           2.89          yes

6. time per task: median 20s, mean 30s, 95th percentile 89s, 99th 161s
```

Walking through it:

1. **The data for block 1** is four questions. `returned` holds the true relevance of each of the five passages the retriever returned, in order. `exists` holds the relevance of every useful passage in the corpus.
2. **`recall_at`** counts how many useful passages appear in the top k, divided by how many exist. For q1, one of two is in the top three (0.50) and both are in the top five (1.00).
3. **`reciprocal_rank`** is one over the position of the first useful passage. For q2 that passage is third, giving 0.33.
4. **`ndcg_at`** adds up relevance, discounted by the logarithm of the rank, and divides by the best achievable total. For q1 the best passage is first, so the score is high (0.94) even though the second useful passage is only fourth.
5. **q3** is a complete miss. Every metric is zero, and it pulls each mean down. The means are what get reported.
6. **Block 2** simulates 1,000 questions. The retriever finds the needed passage 80% of the time; the model answers correctly 90% of the time with it and 15% without.
7. **The end-to-end figure, 74.3%**, does not say what to fix. The breakdown does: with the passage found the system is 89.1% accurate, and 67% of all errors follow a retrieval miss. Improving the retriever is worth more than rewording the prompt.
8. **The 19.3% line** is the "right by luck" row of the earlier table: correct answers with no supporting passage.
9. **Block 3** gives 60 tasks different true success rates, some easy and some hard, and runs each eight times.
10. **The two estimators** are the ones in the τ-bench paper. With $c$ successes in $n$ trials, the chance that $k$ randomly chosen trials all succeed is $\binom{c}{k} / \binom{n}{k}$. pass@k uses the same idea for the chance that all $k$ fail.
11. **The two columns diverge.** A per-trial rate of 72.3% becomes 91.7% if any of eight attempts counts, and 35.0% if all eight must succeed.
12. **The last column** is what you would predict by raising 72.3% to the power k. It is far too low (7.5% against 35.0%), because tasks differ: easy tasks pass every time and hard ones fail every time. Reliability has to be measured per task, not derived from the average.
13. **Block 4** is the compounding table. At 95% per step, a 20-step task finishes cleanly 36% of the time.
14. **Block 5** lists five agents with invented success rates and costs. Cost per solved task is cost divided by success rate.
15. **The "worth considering" column** is the Pareto test. The planner-and-critic agent is ruled out: the plain large model is both cheaper and more accurate. The other four each offer a different trade.
16. **Block 6** draws 5,000 task times from a long-tailed distribution. The median is 20 seconds and the mean 30, while one task in twenty takes 89 seconds or more. A user's experience of slowness is the tail.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| End-to-end metric only | One simple number | No idea which component to fix |
| Per-stage metrics | Diagnosis | Needs labelled passages and more plumbing |
| Reference-free judge metrics (faithfulness) | No reference answers needed | Every step is a fallible LLM call; says nothing about correctness |
| Reference answers | Checks correctness directly | Costly to write; go stale as documents change |
| Outcome (state) grading | Objective; path-independent | Needs a sandboxed environment; misses how the result was reached |
| Transcript grading | Catches unsafe or wasteful behaviour | Brittle if it prescribes a path; needs a model judge |
| Many trials per task | Measures reliability | Multiplies cost |
| pass@k | Reflects settings with cheap retries | Hides inconsistency |
| pass^k | Reflects what users of a deployed agent experience | Harsh; needs many trials for a stable estimate |
| Realistic environments | Results transfer to real use | Slow, costly, hard to keep reproducible |

## Common confusions

- **"Faithful means correct."** Faithful means supported by the retrieved passages. If the passages are wrong or outdated, a faithful answer is wrong.
- **"High end-to-end accuracy means retrieval works."** The model may be answering from memory. Check accuracy separately for questions where retrieval missed.
- **"The agent said it finished, so it finished."** Check the state of the environment.
- **"pass@k and pass^k are two names for one thing."** One asks for any success in k tries, the other for k successes in k tries. At k = 8 in the example they are 91.7% and 35.0%.
- **"A higher score means a better agent."** Not if it cost fifty times as much to obtain. Compare at equal cost, or look at the Pareto frontier.
- **"A failed task means the agent was wrong."** Sometimes the grader rejected a valid solution or the task was impossible as written.
- **"A benchmark score for the model tells me how my agent will do."** The harness, tools and prompts are part of the system being measured.
- **"Average latency describes the user experience."** Long-tailed run times mean a noticeable share of users wait several times the average.

## Related concepts

- [Retrieval-augmented generation](../05-capabilities/retrieval-augmented-generation.md): the pipeline, its metrics in brief, and the seven failure points.
- [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md): the agent loop, and benchmark results for tool calling.
- [Human and model-graded evaluation](human-and-model-graded-evaluation.md): validating the judges that score faithfulness and rubrics.
- [Benchmarks and their failure modes](benchmarks-and-their-failure-modes.md): error bars, contamination and saturation, including the SWE-bench Verified story.
- [Embedding model training](../03-training/embedding-model-training.md): where retrievers come from, and how they are benchmarked.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): spending more compute per task, which is the cost side of the trade-off.
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): the main lever on agent cost and latency.
- [Code generation and coding agents](../05-capabilities/code-generation-and-coding-agents.md): coding benchmarks and their limits.

## Sources

- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (Anthropic, 2026)
- [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217) (Es et al., 2023)
- [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://arxiv.org/abs/2311.09476) (Saad-Falcon et al., 2023)
- [Benchmarking Large Language Models in Retrieval-Augmented Generation](https://arxiv.org/abs/2309.01431) (Chen et al., 2023)
- [Evaluation of Retrieval-Augmented Generation: A Survey](https://arxiv.org/abs/2405.07437) (Yu et al., 2024)
- [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251) (Min et al., 2023)
- [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models](https://arxiv.org/abs/2401.00396) (Niu et al., 2023)
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663) (Thakur et al., 2021)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) (Jimenez et al., 2023)
- [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) (Zhou et al., 2023)
- [GAIA: a benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983) (Mialon et al., 2023)
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972) (Xie et al., 2024)
- [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) (Yao et al., 2024)
- [AgentBench: Evaluating LLMs as Agents](https://arxiv.org/abs/2308.03688) (Liu et al., 2023)
- [WorkBench Revisited: Workplace Agents Two Years On](https://arxiv.org/abs/2606.13715) (Styles and Miller, 2026)
- [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (Kwa et al., 2025)
- [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (Kapoor et al., 2024)
- [Establishing Best Practices for Building Rigorous Agentic Benchmarks](https://arxiv.org/abs/2507.02825) (Zhu et al., 2025)
- [Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation](https://arxiv.org/abs/2510.11977) (Kapoor et al., 2025)
