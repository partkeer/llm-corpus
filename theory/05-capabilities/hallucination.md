# Hallucination

## In one sentence

A hallucination is output that reads as fluent and confident but is false or unsupported, and it arises because a language model is trained to produce plausible text and is usually rewarded for guessing instead of saying it does not know.

## Why it matters

- It is the main obstacle to trusting model output in law, medicine, research and code.
- A hallucination looks exactly like a correct answer. Fluency gives no warning.
- Retrieval and web search reduce it but do not remove it.
- Part of the cause is statistical and part is a matter of incentives, and the two call for different fixes.
- Measured rates vary from under 2% to over 60% depending on the task, so a single "hallucination rate" for a model is meaningless without the task.

## What counts as a hallucination

The term covers several different failures. A [widely cited survey](https://arxiv.org/abs/2311.05232) splits them in two.

**Factuality hallucinations** conflict with the real world.

| Type | Meaning | Example |
|---|---|---|
| Factual contradiction | A claim about real things that is wrong | Giving the wrong year for a real event |
| Factual fabrication | A claim that cannot be verified at all | Citing a paper that does not exist |

**Faithfulness hallucinations** conflict with what the model was given.

| Type | Meaning | Example |
|---|---|---|
| Instruction inconsistency | The output departs from the request | Asked to translate, the model answers the question instead |
| Context inconsistency | The output contradicts supplied material | A summary states something the document does not say |
| Logical inconsistency | The output contradicts itself | A worked calculation whose steps do not match its result |

The distinction matters in practice. A summary can be faithful to a document that is itself wrong, and a true statement can be unfaithful to the document the model was told to use.

Things that are not hallucinations in this sense: an outdated answer that was true at training time, a reasonable answer to an ambiguous question, and deliberate fiction.

## Why models hallucinate

### 1. The training objective rewards plausibility

A model is trained to predict the next token of real text. See [the language-modelling objective](../01-foundations/language-modelling-objective.md). That objective has no term for truth. Text that is statistically typical scores well, whether or not it is correct.

For patterns, such as spelling and grammar, typical and correct coincide. For **arbitrary facts**, such as a person's birthday, they do not: nothing about the pattern of language tells you the date.

### 2. Rare facts cannot be learned from one example

[Kalai and Vempala](https://arxiv.org/abs/2311.14648) made this precise.

- Consider facts whose truth cannot be worked out from other training data.
- A model that is well calibrated as a predictor must sometimes generate false ones.
- The rate is close to the fraction of facts that appear **exactly once** in the training data. This is the Good-Turing estimate, an old statistical tool for guessing how much unseen material remains.
- There is no statistical reason, by this analysis, for a model to hallucinate facts that appear more than once.

The intuition: the number of things seen once is a good guide to the number of things not seen at all. A model that fits its training data well will spread probability onto plausible-looking unseen facts, and most of those are false.

### 3. Generating is harder than checking

A follow-up paper ([Kalai et al., 2025](https://arxiv.org/abs/2509.04664)) reframes generation as classification. Imagine the easier task of judging whether a given statement is valid. The paper shows the generative error rate is at least roughly twice the error rate on that judging task. If a model cannot reliably tell true from false statements of some kind, it will produce false ones.

### 4. Evaluation rewards guessing

The same paper argues this is why hallucination persists after post-training.

- Most benchmarks score an answer right or wrong, with nothing for "I don't know".
- Under that scoring, guessing always beats abstaining. A guessed birthday has a 1 in 365 chance of a point. Abstaining has none.
- Models are tuned to do well on such benchmarks, so they are tuned to guess.

OpenAI's accompanying [article](https://openai.com/index/why-language-models-hallucinate/) gives an example on one factual benchmark:

| Model | Abstained | Correct | Wrong |
|---|---|---|---|
| gpt-5-thinking-mini | 52% | 22% | 26% |
| o4-mini | 1% | 24% | 75% |

The second model has slightly higher accuracy and nearly three times the error rate. An accuracy-only leaderboard ranks it first.

### 5. Other contributors

The survey lists more causes:

- **Data**: misinformation in the training data, and knowledge that stops at the training cut-off.
- **Training**: exposure bias, meaning the model trains on real text but at inference continues from its own output, so an early error is built upon. See [the autoregressive generation loop](../04-generation/autoregressive-generation-loop.md).
- **Inference**: sampling randomness. A higher temperature flattens the distribution and picks unlikely tokens more often. See [decoding and sampling](../04-generation/decoding-and-sampling.md).

A separate cause is **snowballing**. Once a model has committed to an early mistake, it goes on to make further mistakes it would not otherwise make, in order to stay consistent. Asked separately, the same models could identify most of those mistakes as wrong: 67% for ChatGPT and 87% for GPT-4 in [one study](https://arxiv.org/abs/2305.13534).

## What happens inside the model

Interpretability work has found a concrete mechanism in at least some models.

Anthropic's [tracing study](https://www.anthropic.com/research/tracing-thoughts-language-model) of a Claude model reports:

1. The default behaviour is to decline. A circuit signalling "insufficient information" is on unless something turns it off.
2. When the model recognises an entity, such as a famous athlete, a "known entity" feature activates and suppresses that default.
3. For an unknown name, the default stays on and the model says it does not know.
4. A hallucination is a **misfire**: the name is familiar enough to trigger "known entity", but the model has no actual facts. The refusal is suppressed and a plausible answer is produced.
5. Switching these features on or off artificially makes the model hallucinate about an unknown person on demand.

![Diagram: the same circuit in three rows. For an unknown name, the known entity feature is off, the default refusal stays on and the model says it does not know. For a known name, the feature switches the refusal off and stored facts give the right answer. For a familiar name, the feature also switches the refusal off, but there are no facts and the answer is made up](../../visuals/diagrams/theory/05-capabilities/known-entity-switch.svg)

Diagram: the same circuit in three cases. Lines that end in a bar switch off what they point at. In the last row the off-switch fires (yellow) although there are no facts. Nothing feeds the output box, yet the model still has to write something. The circuit is simplified: the real one has many features, and they are more or less active, not just on or off. Source: [hallucination_diagrams.py](../../visuals/src/theory/05-capabilities/hallucination_diagrams.py).

Independent work on open models found the same kind of structure. [Ferrando et al.](https://arxiv.org/abs/2411.14257) used [sparse autoencoders](../06-interpretability/superposition-and-sparse-autoencoders.md) to find directions that encode whether the model recognises an entity. Steering along them made the model refuse questions about entities it knew, or invent attributes for ones it did not.

The practical reading: models carry an internal signal of "do I know this", it is imperfect, and hallucination is what happens when familiarity is mistaken for knowledge.

## Two of these ideas in code

Part 1 checks the Good-Turing claim. Part 2 shows how a scoring rule decides whether guessing pays.

```python
import numpy as np
rng = np.random.default_rng(0)

# Part 1: facts seen once in training predict how much the model cannot know.
# 50,000 "arbitrary facts" (think birthdays) with long-tailed popularity.
n_facts, n_train = 50_000, 60_000
popularity = 1 / np.arange(1, n_facts + 1)
popularity /= popularity.sum()
train = rng.choice(n_facts, size=n_train, p=popularity)
counts = np.bincount(train, minlength=n_facts)
singleton_rate = (counts == 1).sum() / n_train          # Good-Turing estimate
test = rng.choice(n_facts, size=200_000, p=popularity)
unseen_rate = (counts[test] == 0).mean()                # questions about facts never seen
print(f"facts seen exactly once / training size : {singleton_rate:.3f}")
print(f"test questions about never-seen facts   : {unseen_rate:.3f}")

# Part 2: what a scoring rule rewards.
# The model has a confidence for each of 10,000 questions, and it is calibrated:
# a 70%-confident answer is right 70% of the time.
conf = rng.beta(0.6, 0.6, size=10_000)
right = rng.random(10_000) < conf

def grade(threshold, wrong_penalty):
    answer = conf >= threshold                          # abstain below the threshold
    score = (right & answer).sum() - wrong_penalty * (~right & answer).sum()
    return answer.mean(), (right & answer).mean(), (~right & answer).mean(), score / len(conf)

print(f"\n{'answer if confidence >=':<24} {'answered':>9} {'correct':>8} {'wrong':>7}"
      f" {'score (wrong = 0)':>18} {'score (wrong = -3)':>19}")
for threshold in [0.0, 0.25, 0.5, 0.75, 0.9]:
    answered, correct, wrong, binary = grade(threshold, 0)
    penalised = grade(threshold, 3)[3]
    print(f"{threshold:<24.2f} {answered:>9.1%} {correct:>8.1%} {wrong:>7.1%} {binary:>18.3f} {penalised:>19.3f}")
```

Output:

```text
facts seen exactly once / training size : 0.156
test questions about never-seen facts   : 0.154

answer if confidence >=   answered  correct   wrong  score (wrong = 0)  score (wrong = -3)
0.00                        100.0%    49.8%   50.2%              0.498              -1.009
0.25                         68.0%    47.0%   21.1%              0.470              -0.162
0.50                         49.8%    40.2%    9.7%              0.402               0.112
0.75                         31.4%    28.7%    2.7%              0.287               0.206
0.90                         17.5%    17.0%    0.5%              0.170               0.155
```

Walking through it:

1. Part 1 creates 50,000 arbitrary facts with long-tailed popularity: a few are mentioned often, most rarely. The training set is 60,000 draws.
2. `singleton_rate` counts facts seen exactly once and divides by the training size. It gives 0.156.
3. `unseen_rate` asks 200,000 new questions from the same distribution and measures how many concern facts never seen in training. It gives 0.154.
4. The two agree. The share of once-seen facts predicts how often the model will face something it has no way of knowing, which is where a calibrated model must either abstain or invent.
5. Part 2 gives a model a confidence for each of 10,000 questions and makes it calibrated: answers held with 70% confidence are right 70% of the time.
6. `grade` applies a policy, answer only above a confidence threshold, and scores it two ways.
7. With no penalty for wrong answers, the best policy is the first row: answer everything. That scores 0.498 with half of all answers wrong.
8. With a penalty of 3 points per wrong answer, answering everything scores below zero, and the best policy is to answer only above 75% confidence. The wrong-answer rate falls from 50.2% to 2.7%.
9. The threshold of 0.75 is not a coincidence. A penalty of $t/(1-t)$ makes answering worthwhile only when confidence exceeds $t$, and $0.75/0.25 = 3$. This is the scoring rule Kalai and colleagues propose stating openly in benchmark instructions.

![Diagram: average score against the confidence required before answering. When wrong answers cost nothing the score falls steadily from 0.498 at 0%. When they cost 3 points it rises from -1.009 at 0% to a peak of 0.206 at 75%, then falls](../../visuals/diagrams/theory/05-capabilities/guess-or-abstain.svg)

Diagram: part 2 of the code as two curves, with the best policy on each marked (yellow). The same simulated model does best by always answering under one rule, and by answering less than a third of the time under the other. The dots are the five rows of the output. The lines between them use the same data, with the threshold moved in steps of 1%. Source: [hallucination_diagrams.py](../../visuals/src/theory/05-capabilities/hallucination_diagrams.py).

This is a toy: real models are not perfectly calibrated, and their confidence is not directly visible. See [logprobs, calibration and uncertainty](../04-generation/logprobs-calibration-and-uncertainty.md).

## Measuring it

There is no single measure. Each benchmark tests one kind of hallucination.

| Benchmark | What it tests | How it scores |
|---|---|---|
| [SimpleQA](https://arxiv.org/abs/2411.04368) | Short factual questions from memory | Correct, incorrect or not attempted |
| [FActScore](https://arxiv.org/abs/2305.14251) | Long-form text such as biographies | Splits text into atomic facts; share supported by a reference |
| [Vectara leaderboard](https://github.com/vectara/hallucination-leaderboard) | Faithfulness of summaries to a supplied document | A classifier model judges consistency |
| [HalluHard](https://arxiv.org/html/2602.01031) | Multi-turn questions in law, research, medicine and coding | A judge reads the cited sources and checks each claim |

Some reference points, each tied to its task:

- **Closed-book short facts.** SimpleQA has 4,326 questions collected adversarially against GPT-4. At release, GPT-4o answered 38.2% correctly and 60.8% incorrectly, attempting nearly everything. Claude 3.5 Sonnet declined 35.0% and was wrong on 36.1%. Models' stated confidence tracked accuracy but was consistently too high.
- **Long-form biographies.** ChatGPT scored 58% on FActScore in 2023: about four in ten atomic facts unsupported.
- **Summarising a supplied document.** On the Vectara leaderboard as updated on 30 November 2026, the best model has a 1.8% rate. Current flagship models sit higher: 6.5% to 12.1% for the GPT-6, GPT-5.5, Claude Opus 5.5 and Gemini 4 entries I checked. The leaderboard measures consistency with the source, not overall accuracy.
- **Hard multi-turn questions with citations.** On HalluHard, the strongest configuration tested, Claude Opus 4.5 with web search, still hallucinated in about 30% of cases, and about 60% without search. Rates rose in later turns as earlier errors were built upon.
- **People questions.** OpenAI's [system card](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf) for o3 reported a hallucination rate of 0.33 on its PersonQA test against 0.16 for the earlier o1, with higher accuracy too (0.59 against 0.47). The card's explanation is that o3 makes more claims overall, so more right and more wrong ones.

That last point is general: a model can raise accuracy and hallucination together by attempting more. Always look at both numbers.

### Hallucination in code

Code has its own variety: **package hallucination**, recommending a library that does not exist.

- A 2024 study found at least 5.2% of recommended packages were hallucinated for commercial models and 21.7% for open-source ones, with over 205,000 distinct invented names ([Spracklen et al.](https://arxiv.org/abs/2406.10279)).
- A 2026 re-run on five newer models found 4.62% to 6.10%. The gap between models has closed, but the rate has not gone to zero ([Churilov, 2026](https://arxiv.org/pdf/2605.17062v1)). The author notes the prompts may have leaked into newer training data, which would flatter the result.
- The risk is concrete. An attacker can register a commonly invented name and fill it with malicious code. The 2026 study found 127 names invented by all five models.

## Detecting it

| Method | Idea | Needs |
|---|---|---|
| Token probabilities | Low probability on key tokens suggests a guess | Access to logprobs |
| Self-consistency ([SelfCheckGPT](https://arxiv.org/abs/2303.08896)) | Sample several answers. Known facts recur; invented ones diverge | Several model calls |
| Semantic entropy | Group sampled answers by meaning and measure the spread | Several calls plus a meaning comparison |
| Claim checking | Split into atomic claims and verify each against a source | A trusted source and a checker |
| Internal probes | Read the "do I know this" signal from activations | Access to the model's internals |

Consistency-based methods catch guesses, where the model is unsure. They miss confident errors, where the model gives the same wrong answer every time.

## Reducing it

1. **Ground the answer in sources.** [Retrieval-augmented generation](retrieval-augmented-generation.md) supplies the facts, so the model does not need to recall them. This helps most with rare facts, the ones the statistical argument says cannot be learned.
2. **Require citations, and check them.** Some APIs return citations as verified pointers into the supplied documents, so a quote cannot be invented ([Anthropic citations documentation](https://platform.claude.com/docs/en/build-with-claude/citations), read December 2026). That guarantees the quote exists, not that it supports the claim.
3. **Allow and reward abstention.** Tell the model that "I don't know" is acceptable, and score it that way.
4. **Verify in a second pass.** [Chain-of-Verification](https://arxiv.org/abs/2309.11495) drafts an answer, writes checking questions, answers them independently of the draft, and then revises.
5. **Use tools for what tools do well.** Arithmetic, dates, lookups and running code. See [tool use and function calling](tool-use-and-function-calling.md).
6. **Lower the temperature** for factual tasks.
7. **Change the decoding.** Research methods such as [DoLa](https://arxiv.org/abs/2309.03883) contrast early and late layers' predictions to favour factual tokens.

### Why retrieval is not a cure

- **The model may not use the source faithfully.** A preregistered study of commercial legal research tools built on retrieval found each hallucinated between 17% and 33% of the time, better than a general chatbot but far from zero ([Magesh et al., 2024](https://arxiv.org/abs/2405.20362)).
- **The source may be wrong.** In [ClashEval](https://arxiv.org/abs/2404.10198), models adopted incorrect retrieved content over their own correct knowledge more than 60% of the time.
- **Retrieval may miss.** If the right passage is not found, the model falls back on memory, often without saying so.

## Can it be eliminated?

Two claims are often set against each other. They are compatible.

- **For a model that must always answer, no.** Some questions concern facts the model cannot know, and a forced answer to those will sometimes be false.
- **For a model that may abstain, in principle yes.** OpenAI's article states that hallucinations are not inevitable, because a model can decline when unsure.

The price is coverage. In the simulation above, cutting wrong answers from 50% to under 3% meant answering fewer than a third of the questions. How much abstention users will accept is a product decision, not a technical one.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Abstain more | Fewer false statements | Fewer answers; lower headline accuracy |
| Retrieval grounding | Rare and recent facts covered | New failure modes: bad sources, missed passages |
| Verification pass | Catches some errors | More calls and latency; shares the model's blind spots |
| Lower temperature | Fewer random slips | No help with confident errors |
| Strict citation requirements | Claims become checkable | Longer output; a real citation can still fail to support the claim |

## Common confusions

- **"Hallucinations are bugs that a better model will fix."** Part of the cause is statistical and applies to any model trained this way. Better models hallucinate less on common facts and still guess on rare ones unless trained to abstain.
- **"The model is lying."** Lying implies knowing the truth. A hallucinating model is usually producing its best guess without a signal that it is a guess.
- **"A confident tone means a reliable answer."** Tone is a property of the text, not of the model's certainty.
- **"Web search solves it."** Search reduces it. Benchmarks with search enabled still show substantial rates.
- **"A lower hallucination rate means a more accurate model."** A model can lower the rate by declining more, or raise both rate and accuracy by attempting more.
- **"A hallucination rate is a property of a model."** It is a property of a model on a task, under a scoring rule.
- **"If the citation is real, the claim is supported."** The source may exist and say something else.

## Related concepts

- [Logprobs, calibration and uncertainty](../04-generation/logprobs-calibration-and-uncertainty.md): measuring how sure a model is.
- [The language-modelling objective](../01-foundations/language-modelling-objective.md): why training rewards plausibility.
- [Retrieval-augmented generation](retrieval-augmented-generation.md): the main mitigation and its limits.
- [Context engineering and memory](context-engineering-and-memory.md): errors written to memory persist.
- [Superposition and sparse autoencoders](../06-interpretability/superposition-and-sparse-autoencoders.md): the tool used to find "known entity" features.
- [Attribution graphs](../06-interpretability/attribution-graphs.md): the method behind the tracing study.
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): how scoring rules shape behaviour.
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): faithfulness metrics.
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): deception as a separate problem from honest error.

## Sources

- Huang et al. (2023), [A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions](https://arxiv.org/abs/2311.05232)
- Kalai and Vempala (2023), [Calibrated Language Models Must Hallucinate](https://arxiv.org/abs/2311.14648)
- Kalai, Nachum, Vempala and Zhang (2025), [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664), and the accompanying [OpenAI article](https://openai.com/index/why-language-models-hallucinate/)
- Anthropic (2025), [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model)
- Ferrando et al. (2024), [Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models](https://arxiv.org/abs/2411.14257)
- Zhang et al. (2023), [How Language Model Hallucinations Can Snowball](https://arxiv.org/abs/2305.13534)
- Wei et al. (2024), [Measuring short-form factuality in large language models](https://arxiv.org/abs/2411.04368) (SimpleQA)
- Min et al. (2023), [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251)
- Vectara, [Hallucination Leaderboard](https://github.com/vectara/hallucination-leaderboard) (as updated 30 November 2026)
- Fan et al. (2026), [HalluHard: A Hard Multi-Turn Hallucination Benchmark](https://arxiv.org/html/2602.01031)
- OpenAI (2025), [o3 and o4-mini System Card](https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf)
- Spracklen et al. (2024), [We Have a Package for You! A Comprehensive Analysis of Package Hallucinations by Code Generating LLMs](https://arxiv.org/abs/2406.10279)
- Churilov (2026), [The Range Shrinks, the Threat Remains: Re-evaluating LLM Package Hallucinations on the 2026 Frontier-Model Cohort](https://arxiv.org/pdf/2605.17062v1)
- Manakul, Liusie and Gales (2023), [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://arxiv.org/abs/2303.08896)
- Farquhar et al. (2024), [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0)
- Dhuliawala et al. (2023), [Chain-of-Verification Reduces Hallucination in Large Language Models](https://arxiv.org/abs/2309.11495)
- Chuang et al. (2023), [DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/abs/2309.03883)
- Magesh et al. (2024), [Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools](https://arxiv.org/abs/2405.20362)
- Wu, Wu and Zou (2024), [ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence](https://arxiv.org/abs/2404.10198)
- Anthropic, [Citations documentation](https://platform.claude.com/docs/en/build-with-claude/citations) (read December 2026)
