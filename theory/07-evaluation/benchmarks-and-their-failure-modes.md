# Benchmarks and their failure modes

## In one sentence

A benchmark is a fixed set of tasks with a scoring rule, used to compare models with one number, and that number goes wrong in a handful of predictable ways: the test leaks into training, every model hits the ceiling, the answer key is wrong, the setup is fragile, the sample is too small, or the test never measured the intended skill.

## Why it matters

- Benchmark scores are how model releases are announced, how research claims are checked, and how many teams pick a model.
- A score is an experiment with a result, not a property of a model. It depends on the questions, the prompt, the scoring code and luck.
- Each failure mode below has caused a widely used benchmark to mislead or be retired. Knowing them turns a leaderboard from a ranking to trust into evidence to weigh.
- The same failure modes apply to private evaluations built inside a company, usually with less scrutiny.

## Where this note fits

- [Intrinsic metrics](intrinsic-metrics.md) covers scores computed from the model's probabilities on plain text.
- This note covers **extrinsic** tests with a fixed answer key or automatic checker.
- [Human and model-graded evaluation](human-and-model-graded-evaluation.md) covers what to do when there is no answer key.
- [Evaluating RAG and agents](evaluating-rag-and-agents.md) covers systems that retrieve, call tools and take many steps.

## What a benchmark is made of

| Part | What it is | What can vary |
|---|---|---|
| Dataset | The questions or tasks, usually with reference answers | Size, source, difficulty, how old it is, whether it is public |
| Prompt and harness | The exact text sent to the model, any examples, and the code around it | Wording, format, number of examples, tools allowed, token limits |
| Scoring rule | How an output becomes a number | Exact match, multiple choice, unit tests, a programmatic check |
| Aggregation | How question scores become one score | Plain average, average of per-task averages, per-category breakdown |

All four are part of the measurement. Two labs can report different numbers for the same model on the "same" benchmark because they differ on the second or third row.

### Common scoring rules

| Rule | How it works | Weak point |
|---|---|---|
| Multiple choice | The model picks a letter, or each option is scored by its probability | Sensitive to option order and to how the answer is extracted |
| Exact match | The output must equal the reference after light clean-up | Punishes correct answers phrased differently |
| Functional correctness | Generated code is run against unit tests | Tests can be too weak or too narrow |
| Programmatic check | A script verifies the final answer or final state | Only as good as the script |

[HumanEval (Chen et al., 2021)](https://arxiv.org/abs/2107.03374) introduced functional correctness to code generation. It also showed how much the protocol matters: their model solved 28.8% of problems with one attempt and 70.2% when 100 samples per problem were allowed.

## A short tour of well-known benchmarks

| Benchmark | Year | What it tests | Size and detail |
|---|---|---|---|
| [GLUE](https://arxiv.org/abs/1804.07461) | 2018 | Sentence-level language understanding | A collection of existing tasks, one aggregate score |
| [SuperGLUE](https://arxiv.org/abs/1905.00537) | 2019 | Harder language understanding | Built because GLUE left "limited headroom" |
| [MMLU](https://arxiv.org/abs/2009.03300) | 2020 | Multiple-choice knowledge | 57 subjects from elementary mathematics to law |
| [HumanEval](https://arxiv.org/abs/2107.03374) | 2021 | Writing Python functions | Scored with unit tests |
| [GSM8K](https://arxiv.org/abs/2110.14168) | 2021 | School maths word problems | 8.5K problems |
| [BIG-bench](https://arxiv.org/abs/2206.04615) | 2022 | A very broad mix | 204 tasks from 442 authors |
| [HELM](https://arxiv.org/abs/2211.09110) | 2022 | Many scenarios, many metrics | 7 metrics, including calibration and toxicity, on 16 core scenarios |
| [SWE-bench](https://arxiv.org/abs/2310.06770) | 2023 | Fixing real GitHub issues | 2,294 problems from 12 Python repositories |
| [GPQA](https://arxiv.org/abs/2311.12022) | 2023 | Graduate-level science | 448 questions; domain experts reach 65% |
| [FrontierMath](https://arxiv.org/abs/2411.04872) | 2024 | Research-level mathematics | Hundreds of new, unpublished problems |
| [Humanity's Last Exam](https://arxiv.org/abs/2501.14249v1) | 2025 | Expert questions across many subjects | 3,000 questions in the first preprint |

Read down the table and a pattern appears: each new benchmark was built because models had outgrown the previous one. That is the first failure mode.

## Failure mode 1: saturation

A benchmark is **saturated** when the best models all score near the ceiling, so it can no longer tell them apart.

- SuperGLUE was introduced one year after GLUE because performance on GLUE had "recently surpassed the level of non-expert humans".
- Humanity's Last Exam was motivated the same way in 2025: models "now achieve over 90% accuracy on popular benchmarks like MMLU, limiting informed measurement of state-of-the-art LLM capabilities".
- When MMLU was published in 2020, the largest GPT-3 model beat random guessing by "almost 20 percentage points on average". Going from there to saturation took under five years.
- [BenchLeader's saturation tracker](https://www.benchleader.com/stats/benchmark-saturation), which calls a benchmark saturated when the fifth-best model scores 90% or more, counted 44 saturated and 49 near-saturated out of 371 on 28 December 2026.

Saturation interacts with the next two failure modes. Near the ceiling, the remaining errors are mostly not about ability. They are bad questions, bad answer keys and noise. The worked example below shows the effect.

## Failure mode 2: contamination

**Contamination** means the test questions, or close copies of them, were in the model's training data. [Sainz et al. (2023)](https://arxiv.org/abs/2310.18018) put the consequence simply: it "causes an overestimation of the performance of a contaminated model".

### How it happens

- **Pretraining data.** Benchmarks are published on the web, and web text is what models are trained on. See [the pretraining data pipeline](../03-training/pretraining-data-pipeline.md).
- **Fine-tuning and synthetic data.** [Yang et al. (2023)](https://arxiv.org/abs/2311.04850) found contamination in synthetic data generated by other models, a route nobody intended.
- **Near-copies.** The same paper showed that paraphrased or translated test items slip past filters based on matching strings, and that a 13B model trained on such variants could reach scores "on par with GPT-4".
- **Indirect pressure.** Even without seeing the test, developers tune prompts, data and methods against public scores. The questions do not leak, but decisions do.

### Evidence that it changes scores

| Study | Method | Finding |
|---|---|---|
| [Yang et al. (2023)](https://arxiv.org/abs/2311.04850) | Search training sets for rephrased test items | 8 to 18% of HumanEval overlapped with two public pretraining sets |
| [Zhang et al. (2024)](https://arxiv.org/abs/2405.00332) | Write 1,000 new problems matching GSM8K in style and difficulty | Accuracy drops of up to 8%; frontier models showed "minimal signs of overfitting" |
| [Mirzadeh et al. (2024)](https://arxiv.org/abs/2410.05229) | Regenerate GSM8K questions from templates with new numbers | Performance of all models declined when only the numbers changed |
| [OpenAI (2026)](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) | Ask models to reproduce reference solutions | Every frontier model tested could reproduce some original bug fixes or problem details |
| [Qin et al. (2026)](https://arxiv.org/abs/2611.21315) | Prompt base models to continue a list of benchmark examples | Some wrote out other test questions with their answers; for one model, 96% of HumanEval problems leaked |

Two of these deserve a closer look.

**GSM1k** is the cleanest design: a fresh test nobody could have trained on, matched to the old one. The result is mixed in an instructive way. Some model families were clearly overfitted, but the authors also report that "all models broadly demonstrate generalization to novel math problems". Contamination inflated scores; it did not manufacture the skill.

**SWE-bench Verified** is the best-documented retirement. OpenAI helped create it in 2024 and stopped reporting it in February 2026, writing that improvements "increasingly reflect how much the model was exposed to the benchmark at training time".

### Detecting it

- **Completion tests.** [Golchin and Surdeanu (2023)](https://arxiv.org/abs/2308.08493) prompt a model with a dataset's name and the start of a test item, and flag the item if the model completes it nearly word for word.
- **Probability tests.** [Min-K% Prob (Shi et al., 2023)](https://arxiv.org/abs/2310.16789) looks for the absence of surprising tokens. See [intrinsic metrics](intrinsic-metrics.md).
- **Fresh matched tests.** Compare scores on old and newly written questions, as GSM1k did.
- **Leak-adjusted scores.** Qin et al. propose recomputing a score "with every leaked example marked wrong" and reporting both.

None of these can prove a model is clean. A model can have learnt from a question without being able to recite it.

### Defences

| Defence | Idea | Cost |
|---|---|---|
| Private test set | Keep the questions unpublished, as FrontierMath does | Others cannot inspect or reproduce it; trust moves to the holder |
| Live benchmark | Keep adding questions newer than any model's training data | Scores from different months are not comparable |
| Templated variants | Regenerate numbers and names for each run | Only works for tasks with a formula behind them |
| Hygiene | Do not post test data in plain text | Relies on everyone co-operating |

- [LiveBench (White et al., 2024)](https://arxiv.org/abs/2406.19314) draws questions from recent competitions, papers and news, and updates monthly.
- [LiveCodeBench (Jain et al., 2024)](https://arxiv.org/abs/2403.07974) collects new programming-contest problems over time from three competition platforms. Because problems are dated, a model can be scored on those published after its training cut-off.
- [Jacovi et al. (2023)](https://arxiv.org/abs/2305.10160) suggest encrypting public test data, demanding training-exclusion controls from API providers, and avoiding data that appears online next to its solution.

## Failure mode 3: wrong answer keys and broken tasks

Benchmarks are written by people, quickly, and often never audited.

- **MMLU.** [Gema et al. (2024)](https://arxiv.org/abs/2406.04127) re-annotated 5,700 questions by hand. They estimate that 6.49% of MMLU questions contain errors, and found errors in 57% of the Virology questions they analysed.
- **SWE-bench.** When [OpenAI had 93 developers review](https://openai.com/index/introducing-swe-bench-verified/) 1,699 samples, 38.3% were flagged for underspecified problem statements and 61.1% for unit tests that could unfairly reject valid solutions. Only 500 screened tasks were kept.
- **SWE-bench Verified.** Even that screened subset had problems. In OpenAI's 2026 audit of 138 tasks that a strong model did not solve consistently, 59.4% "contained material issues in test design and/or problem description".

Errors matter most at the top. A benchmark with 6% wrong keys has a practical ceiling near 94%, and two excellent models that differ only on the broken questions are being ranked by noise.

![Diagram: Four pairs of models on a scale from 60% to 100%, each with its true and its measured accuracy. The true gaps are 12.1, 6.5, 2.2 and 0.6 points and the measured gaps 11.3, 6.0, 2.0 and 0.5. True accuracies approach 100%, but measured ones stop short of a ceiling at 95%.](../../visuals/diagrams/theory/07-evaluation/wrong-keys-ceiling.svg)

Diagram: four pairs of simulated models, from weak to strong, on a benchmark where 5% of the answer keys are wrong. A perfect model would score only 95% (yellow). Each true gap shrinks as well, so most of the squeezing is saturation and not the fault of the keys. The numbers come from the worked example below, and the true gaps are my subtraction. Source: [benchmarks_and_their_failure_modes_diagrams.py](../../visuals/src/theory/07-evaluation/benchmarks_and_their_failure_modes_diagrams.py).

## Failure mode 4: sensitivity to setup

Small, meaning-preserving changes to how a question is asked can move scores a long way.

| Study | Change | Effect |
|---|---|---|
| [Sclar et al. (2023)](https://arxiv.org/abs/2310.11324) | Prompt formatting, such as separators and spacing | Differences of "up to 76 accuracy points" for one model in few-shot settings |
| [Alzahrani et al. (2024)](https://arxiv.org/abs/2402.01781) | Order of answer options; how the answer is read off | Rankings changed by "up to 8 positions" |
| [Mizrahi et al. (2023)](https://arxiv.org/abs/2401.00595) | Different wordings of the instruction, over 6.5M instances | Results from a single prompt were brittle |
| [Mirzadeh et al. (2024)](https://arxiv.org/abs/2410.05229) | Add one irrelevant clause to a maths problem | Drops of "up to 65%" |

Sclar et al. add a detail that matters for comparisons: which format works best "only weakly correlates between models". A format chosen while developing one model quietly favours it.

The remedies are unglamorous.

- Report a range over several prompts, not a single number.
- Fix and publish the full harness: prompts, extraction code, sampling settings.
- Treat a score from a different harness as a different measurement.

For agents, the harness includes the tools and scaffolding, and matters even more. See [evaluating RAG and agents](evaluating-rag-and-agents.md).

## Failure mode 5: too few questions

A benchmark score is an average over a sample of questions, so it has sampling error like any poll.

![Diagram: The score of one model with its 95% interval, for four benchmark sizes, against a true accuracy of 71.3%. With 100 questions the interval runs from 63.2% to 80.8%, with 500 from 70.6% to 78.2%, with 2,000 from 69.2% to 73.2% and with 10,000 from 70.9% to 72.7%.](../../visuals/diagrams/theory/07-evaluation/score-intervals.svg)

Diagram: one simulated model, tested once at each size. The dot is its score and the bar is the 95% interval. With 100 questions the bar (yellow) reaches from the low sixties to the low eighties, so a lead of a few points means little. A hundred times as many questions make it about ten times narrower. The numbers come from the worked example below, and the widths are my subtraction. Source: [benchmarks_and_their_failure_modes_diagrams.py](../../visuals/src/theory/07-evaluation/benchmarks_and_their_failure_modes_diagrams.py).

[Miller (2024)](https://arxiv.org/abs/2411.00640) argues that evaluations "are experiments" and should be analysed as such. The [accompanying summary](https://www.anthropic.com/research/statistical-approach-to-model-evals) makes five recommendations.

1. **Report a standard error.** Treat the questions as a sample from a larger pool of possible questions. The 95% interval is the score plus or minus 1.96 standard errors.
2. **Cluster when questions are related.** Several questions about one passage carry less information than the same number about different passages. The summary reports clustered errors "over three times as large" as naive ones on popular evaluations.
3. **Reduce noise within a question.** If the model's answers vary from run to run, ask several times and average.
4. **Compare models question by question.** Both models face the same questions, so analyse the per-question differences. This removes the variation due to question difficulty.
5. **Plan the sample size.** Work out beforehand how many questions are needed to detect the difference you care about.

On the fourth point, the summary notes that frontier models' question scores are correlated "between 0.3 and 0.7", meaning they tend to get the same questions right and wrong. That correlation is what makes paired comparison more sensitive.

Few benchmarks do this. [Reuel et al. (2024)](https://arxiv.org/abs/2411.12990) assessed 24 benchmarks against 46 best practices and found that most "do not report statistical significance of their results".

Size is not everything, though. [Polo et al. (2024)](https://arxiv.org/abs/2402.14992) showed that 100 carefully chosen MMLU questions were enough to estimate a model's score on all 14K. What matters is how informative the questions are, not only how many there are.

## Failure mode 6: measuring the wrong thing

**Construct validity** asks whether a test measures the ability its name claims. A model can score well on "reasoning" questions by recalling similar ones, and a "safety" benchmark can measure refusal of certain keywords.

- [Raji et al. (2021)](https://arxiv.org/abs/2111.15366) criticised the habit of treating a few famous benchmarks as measures of "general" progress.
- [Bean et al. (2025)](https://arxiv.org/abs/2511.04703) had 29 experts review 445 LLM benchmarks and found recurring patterns "which undermine the validity of the resulting claims". They give eight recommendations for benchmark builders.
- [Chollet (2019)](https://arxiv.org/abs/1911.01547) argued that skill at a task is not intelligence, because unlimited training data lets developers "buy" skill. His ARC benchmark was built to test learning new tasks from a few examples instead.

A related idea is **Goodhart's law**, usually [quoted](https://en.wikipedia.org/wiki/Goodhart%27s_law) as "When a measure becomes a target, it ceases to be a good measure". Once a benchmark decides headlines and funding, effort flows to the benchmark and not only to the ability behind it.

### Does benchmark progress mean anything, then?

Two findings give a more balanced picture.

- [Recht et al. (2019)](https://arxiv.org/abs/1902.10811) built new test sets for ImageNet a decade into its use. Accuracy dropped by 11 to 14%, but the ranking of models held: gains on the old test "translate to larger gains on the new test sets". Heavy reuse had not, in that case, produced illusory progress.
- [Kwa et al. (2025)](https://arxiv.org/abs/2503.14499) tried to give scores a real-world unit. They timed human experts on tasks, then asked how long a task a model can complete half the time. Frontier models in early 2025 had a horizon of about 50 minutes, doubling roughly every seven months since 2019.

My reading: rankings are more robust than absolute numbers, and broad trends across many benchmarks are more robust than any single one.

## A worked example

The script simulates a benchmark to show four of the failure modes with numbers. It needs only NumPy.

- Each question has a difficulty; each model has an ability. The chance of a correct answer rises smoothly with ability minus difficulty.
- Model A has ability 0.8, model B 1.0, so B really is a little better.
- Because the truth is known, the script can show how often the benchmark gets it right.

```python
import numpy as np

rng = np.random.default_rng(0)

def p_correct(ability, difficulty):
    """Chance that a model of given ability answers a question of given difficulty."""
    return 1 / (1 + np.exp(-1.7 * (ability - difficulty)))

def run(ability, difficulty):
    """One evaluation run: a 0/1 result for every question."""
    return (rng.random(difficulty.shape) < p_correct(ability, difficulty)).astype(float)

# ---- 1. How precise is one score? -------------------------------------------------
print("1. one model (true accuracy on this kind of question: "
      f"{p_correct(0.8, rng.normal(size=200_000)).mean():.1%})")
print("   questions   score    standard error   95% interval")
for n in (100, 500, 2000, 10000):
    x = run(0.8, rng.normal(size=n))
    sem = x.std(ddof=1) / np.sqrt(n)
    print(f"   {n:>9}   {x.mean():.1%}   {sem:>13.1%}    {x.mean() - 1.96 * sem:.1%} to {x.mean() + 1.96 * sem:.1%}")

# ---- 2. Is model B really better than model A? -----------------------------------
gap = (p_correct(1.0, rng.normal(size=200_000)) - p_correct(0.8, rng.normal(size=200_000))).mean()
print(f"\n2. model B is truly better than A by {100 * gap:.1f} points")
print("   questions   chance of detecting it:  unpaired test   paired test")
for n in (200, 1000, 5000):
    hits_unpaired = hits_paired = 0
    for _ in range(400):
        d = rng.normal(size=n)
        a, b = run(0.8, d), run(1.0, d)                     # both models answer the same questions
        diff = b.mean() - a.mean()
        se_unpaired = np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
        se_paired = (b - a).std(ddof=1) / np.sqrt(n)        # works on per-question differences
        hits_unpaired += diff / se_unpaired > 1.96
        hits_paired += diff / se_paired > 1.96
    print(f"   {n:>9}   {hits_unpaired / 400:>36.0%}   {hits_paired / 400:>11.0%}")

# ---- 3. Contamination --------------------------------------------------------------
print("\n3. model C has A's ability but saw some public test questions in training")
n = 5000
public, fresh = rng.normal(size=n), rng.normal(size=n)
b_public, b_fresh = run(1.0, public).mean(), run(1.0, fresh).mean()
print(f"   model B (clean):      public {b_public:.1%}   fresh {b_fresh:.1%}")
for leaked_share in (0.0, 0.1, 0.3):
    leaked = rng.random(n) < leaked_share
    c = run(0.8, public)
    c[leaked] = rng.random(leaked.sum()) < 0.98            # leaked questions are recalled, not solved
    c_fresh = run(0.8, fresh).mean()
    adjusted = np.where(leaked, 0, c).mean()               # leaked questions marked wrong
    print(f"   model C, {leaked_share:>4.0%} leaked: public {c.mean():.1%}   fresh {c_fresh:.1%}"
          f"   drop {100 * (c.mean() - c_fresh):+.1f}   leak-adjusted {adjusted:.1%}"
          f"   {'ranks above B on public' if c.mean() > b_public else 'ranks below B'}")

# ---- 4. Saturation and wrong answer keys ----------------------------------------
print("\n4. the same benchmark with 5% of answer keys wrong (1000 questions, 4 options)")
print("   abilities      true accuracies    measured accuracies   measured gap   gap / standard error")
n = 1000
for low, high in ((0.5, 1.0), (1.5, 2.0), (2.5, 3.0), (3.5, 4.0)):
    gaps, ratios, truth, measured = [], [], [], []
    for _ in range(300):
        d = rng.normal(size=n)
        bad_key = rng.random(n) < 0.05
        scores = []
        for ability in (low, high):
            right = run(ability, d)
            lucky = rng.random(n) < 1 / 3                  # a wrong answer that happens to match the wrong key
            scores.append(np.where(bad_key, (1 - right) * lucky, right))
        delta = scores[1] - scores[0]
        gaps.append(delta.mean()); ratios.append(delta.mean() / (delta.std(ddof=1) / np.sqrt(n)))
        truth.append([p_correct(low, d).mean(), p_correct(high, d).mean()])
        measured.append([scores[0].mean(), scores[1].mean()])
    t, m = np.mean(truth, axis=0), np.mean(measured, axis=0)
    print(f"   {low} vs {high}     {t[0]:.1%} vs {t[1]:.1%}     {m[0]:.1%} vs {m[1]:.1%}"
          f"   {np.mean(gaps):>11.1%}   {np.mean(ratios):>12.1f}")
```

Output:

```
1. one model (true accuracy on this kind of question: 71.3%)
   questions   score    standard error   95% interval
         100   72.0%            4.5%    63.2% to 80.8%
         500   74.4%            2.0%    70.6% to 78.2%
        2000   71.2%            1.0%    69.2% to 73.2%
       10000   71.8%            0.4%    70.9% to 72.7%

2. model B is truly better than A by 4.6 points
   questions   chance of detecting it:  unpaired test   paired test
         200                                    12%           22%
        1000                                    67%           78%
        5000                                   100%          100%

3. model C has A's ability but saw some public test questions in training
   model B (clean):      public 76.4%   fresh 76.1%
   model C,   0% leaked: public 71.5%   fresh 71.9%   drop -0.4   leak-adjusted 71.5%   ranks below B
   model C,  10% leaked: public 74.5%   fresh 71.6%   drop +2.9   leak-adjusted 64.1%   ranks below B
   model C,  30% leaked: public 78.8%   fresh 72.6%   drop +6.2   leak-adjusted 50.5%   ranks above B on public

4. the same benchmark with 5% of answer keys wrong (1000 questions, 4 options)
   abilities      true accuracies    measured accuracies   measured gap   gap / standard error
   0.5 vs 1.0     63.8% vs 75.9%     61.2% vs 72.5%         11.3%            6.7
   1.5 vs 2.0     85.3% vs 91.8%     81.3% vs 87.2%          6.0%            4.9
   2.5 vs 3.0     95.7% vs 97.9%     90.9% vs 92.9%          2.0%            2.8
   3.5 vs 4.0     99.0% vs 99.6%     94.1% vs 94.6%          0.5%            1.4
```

Walking through it:

1. **`p_correct` and `run`** define the simulated world. `run` returns a 1 or 0 for every question, which is all a real benchmark ever sees.
2. **Block 1** scores model A on benchmarks of different sizes. With 100 questions the 95% interval is about 18 points wide; with 10,000 it is under 2. A claim such as "72% against 74%" on a small benchmark is inside the noise.
3. **Block 2** asks how often a benchmark detects that B is better. It repeats the whole experiment 400 times at each size. With 200 questions the ordinary (unpaired) test detects the real 4.6-point gap about one time in eight.
4. **The paired column** applies Miller's fourth recommendation. It uses the same data and is right more often (22% against 12% at 200 questions), because subtracting scores question by question cancels the difficulty they share.
5. **Block 3** gives model C the weaker model's ability plus recall of some test questions. With 30% leaked, C scores 78.8% on the public test and overtakes the cleaner, better model B.
6. **The fresh column** is the GSM1k-style check. C falls by about 6 points on new questions of the same kind, while B does not move. The small differences in the 0% row are ordinary sampling noise.
7. **The leak-adjusted column** marks every leaked question wrong, as Qin et al. propose. It is deliberately harsh: C would have solved many of those questions honestly, so the adjusted score is a lower bound, not an estimate of ability.
8. **Block 4** makes 5% of answer keys wrong. As both models improve, their true accuracies approach 100% but their measured scores stall near 94 to 95%.
9. **The last column** is the measured gap divided by its standard error. Around 2 or more counts as a detectable difference. It falls from 6.7 to 1.4: the benchmark can no longer separate two strong models.

## Reading a benchmark number

A short list of questions to ask of any reported score.

| Question | Why |
|---|---|
| How many questions, and is there an error bar? | A 1-point lead on 500 questions means little |
| When was the benchmark published, relative to the model's training data? | Older public tests are more likely to have leaked |
| Is the test set public? | Public sets leak; private sets cannot be checked |
| What harness and prompt were used, and who ran it? | Self-reported scores use the developer's best setup |
| How close to the ceiling are the top models? | Near the ceiling, differences reflect bad questions and noise |
| Has the benchmark been audited for errors? | Unaudited keys cap the meaningful score |
| Does the task resemble what I will use the model for? | A benchmark is evidence about its own tasks first |

## What good benchmark design looks like

- **A defined target.** State what ability is being measured and why these tasks measure it. This is the construct-validity concern of Bean et al.
- **Checked answers.** Expert review of questions and keys, as in GPQA and SWE-bench Verified.
- **Automatic, unambiguous scoring.** Humanity's Last Exam requires each question to have a solution that is "unambiguous and easily verifiable".
- **Protection from leakage.** Private or regularly refreshed questions.
- **More than accuracy.** [HELM (Liang et al., 2022)](https://arxiv.org/abs/2211.09110) reports calibration, robustness, fairness, bias, toxicity and efficiency next to accuracy.
- **Statistics.** Error bars, paired comparisons, and enough questions for the differences that matter.
- **A plan for the end.** [Dynabench (Kiela et al., 2021)](https://arxiv.org/abs/2104.14337) proposed benchmarks that keep changing, with people writing new examples that current models get wrong.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Public test set | Anyone can inspect, reproduce and audit | Leaks into training data |
| Private test set | Resistant to contamination | Must trust the holder; hard to audit |
| Live, refreshed questions | Stays ahead of training cut-offs | Scores are not comparable over time |
| Multiple choice | Cheap, automatic, large | Sensitive to format; guessing floor; tests recognition more than generation |
| Unit tests or programmatic checks | Objective scoring of open-ended work | Tests can be too narrow or too weak |
| One headline number | Easy to compare and report | Hides category differences and uncertainty |
| Many questions | Small error bars | Cost; diminishing returns if questions are redundant |
| Very hard questions | Headroom for years | Few people can check the answers |

## Common confusions

- **"A higher score means a better model."** Only if the difference exceeds the noise, the harness matched, and neither model had seen the test.
- **"Contamination means the model memorised the answers."** It ranges from word-for-word recall to having seen similar problems. Both inflate scores; only the first is easy to detect.
- **"A contaminated model has no real ability."** GSM1k showed real generalisation alongside inflated scores.
- **"100% is the ceiling."** The practical ceiling is 100% minus the share of broken questions.
- **"Saturated means solved."** It means this test has stopped discriminating. The underlying ability may still be far from human level on harder cases.
- **"Private benchmarks are immune."** Repeated submissions leak information about a hidden test, and whoever holds the questions has to be trusted.
- **"The benchmark name tells you what it measures."** The tasks tell you. The name is a claim.
- **"Benchmarks are useless."** Rankings are fairly stable across reasonable variations, and trends across many benchmarks are informative. Single numbers taken alone are what mislead.

## Related concepts

- [Intrinsic metrics](intrinsic-metrics.md): perplexity and bits per byte, and probability-based contamination tests.
- [Human and model-graded evaluation](human-and-model-graded-evaluation.md): scoring open-ended outputs when there is no answer key.
- [Evaluating RAG and agents](evaluating-rag-and-agents.md): benchmarks for multi-step systems, where the harness is part of what is tested.
- [The pretraining data pipeline](../03-training/pretraining-data-pipeline.md): where benchmark text enters training data, and deduplication.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): why prompt format changes results.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): why scores depend on how much thinking a model is allowed.
- [Scaling laws](../03-training/scaling-laws.md): the loss-based view of progress that benchmarks complement.
- [Memorisation and privacy](../08-safety/memorisation-and-privacy.md): membership inference, the test behind contamination checks
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): sandbagging and evaluation awareness, where the model changes the measurement

## Sources

- [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461) (Wang et al., 2018)
- [SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems](https://arxiv.org/abs/1905.00537) (Wang et al., 2019)
- [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300) (Hendrycks et al., 2020)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (Chen et al., 2021)
- [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (Cobbe et al., 2021)
- [Beyond the Imitation Game: Quantifying and extrapolating the capabilities of language models](https://arxiv.org/abs/2206.04615) (Srivastava et al., 2022)
- [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) (Liang et al., 2022)
- [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) (Jimenez et al., 2023)
- [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022) (Rein et al., 2023)
- [FrontierMath: A Benchmark for Evaluating Advanced Mathematical Reasoning in AI](https://arxiv.org/abs/2411.04872) (Glazer et al., 2024)
- [Humanity's Last Exam](https://arxiv.org/abs/2501.14249v1) (Phan et al., 2025)
- [Which AI benchmarks are saturated?](https://www.benchleader.com/stats/benchmark-saturation) (BenchLeader, data as of 28 December 2026)
- [NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark](https://arxiv.org/abs/2310.18018) (Sainz et al., 2023)
- [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850) (Yang et al., 2023)
- [A Careful Examination of Large Language Model Performance on Grade School Arithmetic](https://arxiv.org/abs/2405.00332) (Zhang et al., 2024)
- [GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models](https://arxiv.org/abs/2410.05229) (Mirzadeh et al., 2024)
- [Why SWE-bench Verified no longer measures frontier coding capabilities](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) (OpenAI, 2026)
- [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) (OpenAI, 2024)
- [Benchleaking Is Accelerating](https://arxiv.org/abs/2611.21315) (Qin et al., 2026)
- [Time Travel in LLMs: Tracing Data Contamination in Large Language Models](https://arxiv.org/abs/2308.08493) (Golchin and Surdeanu, 2023)
- [Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789) (Shi et al., 2023)
- [LiveBench: A Challenging, Contamination-Limited LLM Benchmark](https://arxiv.org/abs/2406.19314) (White et al., 2024)
- [LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code](https://arxiv.org/abs/2403.07974) (Jain et al., 2024)
- [Stop Uploading Test Data in Plain Text](https://arxiv.org/abs/2305.10160) (Jacovi et al., 2023)
- [Are We Done with MMLU?](https://arxiv.org/abs/2406.04127) (Gema et al., 2024)
- [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324) (Sclar et al., 2023)
- [When Benchmarks are Targets: Revealing the Sensitivity of Large Language Model Leaderboards](https://arxiv.org/abs/2402.01781) (Alzahrani et al., 2024)
- [State of What Art? A Call for Multi-Prompt LLM Evaluation](https://arxiv.org/abs/2401.00595) (Mizrahi et al., 2023)
- [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) (Miller, 2024)
- [A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals) (Anthropic, 2024)
- [BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices](https://arxiv.org/abs/2411.12990) (Reuel et al., 2024)
- [tinyBenchmarks: evaluating LLMs with fewer examples](https://arxiv.org/abs/2402.14992) (Polo et al., 2024)
- [AI and the Everything in the Whole Wide World Benchmark](https://arxiv.org/abs/2111.15366) (Raji et al., 2021)
- [Measuring what Matters: Construct Validity in Large Language Model Benchmarks](https://arxiv.org/abs/2511.04703) (Bean et al., 2025)
- [On the Measure of Intelligence](https://arxiv.org/abs/1911.01547) (Chollet, 2019)
- [Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law) (Wikipedia)
- [Do ImageNet Classifiers Generalize to ImageNet?](https://arxiv.org/abs/1902.10811) (Recht et al., 2019)
- [Measuring AI Ability to Complete Long Software Tasks](https://arxiv.org/abs/2503.14499) (Kwa et al., 2025)
- [Dynabench: Rethinking Benchmarking in NLP](https://arxiv.org/abs/2104.14337) (Kiela et al., 2021)
