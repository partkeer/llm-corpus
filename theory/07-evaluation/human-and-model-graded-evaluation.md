# Human and model-graded evaluation

## In one sentence

When an output has no single right answer (an essay, a summary, a support reply), quality has to be judged by people or by another model, and both kinds of judge are measuring instruments with their own biases and noise that must be checked before their scores are trusted.

## Why it matters

- Most real uses of LLMs produce open-ended text. There is no answer key to compare against.
- Public rankings built on human votes, such as LMArena, are among the most quoted numbers in the field.
- Almost every team building on LLMs ends up using a model to grade another model's outputs, because nothing else scales.
- A grader that has not been validated gives numbers that look precise and may mean little. The failure is silent.

## Where this note fits

- [Benchmarks and their failure modes](benchmarks-and-their-failure-modes.md) covers tests with an answer key or automatic checker.
- This note covers what to do without one: human raters, arenas, and model judges.
- [Evaluating RAG and agents](evaluating-rag-and-agents.md) applies these graders to multi-step systems.
- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md) uses the same pairwise-preference data to train models, not just to score them.

## Three ways to grade open-ended text

| Approach | How it works | Strength | Weakness |
|---|---|---|---|
| Overlap with a reference | Count words or phrases shared with a human-written answer (BLEU, ROUGE), or compare embeddings (BERTScore) | Cheap, repeatable | A good answer can share few words with the reference |
| Human judgement | People rate or compare outputs | Closest to what users care about | Slow, costly, inconsistent |
| Model judgement | An LLM rates or compares outputs, guided by a rubric | Fast, cheap, explains itself | Biased in systematic ways; needs validation |

Overlap metrics came first. [BLEU](https://aclanthology.org/P02-1040/) was designed for machine translation in 2002, where a reference translation exists. For freer tasks they fit poorly: the [G-Eval paper](https://arxiv.org/abs/2303.16634) notes that such metrics "have been shown to have relatively low correlation with human judgments, especially for tasks that require creativity and diversity".

[BERTScore (Zhang et al., 2019)](https://arxiv.org/abs/1904.09675) softened the problem by matching words through contextual embeddings instead of exact strings. It still needs a reference.

## Human evaluation

### Two formats

| Format | Question put to the rater | Good for | Problem |
|---|---|---|---|
| Absolute rating | "Score this answer from 1 to 5 for helpfulness" | Tracking one system over time | People use scales differently; scores drift |
| Pairwise comparison | "Which of these two answers is better?" | Ranking systems | Says nothing about absolute quality; needs many comparisons |

People are more consistent at comparing than at scoring. That is why arenas and most preference datasets use pairs.

### Humans are not automatically a gold standard

- [Clark et al. (2021)](https://arxiv.org/abs/2107.00061) found that untrained evaluators "distinguished between GPT3- and human-authored text at random chance level". Quick training raised accuracy only to 55%.
- [Karpinska et al. (2021)](https://arxiv.org/abs/2109.06835) surveyed 45 papers that used crowd workers to rate generated stories. Most left out key details of the task. In their own tests, crowd workers could not tell model text from human references, while English teachers could.
- [Freitag et al. (2021)](https://arxiv.org/abs/2104.14478) had professional translators mark specific errors in translations, with full document context. The resulting ranking of systems was "substantially different" from the one crowd workers had produced. They also found that automatic metrics based on embeddings "can outperform human crowd workers".

The lesson from all three: who the raters are, what they are shown, and how the question is put matter as much as the fact that they are human.

### What makes human evaluation better

- **Expertise matched to the task.** Translators for translation, doctors for medical answers.
- **Concrete criteria.** "Mark each factual error" beats "rate the quality".
- **Context.** Show the whole document or conversation, not an isolated sentence.
- **Calibration examples.** Karpinska et al. found ratings improved when workers saw human-written references next to model output.
- **Measured agreement.** Have several people rate the same items and report how often they agree, corrected for chance (see [Cohen's kappa](#agreement-is-not-enough) below).

## Arenas

An **arena** collects pairwise votes from the public. A user types a prompt, two anonymous models answer, the user picks the better one, and only then are the names revealed.

[Chatbot Arena (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132), now LMArena, is the best-known. The paper reports over 240K votes and finds that crowdsourced votes were "in good agreement with those of expert raters".

### From votes to ratings

Votes are turned into a rating per model with the **Bradley-Terry model**. It assumes each model has a hidden strength, and that the chance of one model beating another depends only on the gap between their strengths.

$$P(a \text{ beats } b) = \frac{1}{1 + 10^{(R_b - R_a)/400}}$$

- The constants are chosen to match the chess Elo scale. A gap of 400 points means 10-to-1 odds; 100 points means about 64% (my arithmetic).
- Ratings are relative. Only gaps mean anything, so the scale needs an anchor.
- **Elo** in the chess sense updates ratings after each game. **Bradley-Terry fitting** finds the ratings that best explain all games at once. For models whose skill does not change, the second is the right tool.

[Boubdir et al. (2023)](https://arxiv.org/abs/2311.17295) studied the first approach on LLM comparisons and found that "individual Elo computations exhibit volatility": results depended on the order of the games and on the update-size setting. The worked example below reproduces this.

![Diagram: Five models with their true ratings, the ratings fitted to all votes with 95% intervals, and online Elo ratings from two orders of the same votes. The fitted dots lie within about 15 points of the truth and every interval contains it. The online ratings move by up to 89 points when the order changes: model 1 goes from 1,109 to 1,020.](../../visuals/diagrams/theory/07-evaluation/ratings-and-order.svg)

Diagram: the same 3,000 simulated votes, used in three calculations. Online Elo gives one rating in the order the votes arrived (filled) and another after a shuffle (hollow), and the line between them (yellow) is the effect of order alone. In the arrival order model 1, the weakest, comes second. One fit to all the votes has no order to depend on, and each interval contains the true rating. Source: [human_and_model_graded_evaluation_diagrams.py](../../visuals/src/theory/07-evaluation/human_and_model_graded_evaluation_diagrams.py).

### What an arena measures

An arena score is the preference of the people who chose to use the site, on the prompts they chose to type, judged in a few seconds. That is valuable and specific.

- It rewards answers people like at a glance: fluent, confident, well formatted.
- It cannot check correctness on questions the voter cannot answer themselves.
- It reflects the mix of prompts, which shifts over time.

### Criticisms

| Study | Finding |
|---|---|
| [Singh et al. (2025), The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) | Some providers privately tested many variants before release and published only the best; the paper identifies 27 private variants from one provider ahead of one launch |
| Same paper | Unequal access to arena data: two providers received an estimated 19.2% and 20.4% of all data, while 83 open-weight models together received 29.7% |
| Same paper | Training on arena data gave relative gains of "up to 112%" on arena-style prompts |
| [Min et al. (2025)](https://arxiv.org/abs/2501.17858) | Rankings could be shifted by rigging "only hundreds of new votes", because every vote moves every model's rating a little |

The first is a selection effect. If you run 27 noisy measurements and keep the best, the best is biased upwards even when all 27 variants are identical.

### How arenas have responded

The [LMArena changelog](https://arena.ai/company/leaderboard-changelog) shows the method being adjusted as problems are found. One 2026 entry describes two biases found in a new source of votes, "a position bias favoring Model A (the model on the left)" and an advantage for models from the same organisation as earlier turns of the conversation. Both were corrected by adding terms to the Bradley-Terry fit.

By late 2026 the changelog refers to separate leaderboards for text, vision, code, search, documents, images, video and agents. One arena score was never going to describe all of those.

## Model judges

### The idea

**LLM-as-a-judge** means prompting a model to grade an output. The usual forms are:

| Form | Prompt contains | Output |
|---|---|---|
| Pointwise | The task, one answer, a rubric | A score or pass/fail |
| Pairwise | The task and two answers | Which is better |
| Reference-guided | The task, an answer, and a correct reference | Whether the answer matches the reference in substance |

### Evidence that it can work

- [Chiang and Lee (2023)](https://arxiv.org/abs/2305.01937) gave an LLM the same instructions and samples as human raters. Texts rated higher by human experts "are also rated higher by the LLMs".
- [G-Eval (Liu et al., 2023)](https://arxiv.org/abs/2303.16634) had the judge reason step by step and then fill in a scoring form. With GPT-4 it reached a Spearman correlation of 0.514 with humans on summarisation, well ahead of earlier automatic metrics but far from perfect.
- [Zheng et al. (2023)](https://arxiv.org/abs/2306.05685) reported that strong judges reached "over 80% agreement" with human preferences, "the same level of agreement between humans".
- [Prometheus (Kim et al., 2023)](https://arxiv.org/abs/2310.08491) showed that an open 13B model, trained for grading, matched GPT-4 as an evaluator when given a reference answer and a scoring rubric.

### Known biases

| Bias | What happens | Source |
|---|---|---|
| Position | The judge favours whichever answer is shown first (or second) | [Wang et al. (2023)](https://arxiv.org/abs/2305.17926); Zheng et al. (2023) |
| Verbosity | Longer answers are scored higher regardless of content | Zheng et al. (2023) |
| Self-preference | A model rates its own outputs above equally good ones | [Panickssery et al. (2024)](https://arxiv.org/abs/2404.13076) |
| Familiarity | Preference for text the judge finds predictable (low perplexity) | [Stureborg et al. (2024)](https://arxiv.org/abs/2405.01724) |
| Anchoring | When scoring several attributes at once, earlier scores pull later ones | Stureborg et al. (2024) |
| Leniency | A tendency to mark answers correct | Thakur et al. (2024), discussed below |
| Run-to-run noise | The same judge, given the same input, changes its verdict | [Yagubyan (2026)](https://arxiv.org/abs/2606.13685) |

Some numbers give a sense of scale.

- **Position.** Wang et al. made one model beat another on "66 over 80 tested queries" purely by changing the order in which the two answers were shown.
- **Self-preference.** Panickssery et al. found that models can recognise their own text with "non-trivial accuracy", and that the better a model is at recognising itself, the stronger its preference for itself.
- **Noise.** Yagubyan repeated identical pairwise judgements 50 times. Verdicts flipped 13.6% of the time on average, and 11 repeats were needed for a majority vote to match the 50-run verdict with 95% probability.
- **Disagreement between judges.** In the same study, agreement between different judge models was only 76%.

![Diagram: Three bars show how often a judge prefers answer A to an equally good answer B. A wins 67% of the time when it is read first, 31% when it is read second, and 49% when both orders are averaged. A dashed line marks 50%.](../../visuals/diagrams/theory/07-evaluation/judge-position-bias.svg)

Diagram: two simulated models of equal quality, compared by a judge that leans towards whatever it reads first. Either order alone names a clear winner, and the two orders disagree about which model it is. The lean pushes up in one order and down in the other, so the average (yellow) nearly cancels it. The figures come from the worked example below. Source: [human_and_model_graded_evaluation_diagrams.py](../../visuals/src/theory/07-evaluation/human_and_model_graded_evaluation_diagrams.py).

### A judge cannot grade what it cannot do

Agreement with human preference is the easy case. [JudgeBench (Tan et al., 2024)](https://arxiv.org/abs/2410.12784) built pairs of answers where one is objectively correct and the other is not, on hard knowledge, reasoning, maths and coding questions. Many strong models performed "just slightly better than random guessing" as judges.

[Thakur et al. (2024)](https://arxiv.org/abs/2406.12624) reached a similar conclusion in a deliberately simple setting where humans agree with each other. Only the best and largest judges aligned reasonably with humans, and they were "still quite far behind inter-human agreement".

The practical rule: give the judge what it needs to check the answer (a reference, retrieved evidence, test results), or use a judge stronger than the model being graded.

### Agreement is not enough

The obvious way to check a judge is to count how often it agrees with human labels. That number flatters.

- [Hamel Husain's guide](https://hamel.dev/blog/posts/llm-judge/) gives the standard example: if an error occurs in 5% of examples, "a judge that always predicts Pass still has 95% agreement while detecting none of the errors".
- **Cohen's kappa** corrects for this. It asks how much better than chance the agreement is: 0 means no better than chance, 1 means perfect.
- Thakur et al. make the same point from data: "judges with high percent agreement can still assign vastly different scores".
- Husain recommends reporting two rates separately: the share of true failures the judge catches, and the share of true passes it lets through.

![Diagram: Two blocks of 200 squares, one square per output. The judge that always says pass is wrong on all 16 bad outputs and right on the rest: 92.1% agreement, kappa 0.00, 0% caught. The real judge misses 3 bad outputs and wrongly fails 4 good ones: 96.6% agreement, kappa 0.77, 80% caught.](../../visuals/diagrams/theory/07-evaluation/agreement-against-kappa.svg)

Diagram: two judges on the same outputs, one square each. The bad outputs (yellow) are so few that missing all of them barely dents the agreement. Kappa and the share caught show the difference. The percentages come from 20,000 simulated outputs in the worked example below. The squares are my rounding of them to 200 outputs. Source: [human_and_model_graded_evaluation_diagrams.py](../../visuals/src/theory/07-evaluation/human_and_model_graded_evaluation_diagrams.py).

## Designing a rubric and a judge

Husain's guide describes a process drawn from practice. The steps, condensed:

1. **Find one domain expert** whose judgement defines "good" for the product.
2. **Collect a varied set of real or realistic examples.**
3. **Have the expert make pass/fail judgements, each with a written critique.** A binary decision "forces everyone to consider what truly matters". The critique carries the nuance.
4. **Fix the obvious problems found** while reading the data.
5. **Write the judge prompt iteratively**, using the expert's critiques as examples, and measure its agreement with the expert.
6. **Analyse the errors** that remain.
7. **Add specialised judges** for specific failure types only if needed.

A few principles sit behind those steps.

- **Criteria come from the data.** [Shankar et al. (2024)](https://arxiv.org/abs/2404.12272) call this **criteria drift**: "users need criteria to grade outputs, but grading outputs helps users define criteria". A rubric written before reading outputs will be wrong.
- **Binary beats scales.** On a 1-to-5 scale nobody can say what separates a 3 from a 4, and neither can the judge.
- **One criterion per judge.** Asking for several scores at once invites the anchoring effect above.
- **Keep a held-out test set.** Husain treats the judge as a classifier: a few labelled examples go into the prompt, a development set is used to revise it, and a test set is touched once at the end.
- **Size the labelled set honestly.** His heuristic is about 30 examples to start finding failure types, and around 100 per failure type to validate a judge.

### Reducing bias in practice

| Technique | Addresses | Source |
|---|---|---|
| Judge both orders and average, or randomise order | Position bias | Wang et al. (2023) |
| Ask for reasoning before the verdict | Shallow judgements | Liu et al. (2023); Wang et al. (2023) |
| Supply a reference answer and explicit rubric | Judge lacking knowledge | Kim et al. (2023) |
| Repeat the judgement and take a majority | Run-to-run noise | Yagubyan (2026) |
| Use a judge from a different model family | Self-preference | Panickssery et al. (2024) |
| Pin the judge model version | Scores drifting when the judge is updated | Kim et al. (2023) |
| Send uncertain cases to a person | Hard examples | Wang et al. (2023) |

## Combining a judge with a few human labels

A judge is cheap but biased. Human labels are trustworthy but few. They can be combined so that the judge supplies the volume and the humans supply the correction.

1. Run the judge on everything. Compute its average.
2. On the small human-labelled subset, compute the average gap between the human label and the judge's label.
3. Add that gap to the judge's average.

This is the simplest case of [prediction-powered inference (Angelopoulos et al., 2023)](https://arxiv.org/abs/2301.09633). The framework gives valid confidence intervals "without making any assumptions on the machine-learning algorithm that supplies the predictions", and the better the judge, the narrower the interval.

![Diagram: A judge grades 20,000 outputs and says 8.2% fail. On 400 of them people grade too, and the average gap between people and judge, 0.0 points, is added. Below, three estimates against the truth of 7.9%: judge alone 8.2%, people alone 7.0% plus or minus 2.5, and both together 8.2% plus or minus 2.1.](../../visuals/diagrams/theory/07-evaluation/judge-plus-humans.svg)

Diagram: the judge supplies the volume and people supply a correction (yellow). Here the correction happens to be zero, because on the 400 outputs the judge's 9 misses and 9 false alarms cancel (my count from the script). It still earns its place: it is what allows a 95% interval, and that interval is narrower than with people alone. The other figures come from the worked example below. Source: [human_and_model_graded_evaluation_diagrams.py](../../visuals/src/theory/07-evaluation/human_and_model_graded_evaluation_diagrams.py).

## A worked example

The script simulates the three situations above: an arena, a biased pairwise judge, and a pass/fail judge checked against human labels. It needs only NumPy.

```python
import numpy as np

rng = np.random.default_rng(0)
names = ["model-1", "model-2", "model-3", "model-4", "model-5"]
true_rating = np.array([1000.0, 1040.0, 1100.0, 1120.0, 1250.0])

def win_prob(r_a, r_b):
    """Bradley-Terry on the Elo scale: 400 points of gap means 10-to-1 odds."""
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))

# ---- 1. An arena: people vote between two anonymous models -------------------------
def battles(n):
    a = rng.integers(0, 5, n)
    b = (a + rng.integers(1, 5, n)) % 5                       # a different model
    a_wins = rng.random(n) < win_prob(true_rating[a], true_rating[b])
    return a, b, a_wins

def fit_bradley_terry(a, b, a_wins, steps=200):
    """Find the strengths that best explain all the votes at once."""
    wins = np.zeros((5, 5))
    np.add.at(wins, (a, b), a_wins); np.add.at(wins, (b, a), ~a_wins)
    games = wins + wins.T
    s = np.ones(5)
    for _ in range(steps):
        s = wins.sum(1) / (games / (s[:, None] + s[None, :])).sum(1)
        s /= s.mean()
    r = 400 * np.log10(s)
    return r - r.mean() + true_rating.mean()                  # ratings are relative, so fix the average

def online_elo(a, b, a_wins, k=32):
    """Chess-style Elo: update after every game, in the order the games arrive."""
    r = np.full(5, 1000.0)
    for i, j, w in zip(a, b, a_wins):
        change = k * (w - win_prob(r[i], r[j]))
        r[i] += change; r[j] -= change
    return r - r.mean() + true_rating.mean()

a, b, w = battles(3000)
fit = fit_bradley_terry(a, b, w)
boot = np.array([fit_bradley_terry(a[i], b[i], w[i]) for i in rng.integers(0, 3000, (200, 3000))])
low, high = np.percentile(boot, [2.5, 97.5], axis=0)
order = rng.permutation(3000)
elo_1, elo_2 = online_elo(a, b, w), online_elo(a[order], b[order], w[order])
print("1. ratings from 3000 votes")
print("   model     true   fitted   95% interval   online Elo, two orderings of the same votes")
for i in range(5):
    print(f"   {names[i]}   {true_rating[i]:.0f}   {fit[i]:>6.0f}   {low[i]:>5.0f} to {high[i]:<5.0f}   {elo_1[i]:>10.0f} {elo_2[i]:>6.0f}")

# ---- 2. A model judge with a position bias -----------------------------------------
def judge_prefers_first(quality_first, quality_second, bias=0.4, noise=0.7):
    return quality_first - quality_second + bias + noise * rng.normal(size=quality_first.shape) > 0

n = 2000
qa = rng.normal(size=n)                    # quality of model A's answer to each question
qb = qa + 0.5 * rng.normal(size=n)         # model B: different answers, same average quality
a_first = judge_prefers_first(qa, qb)
b_first = judge_prefers_first(qb, qa)
print("\n2. two equally good models, judged pairwise")
print(f"   A shown first: A wins {a_first.mean():.0%}      B shown first: A wins {1 - b_first.mean():.0%}")
print(f"   both orders, averaged: A wins {(a_first.mean() + 1 - b_first.mean()) / 2:.0%}")
print(f"   verdict changes when the order is swapped: {(a_first == b_first).mean():.0%} of questions")

# ---- 3. Checking a pass/fail judge against human labels -----------------------------
n = 20000
human_fail = rng.random(n) < 0.08                                   # the truth: 8% of outputs are bad
judge_fail = np.where(human_fail, rng.random(n) < 0.80, rng.random(n) < 0.02)

def kappa(x, y):
    observed = (x == y).mean()
    by_chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (observed - by_chance) / (1 - by_chance)

print("\n3. a pass/fail judge compared with human labels (8% of outputs truly fail)")
print("   judge                agreement   kappa   failures caught   passes kept")
for label, j in (("always says pass", np.zeros(n, bool)), ("real judge", judge_fail)):
    print(f"   {label:<19}{(j == human_fail).mean():>10.1%}{kappa(j, human_fail):>8.2f}"
          f"{j[human_fail].mean():>18.0%}{(~j[~human_fail]).mean():>14.0%}")

labelled = rng.choice(n, 400, replace=False)                        # the only outputs a human looked at
judge_rate = judge_fail.mean()
correction = (human_fail[labelled].astype(float) - judge_fail[labelled]).mean()
se = np.sqrt(judge_fail.var() / n + (human_fail[labelled].astype(float) - judge_fail[labelled]).var() / 400)
human_only_se = np.sqrt(human_fail[labelled].var() / 400)
print(f"\n   true failure rate                        {human_fail.mean():.1%}")
print(f"   judge alone, 20000 outputs               {judge_rate:.1%}")
print(f"   humans alone, 400 outputs                {human_fail[labelled].mean():.1%} +/- {1.96 * human_only_se:.1%}")
print(f"   judge on all + human correction on 400   {judge_rate + correction:.1%} +/- {1.96 * se:.1%}")
```

Output:

```
1. ratings from 3000 votes
   model     true   fitted   95% interval   online Elo, two orderings of the same votes
   model-1   1000     1010     992 to 1029          1109   1020
   model-2   1040     1025    1008 to 1041           953    947
   model-3   1100     1098    1084 to 1112          1067   1124
   model-4   1120     1126    1111 to 1142          1102   1114
   model-5   1250     1251    1235 to 1268          1279   1305

2. two equally good models, judged pairwise
   A shown first: A wins 67%      B shown first: A wins 31%
   both orders, averaged: A wins 49%
   verdict changes when the order is swapped: 49% of questions

3. a pass/fail judge compared with human labels (8% of outputs truly fail)
   judge                agreement   kappa   failures caught   passes kept
   always says pass        92.1%    0.00                0%          100%
   real judge              96.6%    0.77               80%           98%

   true failure rate                        7.9%
   judge alone, 20000 outputs               8.2%
   humans alone, 400 outputs                7.0% +/- 2.5%
   judge on all + human correction on 400   8.2% +/- 2.1%
```

Walking through it:

1. **`win_prob`** is the Bradley-Terry formula on the Elo scale. `battles` uses it to simulate voters choosing between two random models.
2. **`fit_bradley_terry`** counts wins for every pair, then repeatedly adjusts each model's strength until the predicted number of wins matches the observed number. It uses all votes at once.
3. **`online_elo`** is the chess method: start everyone at 1000 and nudge two ratings after every vote.
4. **The fitted column** recovers the true ratings to within about 15 points from 3,000 votes.
5. **The interval column** comes from a bootstrap: refit on 200 resampled copies of the votes. The intervals for model-1 and model-2 overlap, so their order is not established, although the fitted order happens to be right.
6. **The two online Elo columns** use identical votes in a different order. Model-1 moves from 1109 to 1020, and in the first ordering the weakest model is ranked second. This is the volatility Boubdir et al. describe.
7. **How typical is that?** Over 300 shuffles of these votes, each online rating varied with a standard deviation of about 45 points, and the weakest model escaped last place in 46% of shuffles (my check, not shown in the script). A smaller update size reduces the wobble but makes ratings slow to settle.
8. **Block 2** has two models of equal average quality and a judge with a preference for the first answer. Model A "wins" 67% when shown first and 31% when shown second. Averaging both orders gives 49%, the right answer.
9. **The flip rate** shows the cost of judging in one order only: on 49% of questions the verdict depended on position. It is this high because the models are evenly matched, so bias and noise decide most verdicts.
10. **Block 3, first row** is Husain's point. A judge that never fails anything scores 92.1% agreement and a kappa of exactly 0.
11. **The real judge** catches 80% of failures and wrongly fails 2% of good outputs. Agreement rises only to 96.6%, which barely separates it from the useless judge. Kappa (0.77) and the two separate rates show the difference.
12. **The last block** estimates the failure rate three ways. Humans alone on 400 outputs give an interval of plus or minus 2.5 points. Adding the judge's 20,000 labels with the human correction narrows it to 2.1. The judge alone gives no interval at all, because nothing says how far to trust it.
13. **The gain is modest** because this judge still misses a fifth of failures. A more accurate judge would shrink the interval further; a useless one would leave it unchanged. The method never does worse than the human labels allow.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Expert human raters | The most trustworthy labels | Slow, costly, small samples |
| Crowd raters | Volume, diversity | Lower skill; fluent text fools them |
| Public arena | Real prompts, real preferences, huge scale | Measures quick impressions; open to gaming and selection effects |
| Pairwise comparison | More consistent judgements | No absolute score; needs both orders |
| Pointwise scoring | An absolute number per output | Scale drift; noisier |
| Model judge | Speed, cost, coverage of every output | Systematic biases; must be validated and re-validated |
| Binary pass/fail | Clear, checkable, easy to validate | Loses gradations |
| Fine-grained scores | More information per judgement | Hard to define; lower agreement |

## Common confusions

- **"Human evaluation is the ground truth."** It is a measurement with its own noise. Untrained raters could not tell GPT-3 text from human text.
- **"High agreement means the judge is good."** When failures are rare, a judge that passes everything has high agreement. Use kappa or separate catch rates.
- **"The arena ranks models by quality."** It ranks them by which answer voters preferred on their own prompts. That overlaps with quality and is not the same thing.
- **"Elo and Bradley-Terry are the same."** They share a formula for win probability. Elo updates game by game and depends on order; a Bradley-Terry fit uses all games at once.
- **"A stronger judge model removes the need for validation."** Position bias and self-preference have been found in the strongest judges tested.
- **"A judge can grade anything."** On hard factual and reasoning questions, judges without a reference performed close to chance.
- **"A detailed 1-to-10 rubric is more rigorous."** It is harder to apply consistently, for people and models alike.
- **"Once validated, a judge stays valid."** A new judge model version, a new prompt, or a shift in the outputs being graded can each break it.

## Related concepts

- [Benchmarks and their failure modes](benchmarks-and-their-failure-modes.md): answer-key evaluation, error bars and paired comparisons.
- [Evaluating RAG and agents](evaluating-rag-and-agents.md): where judges are used to score faithfulness and task completion.
- [Intrinsic metrics](intrinsic-metrics.md): perplexity, which underlies the familiarity bias.
- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md): training on pairwise preferences, including reward models that act as learned judges.
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): few-shot examples and reasoning-first prompts, as used in judge prompts.
- [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md): getting a judge to return a parseable verdict.

## Sources

- [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/) (Papineni et al., 2002)
- [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675) (Zhang et al., 2019)
- [All That's 'Human' Is Not Gold: Evaluating Human Evaluation of Generated Text](https://arxiv.org/abs/2107.00061) (Clark et al., 2021)
- [The Perils of Using Mechanical Turk to Evaluate Open-Ended Text Generation](https://arxiv.org/abs/2109.06835) (Karpinska et al., 2021)
- [Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation](https://arxiv.org/abs/2104.14478) (Freitag et al., 2021)
- [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132) (Chiang et al., 2024)
- [Elo Uncovered: Robustness and Best Practices in Language Model Evaluation](https://arxiv.org/abs/2311.17295) (Boubdir et al., 2023)
- [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (Singh et al., 2025)
- [Improving Your Model Ranking on Chatbot Arena by Vote Rigging](https://arxiv.org/abs/2501.17858) (Min et al., 2025)
- [Leaderboard Changelog](https://arena.ai/company/leaderboard-changelog) (LMArena, read December 2026)
- [Can Large Language Models Be an Alternative to Human Evaluations?](https://arxiv.org/abs/2305.01937) (Chiang and Lee, 2023)
- [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) (Liu et al., 2023)
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (Zheng et al., 2023)
- [Prometheus: Inducing Fine-grained Evaluation Capability in Language Models](https://arxiv.org/abs/2310.08491) (Kim et al., 2023)
- [Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926) (Wang et al., 2023)
- [LLM Evaluators Recognize and Favor Their Own Generations](https://arxiv.org/abs/2404.13076) (Panickssery et al., 2024)
- [Large Language Models are Inconsistent and Biased Evaluators](https://arxiv.org/abs/2405.01724) (Stureborg et al., 2024)
- [Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges](https://arxiv.org/abs/2406.12624) (Thakur et al., 2024)
- [JudgeBench: A Benchmark for Evaluating LLM-based Judges](https://arxiv.org/abs/2410.12784) (Tan et al., 2024)
- [A Survey on LLM-as-a-Judge](https://arxiv.org/abs/2411.15594) (Gu et al., 2024)
- [The Coin Flip Judge? Reliability and Bias in LLM-as-a-Judge Evaluation](https://arxiv.org/abs/2606.13685) (Yagubyan, 2026)
- [Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/) (Husain)
- [Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://arxiv.org/abs/2404.12272) (Shankar et al., 2024)
- [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633) (Angelopoulos et al., 2023)
