# Reasoning models and test-time compute

## In one sentence

A model can produce better answers by spending more computation at the moment it is asked, either by writing out intermediate reasoning before it answers or by making several attempts and selecting among them.

## Why it matters

- **It is a second way to buy quality.** The first is a bigger or better-trained model. The second is letting the same model work for longer on each question.
- **It changes cost and latency.** Reasoning is billed as output, and can be many times longer than the visible answer.
- **Current APIs expose it as a setting.** "Effort" or "thinking level" is now a parameter alongside temperature.
- **It does not always help.** On some tasks extra thinking adds cost and nothing else.
- **It matters for oversight.** If a model reasons in readable text, that text can be checked. Whether it can be trusted is an open research question.

**Test-time compute** means computation spent when the model is used, as opposed to when it is trained. "Inference-time compute" means the same thing.

## Step 1: chain of thought

A **chain of thought** is a series of intermediate reasoning steps written out before the final answer.

The idea arrived as a prompting trick.

- **Few-shot version.** [Wei et al. (2022)](https://arxiv.org/abs/2201.11903) put a few worked examples in the prompt, each showing the reasoning as well as the answer. The model then imitated the style. Eight such examples were enough to set a new best result on a benchmark of maths word problems.
- **Zero-shot version.** [Kojima et al. (2022)](https://arxiv.org/abs/2205.11916) found that no examples were needed. Adding "Let's think step by step" raised accuracy on one arithmetic benchmark from 17.7% to 78.7%.
- **Decomposition.** [Least-to-most prompting](https://arxiv.org/abs/2205.10625) (Zhou et al., 2022) splits a problem into simpler subproblems and solves them in order, each using the answers before it.

The prompting side of this is covered in [in-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md).

## Why writing the steps helps

The explanation follows from how a transformer generates text.

1. **Each token gets a fixed amount of computation.** Producing one token is one pass through a fixed stack of layers. A hard question does not get more layers than an easy one.
2. **An immediate answer must be computed in that one pass.** If the problem needs more sequential steps than the layers can hold, the model cannot do it.
3. **Every token written becomes input for the next.** This is the ordinary [generation loop](decoding-and-sampling.md). An intermediate result written down can be read back by attention on every later step.
4. **So the text acts as a scratchpad.** Writing 500 tokens of working means 500 passes through the network, each building on the last, instead of one.

Humans do the same. Most people cannot multiply two four-digit numbers in their head, and can on paper.

Two theoretical results make this precise.

- [Feng et al. (2023)](https://arxiv.org/abs/2305.15408) prove that transformers of bounded depth cannot directly output answers to basic arithmetic and equation tasks unless the model grows super-polynomially with the input length. A constant-size model can solve the same tasks by generating the derivation step by step.
- [Merrill and Sabharwal (2023)](https://arxiv.org/abs/2310.07923) show that the amount of extra power depends on the number of steps. A logarithmic number of steps (relative to input length) adds only a little. A linear number adds "a clear new ability".

The practical reading: a few words of reasoning do little, and the reasoning has to scale with the size of the problem.

## Step 2: sample several times and vote

Sampling is random, so the same prompt can produce different chains of reasoning. [Wang et al. (2022)](https://arxiv.org/abs/2203.11171) turned this into a method called **self-consistency**.

1. Ask the same question several times, with [sampling](decoding-and-sampling.md) switched on so the reasoning differs each time.
2. Extract the final answer from each attempt.
3. Return the most common answer.

The intuition: there are many ways to reason correctly to the one right answer, and many different ways to go wrong, which tend to land on different wrong answers.

Reported gains over a single chain of thought include +17.9% on GSM8K (maths word problems) and +12.2% on AQuA.

It needs no extra training and no second model. It does need an answer that can be compared across attempts, such as a number or a multiple-choice letter. The code below shows when it works and when it fails.

## Step 3: search with a verifier

Voting treats every attempt equally. The next step is to judge attempts, and to use the judgement to decide where to spend effort.

A **verifier** is anything that scores a candidate: a unit test, a proof checker, a second model, or a model trained for the job.

| Method | How it works | Needs |
|---|---|---|
| Best-of-N | Generate N complete answers independently. Keep the one the verifier scores highest. | A verifier for whole answers |
| Beam search over steps | Generate several candidate next steps. Keep the best few. Extend those. Repeat. | A verifier for partial solutions |
| Tree search | As above, with the ability to back up and try a different branch | The same, plus a search strategy |

(This is beam search over reasoning steps scored by a verifier, a different thing from the token-level [beam search](decoding-and-sampling.md) scored by probability.)

**Tree of Thoughts.** [Yao et al. (2023)](https://arxiv.org/abs/2305.10601) had the model propose intermediate "thoughts", evaluate them itself, and explore the tree with lookahead and backtracking. On a number puzzle called Game of 24, chain-of-thought prompting solved 4% of tasks and Tree of Thoughts 74%.

**Process reward models.** [Snell et al. (2024)](https://arxiv.org/abs/2408.03314) used a **process reward model**: a model trained to predict whether each intermediate step of a solution is correct, not only the final answer. Their findings, on a maths benchmark:

- **No single method wins.** Beam search was more effective on harder questions and at small budgets. Best-of-N was more effective on easier questions and at large budgets.
- **Choosing the method per question pays.** Allocating compute by estimated difficulty matched best-of-N with up to 4× less computation.
- **Small model plus search can match a big model, sometimes.** On easy and medium questions, test-time compute could make up for a model about 14× larger. On the hardest questions it gave "very little" benefit.
- **Search can exploit the verifier.** With more search, the system finds solutions the reward model wrongly scores highly, and returns diminish.

**The verifier is the bottleneck.** [Brown et al. (2024)](https://arxiv.org/abs/2407.21787), in "Large Language Monkeys", separate two things:

- **Coverage:** the fraction of problems where at least one sample is correct. In coding this is the familiar pass@k metric.
- **Selection:** whether the system can identify which sample that is.

Their results show both sides.

- Where answers can be checked automatically, coverage is success. On a benchmark of real software issues, one model's solve rate rose from 15.9% with one attempt to 56% with 250, because each attempt could be run against tests.
- Where they cannot, selection stalls. On maths problems, coverage rose from 82.9% to 98.44% between 100 and 10,000 samples, while majority voting and reward-model selection plateaued at around 100 samples.

The paper's phrase for the selection problem is finding "the needle in the haystack".

## Step 4: train the model to reason

All of the above wraps an ordinary model in extra prompting or machinery. A **reasoning model** is trained so that extended reasoning is its normal behaviour.

- [OpenAI's o1](https://openai.com/index/learning-to-reason-with-llms/) (September 2024) was described as "trained with reinforcement learning to perform complex reasoning". The model "can produce a long internal chain of thought before responding".
- According to OpenAI, the model learns through this training to recognise and correct its mistakes, break tricky steps into simpler ones, and try a different approach when one is not working.
- Performance improved both with more training and with more time spent thinking.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) described its training method in a public paper.

The training method (rewarding correct final answers and letting the model discover useful reasoning habits) has its own note: [reinforcement learning for reasoning](../03-training/reinforcement-learning-for-reasoning.md).

**It is the same network doing more steps.** [Anthropic's description](https://www.anthropic.com/news/visible-extended-thinking) of its first such model is direct: extended thinking is not "a different model with a separate strategy"; it allows "the very same model to give itself more time, and expend more effort".

**The published o1 numbers show the layers stacking.** On a competition maths exam:

| Setting | Score |
|---|---|
| Previous model, no reasoning training | 12% |
| o1, one sample | 74% |
| o1, majority vote over 64 samples | 83% |
| o1, 1,000 samples re-ranked by a learned scorer | 93% |

Trained reasoning gives the largest jump. Voting and verifier-based selection (steps 2 and 3) still add to it.

## Serial and parallel compute

Anthropic's post gives useful names to the two directions.

| | Serial | Parallel |
|---|---|---|
| What it is | One long chain of reasoning | Many independent chains, then select |
| Example | Thinking tokens | Self-consistency, best-of-N |
| Each step can use earlier steps | Yes | No, attempts are independent |
| Effect on latency | Slower, one token after another | Can run at the same time |
| Effect on cost | More output tokens | Cost multiplied by the number of attempts |
| Main weakness | An early mistake can carry through | Needs a way to pick the winner |

![Diagram: twelve steps of thinking spent in four ways. One long chain takes 12 steps of waiting. Three chains of four steps followed by a vote take 4. Three chains followed by a verifier take 4 steps and 1 check. A tree checked after each step takes 4 steps and 4 checks. All four pay for 12 steps](../../visuals/diagrams/theory/04-generation/serial-and-parallel.svg)

Diagram: four ways to spend the same twelve steps before giving an answer (yellow). Each dot is a stretch of thinking tokens, and violet bars are a verifier. Attempts side by side shorten the wait but not the bill. Hollow dots are steps the verifier dropped, which are still paid for. The numbers are made up, and attempts are assumed to run at the same time. Source: [reasoning_models_and_test_time_compute_diagrams.py](../../visuals/src/theory/04-generation/reasoning_models_and_test_time_compute_diagrams.py).

Two data points from Anthropic's post:

- **Serial returns diminish.** Accuracy on maths questions "improves logarithmically" with the number of thinking tokens. In plain terms, each doubling of thinking buys roughly the same fixed gain, so each extra point costs more than the last.
- **Parallel adds on top.** With the equivalent of 256 independent samples and a learned scoring model, the model reached 84.8% on a graduate-level science benchmark.

Snell et al. found the best mix depends on difficulty: easier questions did best with purely sequential compute, and harder ones with some of each.

## Thinking tokens in practice

The hosted APIs differ in names and agree on the essentials. (Vendor documentation read December 2026. Parameter names and levels change often.)

**Effort is a dial.**

| Provider | Control | Notes |
|---|---|---|
| [OpenAI](https://developers.openai.com/api/docs/guides/reasoning) | `reasoning.effort` | Values depend on the model and can include `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max` |
| [Anthropic](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking) | Adaptive thinking plus an effort level | The model decides per request whether to think and for how long; "No level guarantees a thinking block" |
| [Google Gemini](https://ai.google.dev/gemini-api/docs/thinking) | `thinking_level` | Dynamic by default, adjusting to the complexity of the request |

The trend is away from fixed token budgets and towards the model deciding. Anthropic's older fixed-budget mode is [deprecated](https://platform.claude.com/docs/en/build-with-claude/extended-thinking), and even there the budget was "a target and not a cap".

**Thinking is billed as output, whether or not you see it.**

- OpenAI: reasoning tokens "are not visible via the API" but "occupy space in the model's context window and are billed as output tokens".
- A worked example (my arithmetic): a reply with 3,000 reasoning tokens and 300 visible tokens is billed as 3,300 output tokens, eleven times the visible length.
- Latency grows the same way, since every thinking token is generated before the first visible one.

**The answer can be empty.** If the output limit is reached while the model is still thinking, you pay for the reasoning and receive no visible text. OpenAI marks such a response as incomplete, and recommends reserving at least 25,000 tokens for reasoning and output when starting to experiment.

**Raw reasoning is usually hidden.**

- OpenAI chose from the start not to show raw chains of thought, and offers a model-written summary on request.
- [Anthropic](https://platform.claude.com/docs/en/build-with-claude/thinking): a thinking block "holds a summary or no text, never the raw thinking", plus a signature, "an encrypted copy of the full thinking".
- Gemini: each thought step carries an encrypted signature and an optional summary.

**Reasoning must be passed back during tool use.** In an [agent loop](../05-capabilities/tool-use-and-function-calling.md), the model reasons, calls a tool, and then needs its earlier reasoning to make sense of the result.

- OpenAI: pass back the reasoning items returned with the function calls along with the tool outputs. In stateless use these arrive in encrypted form.
- Anthropic: send thinking blocks back unchanged, "even the empty ones". The model can also think again after each tool result, which Anthropic calls interleaved thinking.

**Structured output applies after the thinking.** A schema constrains the final answer and leaves the reasoning free. See [structured output](structured-output-and-constrained-decoding.md).

**Open models write their reasoning as ordinary text** between special markers. The serving engine separates it from the answer; [vLLM](https://docs.vllm.ai/en/latest/features/structured_outputs/), for example, uses a reasoning parser chosen to suit the model.

## Voting and verifying, simulated

This is a **simulation, not a real model**. Each "attempt" is a random draw from a fixed set of answer probabilities. It isolates one question: given how a model's answers are distributed, what do voting and verification do?

```python
import numpy as np

# A SIMULATION, not a real model. Each "sample" is one independent attempt at a question.
# Answer 0 is the correct one; the other entries are different wrong answers.
CASES = {
    "A: errors scattered    ": [0.40, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    "B: popular wrong answer": [0.30, 0.45, 0.05, 0.05, 0.05, 0.05, 0.05],
}
TRIALS = 20_000
rng = np.random.default_rng(0)

print("case                       n   one sample   majority vote   any sample correct   1-(1-p)^n")
for name, probs in CASES.items():
    p = probs[0]
    for n in (1, 5, 15, 40):
        samples = rng.choice(len(probs), size=(TRIALS, n), p=probs)        # TRIALS questions, n attempts each
        counts = np.stack([(samples == a).sum(axis=1) for a in range(len(probs))], axis=1)
        counts = counts + rng.random(counts.shape) * 0.01                  # break ties at random
        vote = (counts.argmax(axis=1) == 0).mean()                         # self-consistency
        any_correct = (samples == 0).any(axis=1).mean()                    # best-of-n with a perfect verifier
        print(f"{name}  {n:3d}   {p:10.2f}   {vote:13.3f}   {any_correct:18.3f}   {1 - (1 - p) ** n:9.3f}")
```

Output:

```
case                       n   one sample   majority vote   any sample correct   1-(1-p)^n
A: errors scattered        1         0.40           0.392                0.392       0.400
A: errors scattered        5         0.40           0.595                0.920       0.922
A: errors scattered       15         0.40           0.863                1.000       1.000
A: errors scattered       40         0.40           0.990                1.000       1.000
B: popular wrong answer    1         0.30           0.299                0.299       0.300
B: popular wrong answer    5         0.30           0.311                0.832       0.832
B: popular wrong answer   15         0.30           0.250                0.995       0.995
B: popular wrong answer   40         0.30           0.140                1.000       1.000
```

Walking through it:

1. **`CASES`** defines two imaginary questions. Answer 0 is correct. In case A the model is right 40% of the time and its mistakes are spread evenly over six wrong answers. In case B it is right 30% of the time and one particular wrong answer comes up 45% of the time.
2. **`samples`** draws `n` attempts for each of 20,000 trials.
3. **`counts`** tallies how often each answer appeared in a trial. The tiny random number added to each count breaks ties at random.
4. **`vote`** is self-consistency: the fraction of trials where the most common answer is the correct one.
5. **`any_correct`** is the fraction of trials where at least one attempt was correct. This is coverage: what best-of-N would score with a perfect verifier.
6. **The last column** is the formula for coverage with independent attempts, $1 - (1 - p)^n$. It matches the simulation.

Reading the output:

- **Case A, voting works.** A model that is right only 40% of the time reaches 99% with 40 votes. It does not need to be right most of the time. It needs the right answer to be the most common one.
- **Case B, voting backfires.** Accuracy falls from 30% to 14% as votes are added. Voting amplifies whatever answer is most frequent, and here that is a wrong one.
- **Coverage climbs in both cases.** With 15 attempts, a correct answer is almost always somewhere in the set. Only a verifier can turn that into a correct final answer.

This is the pattern Brown et al. measured on real models: coverage keeps rising while voting stalls.

One caveat: the simulation assumes attempts are independent. Real samples from one model share its blind spots, which is closer to case B than case A.

![Animation: two tallies of sampled answers filling up: in case A the right answer pulls ahead, in case B a popular wrong answer overtakes it](../../visuals/gifs/theory/04-generation/self-consistency-voting.gif)

Animation: cases A and B side by side. Each sample adds one block to the column of the answer it gave. The figure under each panel is the simulation's accuracy for a majority vote over 1, 5, 15 and 40 samples: it climbs from 0.392 to 0.990 in case A and falls from 0.299 to 0.140 in case B. Those figures are averages over 20,000 questions. The tallies show a single illustrative question, drawn from the same probabilities; in case B its right answer leads after five samples and is overtaken later. Source: [reasoning_models_and_test_time_compute.py](../../visuals/src/theory/04-generation/reasoning_models_and_test_time_compute.py).

## When thinking helps, and when it does not

**It helps most on maths and symbolic problems.** [Sprague et al. (2024)](https://arxiv.org/abs/2409.12183) analysed over 100 papers and ran 20 datasets across 14 models. Chain of thought gave strong benefits "primarily on tasks involving math or logic". On a broad knowledge benchmark, answering directly was almost as accurate, unless the question or the response contained an equals sign.

**It does not supply missing knowledge.** If the model does not know a fact, reasoning cannot produce it. That calls for [retrieval](../05-capabilities/retrieval-augmented-generation.md) or a [tool](../05-capabilities/tool-use-and-function-calling.md).

**Longer is not the same as better.** [Ballon et al. (2026)](https://www.nature.com/articles/s41598-026-50923-2) compared reasoning-chain length across model generations on Olympiad-level maths.

- The newer model was more accurate without using longer chains than the older one.
- Within every model, accuracy generally declined as chains grew, even after controlling for question difficulty.
- One reading (mine): a long chain is often a sign that the model is struggling, not a cause of success.

**Forcing more thought gives modest gains.** [Muennighoff et al. (2025)](https://arxiv.org/abs/2501.19393) extended a model's thinking by appending the word "Wait" each time it tried to stop. This raised one maths score from 50% to 57%, often by prompting the model to double-check its work.

**There are limits that more budget does not move.** [Shojaee et al. (2025)](https://arxiv.org/abs/2506.06941), in "The Illusion of Thinking", report three regimes on puzzles of adjustable complexity:

- Low complexity: standard models did better than reasoning models.
- Medium complexity: reasoning models had the advantage.
- High complexity: both collapsed, and reasoning effort declined past a certain point despite unused token budget.

A sensible default follows: use low effort for lookups, extraction and simple formatting, and raise it for multi-step problems where an error early on would spoil the result.

## Is the written reasoning the real reasoning?

A chain of thought is text the model produced. It is not a recording of the computation inside the network. **Faithfulness** is the degree to which the stated reasoning reflects what actually drove the answer.

The evidence that it often does not:

- [Turpin et al. (2023)](https://arxiv.org/abs/2305.04388) biased models towards wrong answers, for example by rearranging the examples so the answer was always "(A)". Accuracy dropped by as much as 36%, and the written explanations rationalised the biased answer without mentioning the bias.
- [Lanham et al. (2023)](https://arxiv.org/abs/2307.13702) edited the reasoning mid-way to see whether the answer changed. Larger, more capable models produced less faithful reasoning on most tasks studied.
- [Chen et al. (2025)](https://arxiv.org/abs/2505.05410) gave reasoning models hints and checked whether the reasoning admitted to using them. The reveal rate was often below 20%. Overall scores were 25% for one model and 39% for another.

**Why it matters: monitoring.** If a model works through its plans in readable text, that text can be checked for signs of misbehaviour before the model acts. **Monitorability** is how well a model's behaviour can be checked by reading its reasoning.

- [Korbak et al. (2025)](https://arxiv.org/abs/2507.11473), a multi-author position paper, call this "a new and fragile opportunity". They note that monitoring is imperfect, and recommend that developers consider how their decisions affect it.
- ["Monitoring Monitorability"](https://proceedings.mlr.press/v306/guan26h.html) (Guan et al., 2026) found that monitoring the chain of thought outperforms monitoring actions alone, and that longer chains are typically more monitorable.
- [MonitorBench](https://arxiv.org/abs/2603.28590) (Wang et al., 2026) found that monitorability is higher when the relevant factor must shape the intermediate reasoning, and that most models tested could deliberately reduce it under stress-test prompts when it need not.

The two views fit together. Reasoning that the model needs in order to solve the problem tends to appear in the text. A factor that merely nudges the final answer may never be mentioned.

This is also part of why raw reasoning is hidden. OpenAI's stated position is that for monitoring to work the model must be free to express its thoughts unaltered, so the raw chain is not trained to comply with policies and is not shown to users.

## Reasoning without words

Reasoning in text has a cost: every thought is squeezed through the choice of a single token.

[Coconut](https://arxiv.org/abs/2412.06769) (Hao et al., 2024) removes that step.

- Normally the model's final hidden state is turned into a token, and the token's embedding becomes the next input.
- Coconut skips the token. It feeds the hidden state straight back in as the next input embedding, a "continuous thought".
- The authors report that one continuous thought can encode several alternative next steps at once, which allows something like a breadth-first search.

The trade-off is direct. Reasoning that never becomes text cannot be read, so the monitoring opportunity above disappears. It is an example of the kind of development decision Korbak et al. ask developers to weigh.

## Prompting a reasoning model

Advice written for older models can be counterproductive here.

- **Do not add "think step by step".** OpenAI's [guidance](https://developers.openai.com/api/docs/guides/reasoning-best-practices) says to avoid it, since these models already reason internally.
- **State the goal, the constraints and the output format.** Do not script every intermediate step.
- **Say what "done" means** for long tasks, and how the model should check its work.
- **Try without examples first,** then add a few if needed.
- **Use the effort setting, not the prompt, to control depth.** Anthropic describes effort as "the main control".
- **Measure.** Compare answer quality, output tokens and latency at two effort levels on your own task before settling on one.

## Trade-offs

| Approach | Gain | Cost |
|---|---|---|
| Direct answer | Fastest and cheapest | Weak on multi-step problems |
| Prompted chain of thought | Works on any model | More output tokens; depends on the prompt |
| Self-consistency | No training or verifier needed | Cost multiplied by the number of samples; needs comparable answers; amplifies popular errors |
| Best-of-N with a verifier | Turns coverage into accuracy | Only as good as the verifier |
| Step-level search | Efficient on hard problems | Needs a step-level verifier; complex to build |
| Trained reasoning model | Largest gains on hard problems; simple to use | Hidden token cost; slow first token; little benefit on easy tasks |
| Higher effort setting | Better on hard tasks | Diminishing returns; more tokens and latency |
| Latent reasoning | Potentially more efficient | Not readable; still research |

## Common confusions

- **A reasoning model is not a different architecture.** It is a transformer trained to produce reasoning tokens before its answer.
- **Thinking tokens are ordinary generated tokens.** They are sampled one at a time, fill the context window and are billed as output.
- **A reasoning summary is not the reasoning.** It is a separate, shortened account.
- **The written reasoning is not a guaranteed explanation.** It can omit what actually drove the answer.
- **More thinking is not always better.** Returns diminish, and on simple tasks there may be none.
- **Self-consistency is not a verifier.** It finds the most common answer, which is not always the right one.
- **Coverage is not accuracy.** Having a correct answer among the samples is useless without a way to identify it.
- **Test-time compute does not teach the model anything.** Nothing is stored. The next request starts from the same weights.
- **Two different things are called beam search.** One searches over tokens by probability; the other searches over reasoning steps by verifier score.

## Related concepts

- [Reinforcement learning for reasoning](../03-training/reinforcement-learning-for-reasoning.md): how reasoning models are trained
- [Decoding and sampling](decoding-and-sampling.md): where the variety between samples comes from
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md): chain-of-thought prompts
- [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md): reasoning between tool calls
- [Structured output and constrained decoding](structured-output-and-constrained-decoding.md): constraining the answer after the thinking
- [Scaling laws](../03-training/scaling-laws.md): the training-time side of buying quality
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md): reading a model's activations instead of its written reasoning
- [Attribution graphs](../06-interpretability/attribution-graphs.md): tracing whether a model really performs the steps it writes down
- [Benchmarks and their failure modes](../07-evaluation/benchmarks-and-their-failure-modes.md): how to read the benchmark numbers quoted for reasoning models
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): why reading a model's reasoning can catch misbehaviour but cannot rule it out
- [Model routing and cascades](../../hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md): choosing how much model to use per request.

## Sources

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (Wei et al., 2022)
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) (Kojima et al., 2022)
- [Least-to-Most Prompting Enables Complex Reasoning in Large Language Models](https://arxiv.org/abs/2205.10625) (Zhou et al., 2022)
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (Wang et al., 2022)
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) (Yao et al., 2023)
- [Towards Revealing the Mystery behind Chain of Thought: A Theoretical Perspective](https://arxiv.org/abs/2305.15408) (Feng et al., 2023)
- [The Expressive Power of Transformers with Chain of Thought](https://arxiv.org/abs/2310.07923) (Merrill and Sabharwal, 2023)
- [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) (Snell et al., 2024)
- [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) (Brown et al., 2024)
- [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (OpenAI, 2024)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) (DeepSeek-AI, 2025)
- [Claude's extended thinking](https://www.anthropic.com/news/visible-extended-thinking) (Anthropic, 2025)
- [Reasoning models guide](https://developers.openai.com/api/docs/guides/reasoning) and [reasoning best practices](https://developers.openai.com/api/docs/guides/reasoning-best-practices) (OpenAI, read December 2026)
- [Thinking](https://platform.claude.com/docs/en/build-with-claude/thinking), [adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking) and [extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) (Anthropic, read December 2026)
- [Thinking](https://ai.google.dev/gemini-api/docs/thinking) (Google Gemini API, read December 2026)
- [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) (Muennighoff et al., 2025)
- [To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning](https://arxiv.org/abs/2409.12183) (Sprague et al., 2024)
- [The relationship between reasoning and performance in large language models: o3 (mini) thinks harder, not longer](https://www.nature.com/articles/s41598-026-50923-2) (Ballon, Algaba and Ginis, 2026)
- [The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity](https://arxiv.org/abs/2506.06941) (Shojaee et al., 2025)
- [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388) (Turpin et al., 2023)
- [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702) (Lanham et al., 2023)
- [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (Chen et al., 2025)
- [Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety](https://arxiv.org/abs/2507.11473) (Korbak et al., 2025)
- [Monitoring Monitorability](https://proceedings.mlr.press/v306/guan26h.html) (Guan et al., 2026)
- [MonitorBench: A Comprehensive Benchmark for Chain-of-Thought Monitorability in Large Language Models](https://arxiv.org/abs/2603.28590) (Wang et al., 2026)
- [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769) (Hao et al., 2024)
