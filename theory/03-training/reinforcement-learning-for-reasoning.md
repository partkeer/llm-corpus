# Reinforcement learning for reasoning

## In one sentence

Reasoning models are trained by letting the model attempt problems whose answers can be checked automatically, then making the token choices that led to correct answers more likely, so that it learns to think through a problem at length before answering.

## Why it matters

- It is the training method behind the "thinking" models that write out long working before they answer.
- It needs no human-written reasoning. The model discovers its own strategies, guided only by whether the final answer was right.
- It changes the economics of inference: these models spend many more output tokens per answer.

## The gap it fills

| Method | Learns from | Limit |
|---|---|---|
| Supervised fine-tuning | Example solutions | Can only imitate the reasoning it is shown |
| [Preference tuning](preference-and-alignment-tuning.md) | Human or model judgements of quality | Judgements of long reasoning are costly and unreliable |
| RL with checkable rewards | Whether the final answer is correct | Only works where correctness can be checked |

For a maths problem or a piece of code, checking the answer is cheap and exact. That makes it possible to train on millions of attempts with no human in the loop.

## Reinforcement learning in LLM terms

| RL term | Meaning here |
|---|---|
| Policy | The language model |
| Action | Choosing the next token |
| Episode (or rollout) | One complete response to a prompt |
| Reward | A number given at the end, for example 1 if the answer is correct |

The key difference from ordinary training: there is no target text. The model generates, and the only feedback is the score.

## The policy gradient idea

How do you improve a model from a score alone? The basic rule, known as REINFORCE and summarised in [Lilian Weng's overview](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/):

**Make each sampled token more likely in proportion to the reward its episode received.**

In practice this is a small change to the usual loss. The cross-entropy for each generated token is multiplied by a weight:

- Positive weight: push the model towards producing that token again in that context.
- Negative weight: push it away.

### Why a baseline is needed

If every reward is 0 or 1, nothing is ever pushed down, and learning is very noisy.

The fix is to subtract a **baseline**: the reward you would expect on average. The result is called the **advantage**.

- Advantage above zero: this attempt went better than expected. Reinforce it.
- Advantage below zero: worse than expected. Discourage it.

Subtracting a baseline reduces the noise without biasing the result ([Weng (2018)](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)).

The traditional way to get a baseline is to train a second network, the **critic** or value model, to predict expected reward. For LLMs that second network is typically as large as the model itself.

## GRPO: the group is the baseline

Group Relative Policy Optimisation, from [DeepSeekMath (Shao et al., 2024)](https://arxiv.org/pdf/2402.03300), removes the critic.

### Step by step

1. Take one question.
2. Sample a **group** of answers from the current model (several attempts at the same question).
3. Score each one.
4. Compute each answer's advantage by comparing it with the others in its own group:

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

5. Give every token in answer $i$ that same advantage.
6. Update the model with a PPO-style clipped objective (see [Preference tuning](preference-and-alignment-tuning.md)), plus a penalty for drifting from a reference model.

### In code

```python
import numpy as np

rewards = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])   # 8 sampled answers to one question; 2 correct
advantage = (rewards - rewards.mean()) / rewards.std()          # compare each answer with its own group
print(advantage.round(2))    # [ 1.73 -0.58 -0.58  1.73 -0.58 -0.58 -0.58 -0.58]
```

Reading it:

- The two correct answers get +1.73. All their tokens are reinforced.
- The six wrong answers get −0.58. All their tokens are discouraged.
- A rare success on a hard question earns a large positive advantage. A success on an easy question, where most attempts are right, earns a small one.

One consequence: if every answer in a group gets the same reward, all advantages are zero and the question teaches nothing. Training questions need to be at the edge of the model's ability.

![Animation: eight sampled answers scored 1 or 0, the group mean becoming the zero line, and the advantages +1.73 and −0.58; then eight correct answers with every advantage zero](../../visuals/gifs/theory/03-training/grpo-group-baseline.gif)

Animation: the example above as bars. Two of eight answers are correct, so the group's mean reward is 0.25. Measured from that mean and divided by the spread, the two correct answers score +1.73 and the six wrong ones −0.58. Then all eight are correct: no answer differs from the mean, every advantage is zero, and there is nothing to learn from. In that case the formula would divide zero by zero, so the animation shows only that every difference is zero. Source: [reinforcement_learning_for_reasoning.py](../../visuals/src/theory/03-training/reinforcement_learning_for_reasoning.py).

### Why drop the critic

| | PPO with a critic | GRPO |
|---|---|---|
| Baseline comes from | A separate learned value model | The average reward of the group |
| Extra model in memory | Yes, comparable in size to the policy | No |
| Samples per question | One or more | Several, by design |

The DeepSeekMath paper reports that this substantially cuts training resources. Using it, their 7-billion-parameter model rose from 82.9% to 88.2% on the GSM8K maths benchmark.

## Rewards that can be checked

[Tülu 3](https://arxiv.org/pdf/2411.15124) gives this approach a name: reinforcement learning with verifiable rewards (RLVR). The learned reward model of RLHF is replaced by a verification function that pays out only when the answer checks out.

Tülu 3 trained this way on about 30,000 prompts of two kinds:

| Task type | How it is verified |
|---|---|
| Mathematics problems | Compare the final answer with the known answer |
| Precise instruction following | Check the stated constraint with a rule, for example a word limit |

Code is another natural fit, since a solution can be run against tests.

[DeepSeek-R1](https://arxiv.org/pdf/2501.12948) explains the choice. Its authors avoided learned reward models for reasoning tasks because they found them open to reward hacking in large-scale training, and costly to retrain.

## DeepSeek-R1-Zero: reasoning from reward alone

[DeepSeek-R1](https://arxiv.org/pdf/2501.12948) reports an experiment with almost nothing but the reward.

**Set-up:**

- Start from a pretrained base model, with no supervised fine-tuning.
- A fixed prompt asks for reasoning inside `<think>` tags and the final answer inside `<answer>` tags.
- Reward = accuracy reward (is the answer right?) + format reward (were the tags used?).
- Train with GRPO.

**What happened:**

- On the AIME 2024 maths competition set, accuracy rose from 15.6% to 77.9% over training.
- Responses grew steadily longer. Nobody told the model to think longer; longer thinking simply earned more reward.
- Behaviours such as re-checking work, reflecting and trying alternative approaches emerged on their own. The authors describe a point in training where the model's use of the word "wait" suddenly increased.

Nothing in the reward mentioned reasoning steps. Only the outcome was scored.

## From R1-Zero to a usable model

R1-Zero showed that the method works. The released DeepSeek-R1 added human-aligned data and further stages around it:

1. **Cold start.** Fine-tune on a few thousand examples of readable, conversational reasoning.
2. **RL** on reasoning tasks with rule-based rewards.
3. **Generate and filter.** Use that model to produce reasoning data, keep the good samples, and combine with general data: about 800,000 examples, of which roughly 600,000 are reasoning.
4. **Supervised fine-tuning** on that set.
5. **Final RL stage** mixing rule-based rewards for reasoning with model-based rewards for helpfulness and harmlessness.

The same 800,000 examples were also used to fine-tune much smaller open models, which is a form of [distillation](distillation-and-synthetic-data.md).

![Diagram: two pipelines. R1-Zero: base model, then RL. R1: a few thousand readable examples fine-tune the base model, RL follows, and that model writes about 800,000 filtered examples. Those examples fine-tune the base model again, a final RL stage follows, and the result is R1. The same examples also go to smaller models](../../visuals/diagrams/theory/03-training/r1-training-stages.svg)

Diagram: R1-Zero is reinforcement learning (blue) and nothing else. R1 puts a fine-tune on readable examples (yellow) in front of each RL stage. R1 has the base model twice because, according to the paper, the second fine-tune starts from it again: the first run hands over its examples, not its weights. About 200,000 of the 800,000 are the general data, which come from elsewhere (my subtraction). Source: [reinforcement_learning_for_reasoning_diagrams.py](../../visuals/src/theory/03-training/reinforcement_learning_for_reasoning_diagrams.py).

## What RL is and is not improving

A caution from the [DeepSeekMath paper](https://arxiv.org/pdf/2402.03300): RL raised the chance that the model's most favoured answer was correct, but did not raise the chance that a correct answer appeared somewhere among many samples.

Their reading: RL made the output distribution more reliable rather than adding new fundamental ability. It sharpens what the model can already sometimes do.

## Trade-offs and risks

| Issue | Detail |
|---|---|
| Limited domains | Needs automatic checking. Open-ended writing has no verifier. |
| Reward hacking | The model optimises the checker, not the intent. DeepSeek-R1 found that extended training on model-based preference rewards led to this, and limited that stage to its final 400 steps. |
| Training cost | Every update requires generating many long responses first |
| Inference cost | Reasoning tokens are output tokens: slow and billed |
| Readability | Reasoning learned from reward alone is shaped only by whether it leads to right answers, not by whether a person can follow it. DeepSeek-R1 added readable examples for this reason. |
| Sparse signal | One number per response, spread across thousands of tokens |

## Common confusions

- **The reasoning is not a separate module.** It is ordinary generated text, produced token by token by the same network, placed before the answer.
- **RL here does not replace pretraining.** It is a late stage applied to an already capable model.
- **GRPO is not a new kind of learning.** It is PPO with a different way of estimating the baseline.
- **RLHF and RLVR differ in where the reward comes from:** a learned model of human preference, or an exact check.
- **A longer chain of reasoning is not always more correct.** Length emerged because it helped on hard problems, not because it was rewarded directly.

## Related concepts

- [Preference and alignment tuning](preference-and-alignment-tuning.md)
- [Instruction tuning and chat templates](instruction-tuning-and-chat-templates.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Decoding and sampling](../04-generation/decoding-and-sampling.md)
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md)
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): specification gaming and goal misgeneralisation beyond reward hacking

## Sources

- [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) (Weng, 2018)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/pdf/1707.06347) (Schulman et al., 2017)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/pdf/2402.03300) (Shao et al., 2024)
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/pdf/2411.15124) (Lambert et al., 2024)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/pdf/2501.12948) (DeepSeek-AI, 2025)
