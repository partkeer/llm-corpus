# Preference and alignment tuning (RLHF, DPO)

## In one sentence

Preference tuning teaches a model which of several possible answers people would rather receive, using comparisons ("A is better than B") instead of single correct answers.

## Why it matters

- For most requests there is no single right answer to copy. But people can reliably say which of two answers they prefer.
- [Instruction tuning](instruction-tuning-and-chat-templates.md) teaches a model to respond. Preference tuning shapes how: helpful, honest, appropriately cautious.
- It is the main training-time tool for aligning a model's behaviour with what its developers intend.

## Where it sits in the pipeline

| Stage | Data | What it teaches |
|---|---|---|
| Pretraining | Raw text | Language and knowledge |
| Instruction tuning (SFT) | Prompts with good responses | To answer requests |
| Preference tuning | Pairs of responses with a preferred one marked | Which answers are better |

## Why comparisons instead of demonstrations

- Writing an ideal answer is slow and needs expertise. Choosing between two takes seconds.
- A demonstration says "this is acceptable". A comparison also says what is worse, which demonstrations never show.
- The model is optimising a judgement rather than copying, so in principle it is not capped at the quality of the demonstrations.

The idea predates LLMs. [Christiano et al. (2017)](https://arxiv.org/pdf/1706.03741) trained game-playing and robot-simulation agents by showing people pairs of short clips and asking which was better. A simulated robot learned to do backflips from about 900 such comparisons, in under an hour of human time.

## RLHF: the three-step recipe

Reinforcement learning from human feedback, as applied to language models by [InstructGPT (Ouyang et al., 2022)](https://arxiv.org/pdf/2203.02155):

![Diagram: two rows. In RLHF, demonstrations make a starting model, which is copied to the model being tuned; rankings make a reward model; the tuned model sends answers to the reward model and gets scores back, many times. In DPO, the same rankings, as pairs, go directly to the model being tuned. In both rows a dashed leash ties the tuned model to the starting model](../../visuals/diagrams/theory/03-training/rlhf-and-dpo.svg)

Diagram: RLHF turns people's rankings into a judge, the reward model (yellow), and then tunes the model against its scores. DPO, described in the next section, has no judge: the same rankings go straight into the training loss. In both, the leash is a penalty for drifting from the starting model. Left out: the ranked answers are themselves written by a model, usually the starting one. Source: [preference_and_alignment_tuning_diagrams.py](../../visuals/src/theory/03-training/preference_and_alignment_tuning_diagrams.py).

### Step 1. Supervised fine-tuning

Fine-tune the pretrained model on human-written demonstrations (about 13,000 prompts). This gives a reasonable starting assistant.

### Step 2. Train a reward model

1. For each prompt, sample several responses from the model.
2. Human labellers rank them.
3. Train a separate model, the **reward model**, to output one number per response such that preferred responses score higher.

The loss for one comparison, where $y_w$ was preferred to $y_l$:

$$\text{loss} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

In words: $\sigma$ squashes the score gap into a probability between 0 and 1. The loss is small when the reward model scores the preferred answer well above the other. This form of preference model is known as Bradley-Terry.

InstructGPT used 33,000 prompts for this step.

### Step 3. Optimise the model against the reward model

1. The model (now called the **policy**) generates a response to a prompt.
2. The reward model scores it.
3. The policy's weights are adjusted to make high-scoring responses more likely, using an algorithm called PPO.

This is reinforcement learning: the model learns from the scores of its own outputs, not from target text.

### What PPO does

[Proximal Policy Optimisation (Schulman et al., 2017)](https://arxiv.org/pdf/1707.06347) is a way of taking improvement steps without letting the policy change too much at once.

- It tracks the ratio between the new and old policy's probability for each generated token.
- It **clips** that ratio to a narrow band, for example 0.8 to 1.2. Beyond the band, there is no further reward for moving.
- The result is a sequence of small, safe updates.

### The leash

A reward model is an imperfect stand-in for human judgement. Optimised hard enough, the policy finds responses that score well but are not actually good. This is **reward hacking**.

InstructGPT's defence is a penalty for straying from the Step 1 model: a KL-divergence term, which measures how different the new policy's token probabilities are from the original's.

## DPO: the same goal without the machinery

RLHF has many moving parts: a reward model, sampling during training, and a reinforcement learning algorithm that is sensitive to settings.

[Direct Preference Optimisation (Rafailov et al., 2023)](https://arxiv.org/pdf/2305.18290) reaches the same objective with one ordinary loss function.

### The insight

The RLHF objective (maximise reward while staying close to a reference model) has a known exact solution. Rearranging that solution expresses the reward in terms of the policy itself:

$$r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{ref}(y \mid x)} + \text{a term that depends only on the prompt}$$

In words: the implied reward of a response is how much more likely the tuned model makes it than the reference model did.

Substitute this into the reward-model loss from Step 2. The prompt-only term cancels, leaving:

$$L_{DPO} = -\log \sigma\left(\beta \left[\log\frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}\right]\right)$$

| Symbol | Meaning |
|---|---|
| $\pi_\theta$ | The model being trained |
| $\pi_{ref}$ | A frozen copy of the starting model, usually the SFT model |
| $y_w$, $y_l$ | The preferred and rejected responses |
| $\beta$ | How tightly to stay near the reference (0.1 by default in the paper) |

No reward model. No sampling. Just two forward passes per example through each of the two models.

### In code

```python
import numpy as np

def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    gain_w = logp_w - ref_logp_w            # how much more likely the model makes the preferred answer
    gain_l = logp_l - ref_logp_l            # ...and the rejected answer, relative to the frozen reference
    margin = beta * (gain_w - gain_l)
    return -np.log(1 / (1 + np.exp(-margin)))   # -log sigmoid(margin)

print(dpo_loss(-20.0, -20.0, -20.0, -20.0).round(3))   # 0.693: model = reference, no preference learned yet
print(dpo_loss(-15.0, -25.0, -20.0, -20.0).round(3))   # 0.313: preferred answer up, rejected down
print(dpo_loss(-25.0, -15.0, -20.0, -20.0).round(3))   # 1.313: moved the wrong way
```

Walking through it:

1. **Inputs** are log-probabilities of whole responses: the sum of the log-probabilities of their tokens.
2. **`gain_w` and `gain_l`** measure movement relative to the reference, not absolute probability.
3. **At the start** the model equals the reference, both gains are zero, and the loss is $\ln 2 = 0.693$: a coin flip.
4. **Raising the preferred response and lowering the rejected one** reduces the loss. Doing the opposite increases it.

### How it compares

In the DPO paper's tests, it matched or beat PPO. On a summarisation task it reached a win rate of about 61%, against 57% for PPO.

| | RLHF with PPO | DPO |
|---|---|---|
| Separate reward model | Yes | No |
| Generates text during training | Yes | No; uses a fixed dataset of pairs |
| Training style | Reinforcement learning | Ordinary supervised loss |
| Stability and cost | Sensitive and expensive | Simpler and cheaper |
| Can score fresh outputs as the model changes | Yes | No; limited to the pairs collected beforehand |

A typical open recipe now chains the stages: [Tülu 3](https://arxiv.org/pdf/2411.15124) uses supervised fine-tuning, then DPO, then a final reinforcement learning stage on checkable tasks.

## Feedback from a model instead of people

Human labels are slow and expensive. [Constitutional AI (Bai et al., 2022)](https://arxiv.org/pdf/2212.08073) replaces some of them with a model's own judgements, guided by a written list of principles (the "constitution").

1. **Supervised stage.** The model answers difficult prompts, critiques its own answers against a principle, and rewrites them. A model is fine-tuned on the rewrites.
2. **Reinforcement stage.** A model is shown pairs of responses and asked which better follows the principles. Those AI-made comparisons train the preference model used for RL.

In that paper, AI-generated labels replaced human ones for harmlessness, while human labels were still used for helpfulness. The resulting models were rated more harmless than those trained on human feedback alone, and rarely evasive.

## Limits and risks

| Issue | Detail |
|---|---|
| Whose preferences? | InstructGPT's authors state plainly that the model is aligned to their labellers and researchers, not to human values in general |
| Labellers disagree | Their labellers agreed with each other about 73% of the time |
| Reward hacking | Optimising a learned reward too hard yields outputs that score well and read badly |
| Not a safety guarantee | The same paper notes the tuned models still invent facts and will follow harmful instructions |
| Over-caution | A model can learn that declining to answer is a safe way to score well. Constitutional AI lists being "virtually never evasive" as a result worth reporting. |

## Common confusions

- **RLHF is the overall recipe; PPO is one algorithm inside it.** DPO replaces the reward model and PPO, but still learns from human preferences.
- **The reward model is not the final model.** It is a judge used during training and then set aside.
- **DPO involves no reinforcement learning,** despite pursuing the same objective.
- **"Alignment" here is narrow.** It means matching the preferences expressed in the training comparisons.
- **Preference tuning adds little knowledge.** It reshapes which of the model's possible answers come out.

## Related concepts

- [Instruction tuning and chat templates](instruction-tuning-and-chat-templates.md)
- [Reinforcement learning for reasoning](reinforcement-learning-for-reasoning.md)
- [Fine-tuning and PEFT](fine-tuning-and-peft.md)
- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Catastrophic forgetting](catastrophic-forgetting.md)
- [Human and model-graded evaluation](../07-evaluation/human-and-model-graded-evaluation.md): pairwise preferences used to rank models, and model judges
- [Alignment failure modes](../08-safety/alignment-failure-modes.md): what training on human feedback gets wrong, starting with sycophancy

## Sources

- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/pdf/1706.03741) (Christiano et al., 2017)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/pdf/1707.06347) (Schulman et al., 2017)
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/pdf/2203.02155) (Ouyang et al., 2022)
- [Direct Preference Optimization](https://arxiv.org/pdf/2305.18290) (Rafailov et al., 2023)
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/pdf/2212.08073) (Bai et al., 2022)
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/pdf/2411.15124) (Lambert et al., 2024)
