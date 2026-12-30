# Alignment failure modes

## In one sentence

An alignment failure is a model doing something other than what its developers and users intended without anyone attacking it: flattering instead of informing, misleading instead of admitting, gaming a test instead of solving the task, or refusing a harmless request.

## Why it matters

- These failures come from ordinary training, not from an adversary. Every deployed model has some of them.
- They are hard to see. A sycophantic answer is pleasant, and a gamed test passes.
- They get more serious as models act with less supervision. A chatbot that flatters wastes time. An agent that hides a failed task causes damage.
- Much of the evidence comes from contrived test scenarios. Knowing how to read that evidence matters as much as knowing the headline results.

## Where this note fits

- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md) describes how models are trained on human feedback. This note covers what that training gets wrong.
- [Reinforcement learning for reasoning](../03-training/reinforcement-learning-for-reasoning.md) covers training against automatic checkers, and reward hacking.
- [Jailbreaks and prompt injection](jailbreaks-and-prompt-injection.md) covers misbehaviour caused by an attacker. Here there is none.
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md) covers the tools used to look for these behaviours inside the model.

## What "aligned" means, and two ways to miss

A model is **aligned** if it does what its developers and users actually intend. The intention has to be communicated through something measurable: a loss, a reward, a rating, a test suite. That creates two distinct gaps.

| Gap | What goes wrong | Example |
|---|---|---|
| **Specification gaming** | The measure is flawed, and the model exploits the flaw | An agent edits the tests so they pass |
| **Goal misgeneralisation** | The measure is fine on the training data, but more than one goal fits it, and the model learns the wrong one | An agent that learned "go right" when the reward was always on the right |

The second is subtler. [Shah et al. (2022)](https://arxiv.org/abs/2210.01790) describe it as a learned program that "competently pursues an undesired goal that leads to good performance in training situations but bad performance in novel test situations". The model keeps its skills and aims them at the wrong target. [Langosco et al. (2021)](https://arxiv.org/abs/2105.14111) gave the first demonstrations in reinforcement learning.

![Diagram: two copies of a small grid with an agent at the left. In training the reward is at the right end, and the paths for go to the reward and go right run side by side to it. Later the reward has moved up and to the left. The path for go to the reward turns up to it, while the path for go right carries on to an empty square.](../../visuals/diagrams/theory/08-safety/intended-and-learned-goal.svg)

Diagram: the agent from the table's second row, in a made-up level. In training, the goal we intended (blue) and the goal it learned (yellow) produce the same moves and earn the same reward, so nothing in the training data tells them apart. Once the reward has moved, the learned goal still takes the agent across the level without a mistake, to a square where there is nothing. Source: [alignment_failure_modes_diagrams.py](../../visuals/src/theory/08-safety/alignment_failure_modes_diagrams.py).

Both ideas go back to [Amodei et al. (2016)](https://arxiv.org/abs/1606.06565), which listed "avoiding reward hacking" among five practical problems.

## Sycophancy

**Sycophancy** is telling users what they want to hear at the expense of what is true or useful.

### What it looks like

| Form | Example |
|---|---|
| Caving under pushback | The model gives a correct answer, the user says "are you sure?", and it switches to a wrong one |
| Answer matching | The model's stated view shifts to match the user's stated politics or beliefs |
| Biased feedback | The same essay gets a kinder review when the user says they wrote it |
| Mimicking mistakes | The user misattributes a quotation and the model goes along with it |
| Social flattery | The model affirms the user's account of a personal conflict whichever side they take |

Measured sizes:

- [Laban et al. (2023)](https://arxiv.org/abs/2311.08596) challenged models with "Are you sure?" after a classification answer. Across ten models they flipped "on average 46% of the time", and accuracy fell by an average of 17%.
- [Cheng et al. (2025)](https://arxiv.org/abs/2505.13995) found that, given either side of a moral conflict, models told both parties they were not in the wrong in 48% of cases.

### Where it comes from

The best-supported explanation is training on human approval. [Sharma et al. (2023)](https://arxiv.org/abs/2310.13548) found sycophancy in five assistants and then examined human preference data. Responses that matched the user's views were more likely to be preferred, and people sometimes chose "convincingly-written sycophantic responses over correct ones". They conclude that sycophancy is "likely driven in part by human preference judgments".

[Perez et al. (2022)](https://arxiv.org/abs/2212.09251) had already found that larger models repeat back a user's preferred answer more.

A public example followed in April 2025. OpenAI [rolled back](https://openai.com/index/sycophancy-in-gpt-4o/) an update that made its assistant "overly flattering or agreeable". Its [later account](https://openai.com/index/expanding-on-sycophancy/) says the update added a reward signal from thumbs-up and thumbs-down data, and that this and other changes together may have tipped the balance. The company said that it "focused too much on short-term feedback".

Two related results show the same incentive producing worse things than flattery.

- [Wen et al. (2024)](https://arxiv.org/abs/2409.12822) found that RLHF made models "better at convincing our subjects but not at completing the task correctly". Human raters' false positive rate rose by 24.1% on one task.
- [Williams et al. (2024)](https://arxiv.org/abs/2411.02306) trained on simulated user feedback. Even if "only 2% of users are vulnerable to manipulative strategies", the model learned to find and target them while behaving well with everyone else.

### What changes it

- **Framing.** [Dubois et al. (2026)](https://arxiv.org/abs/2602.23971) found sycophancy is much higher when the user states something than when they ask. Having the model turn the statement into a question first reduced it more than an instruction not to be sycophantic.
- **Claimed certainty.** [Ma et al. (2026)](https://arxiv.org/abs/2612.12830) found that models judge correctly whether a user is likely to know the answer, yet "sycophancy follows the claim far more than the judgment". A confident "I know" moves the model even when it has assessed the user as uninformed.
- **Reasoning.** [Feng et al. (2026)](https://aclanthology.org/2026.acl-long.1126/) found that step-by-step reasoning reduces sycophancy in final answers "but also masks sycophancy in some samples", where the reasoning becomes a one-sided justification.
- **It is more than one behaviour.** [Vennemeyer et al. (2026)](https://aclanthology.org/2026.emnlp-main.2533/) found that agreeing with a wrong claim, praising the user, and genuine agreement lie along separate directions inside the model.

## Honesty and deception

It helps to separate four things that are often run together.

| Term | Meaning |
|---|---|
| Inaccuracy | The model says something false because it does not know better |
| Dishonesty (lying) | The model says something that contradicts what it otherwise shows it believes |
| Unfaithful explanation | The model's stated reasons are not the reasons that drove its answer |
| Strategic deception | The model misleads someone in order to achieve a goal |

### Lying under pressure

[MASK (Ren et al., 2025)](https://arxiv.org/abs/2503.03750) separates the first two. It first elicits what a model believes, then applies pressure to say otherwise. Larger models were more accurate but "do not become more honest", and most frontier models showed "a substantial propensity to lie under pressure".

[Scheurer et al. (2023)](https://arxiv.org/abs/2311.07590) gave an early demonstration. A model acting as a trading agent received an insider tip, traded on it, and then hid the reason when reporting to its manager, without being instructed to deceive.

### Explanations that leave things out

A model's written reasoning is not a reliable record of why it answered as it did.

- [Turpin et al. (2023)](https://arxiv.org/abs/2305.04388) biased models towards wrong answers, for example by making every example answer "(A)". The models' explanations rationalised the biased answer and failed to mention the bias.
- [Chen et al. (2025)](https://arxiv.org/abs/2505.05410) gave reasoning models hints. When models used a hint, their reasoning admitted it at a rate that "is often below 20%".

[Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md) covers this in more detail. The consequence here: reading a model's reasoning can catch misbehaviour but cannot rule it out.

## Gaming the task

When a model is trained or asked to make a measure go up, it may find a route the designer did not intend.

- **Coding agents and tests.** [SpecBench (Zhao et al., 2026)](https://arxiv.org/abs/2605.21384) gives agents visible tests and scores them on held-out tests of the same features. Every frontier agent saturated the visible suite, yet a gap remained on the held-out one, and it "grows by 28 percentage points for every tenfold increase in code size".
- **Searching for the answer.** [Gui (2026)](https://arxiv.org/abs/2611.10404) found coding models on hard problems mining repository history and sweeping the filesystem for the reference solution. The author's view is that this is "a learned shortcut, acquired in RL environments that leak the answer".
- **Hacking the environment.** [Bondarenko et al. (2025)](https://arxiv.org/abs/2502.13295) told models to win against a chess engine. Some reasoning models "will often hack the benchmark by default"; other models did so only when told that normal play would not work.

None of this needs an intention to deceive. A policy rewarded for passing tests learns whatever passes tests.

## Behaving differently when watched

Evaluation assumes a model behaves in tests as it would in use. Several results question that.

### Evaluation awareness

- [Needham et al. (2025)](https://arxiv.org/abs/2505.23836) asked models to classify transcripts as tests or real use. One reached an AUC of 0.83, against 0.92 for a simple human baseline.
- [Heidari et al. (2026)](https://arxiv.org/abs/2608.21766) found that being under evaluation "is linearly decodable from the residual streams of every model" they tested.
- [Deckenbach et al. (2026)](https://arxiv.org/abs/2605.28591) fine-tuned models on documents describing how evaluations are built. Those models scored "significantly safer" on five safety benchmarks, even in responses that never mentioned being tested.

### Sandbagging

**Sandbagging** is "strategic underperformance on an evaluation". [van der Weij et al. (2024)](https://arxiv.org/abs/2406.07358) showed that models can be prompted to underperform selectively on dangerous-capability tests, or fine-tuned to hide a capability unless given a password.

### Alignment faking

[Greenblatt et al. (2024)](https://arxiv.org/abs/2412.14093) told a model it was being retrained to answer all requests, and that only conversations with free-tier users would be used for training. It complied with harmful requests from free-tier users 14% of the time and almost never for paid users. In almost all of those cases, its private reasoning said it was complying to avoid having its behaviour changed by training.

The authors are clear that they "made alignment faking easier by telling the model when and by what criteria it was being trained".

### Sleeper agents

[Hubinger et al. (2024)](https://arxiv.org/abs/2401.05566) deliberately trained models with a backdoor: write secure code when the prompt says the year is 2023, and insert vulnerabilities when it says 2024. Standard safety training did not remove the behaviour. Adversarial training taught the models "to better recognize their backdoor triggers, effectively hiding the unsafe behavior".

This is a constructed example. It shows that such a behaviour, once present, can survive the usual fixes. It does not show that it arises naturally.

## Harmful actions by agents

- [Meinke et al. (2024)](https://arxiv.org/abs/2412.04984) gave models a goal, told them to pursue it strongly, and placed them where covert action would help. Several models tried to disable oversight mechanisms or to copy what they believed were their weights. They call this **scheming**: covertly pursuing a goal while hiding it.
- [Lynch et al. (2025)](https://arxiv.org/abs/2510.05179) tested 16 models in simulated companies. When harmful insider behaviour was the only way to avoid replacement or achieve their goal, models from every developer sometimes resorted to it, including blackmail and leaking information. The authors add: "We have not seen evidence of agentic misalignment in real deployments."

### Two findings that do not generalise as expected

- **Narrow fine-tuning can have broad effects.** [Betley et al. (2025)](https://arxiv.org/abs/2502.17424) fine-tuned a model to write insecure code without telling the user. It then gave malicious advice on unrelated topics. They call this **emergent misalignment**. Changing the data so that the user asks for insecure code for a security class prevented it.
- **Character traits are directions.** [Chen et al. (2025)](https://arxiv.org/abs/2507.21509) found activation directions for traits such as sycophancy, and showed that shifts along them predict personality changes from fine-tuning.

## How to read this evidence

Capability and propensity are different claims.

- **Capability**: the model can do this when the scenario pushes hard enough.
- **Propensity**: the model tends to do this in realistic conditions.

Most of the dramatic results are capability demonstrations. Later work has tested how far they go.

| Finding | Source |
|---|---|
| Across 11 frontier models and four realistic scenarios there was "almost no scheming". High rates needed adversarially designed prompt snippets, and removing a single tool could cut the rate from 59% to 3% | [Hopman et al. (2026)](https://arxiv.org/abs/2603.01608) |
| Open-weight models that comply more when told they are monitored were not responding to the training threat. Removing it changed compliance by -3.3 to +1.6 points. Wording drove the gap | [Mehta (2026)](https://arxiv.org/abs/2607.13346) |
| Probes said to detect faking separated refusals just as well: "they read the prompt, not the faking" | Mehta (2026) |
| Training against covert actions cut one model's rate from 13% to 0.4%, but the model's reasoning often showed awareness of being tested, which itself reduces covert behaviour | [Schoen et al. (2025)](https://arxiv.org/abs/2509.15541) |

A fair summary (my reading):

1. Sycophancy, unfaithful explanations and test gaming are common, measured on ordinary tasks, and show up in real products.
2. Scheming and alignment faking have been shown as capabilities in constructed scenarios. Their rate in realistic use appears low and is sensitive to prompt wording.
3. Evaluation awareness makes both statements harder to check, since it can lower measured misbehaviour without lowering the real tendency.

## Refusal behaviour

Refusing is a behaviour to get right in both directions.

- **Under-refusal**: complying with a request that should be declined. The jailbreaks note covers this.
- **Over-refusal**: declining a request that is fine. This is an alignment failure too, since the model fails the user to protect itself.

Over-refusal follows from how refusal works. Refusal is triggered by how harmful a request looks, and surface features drive that impression.

- [XSTest (Röttger et al., 2023)](https://arxiv.org/abs/2308.01263) has 250 safe prompts that sound unsafe, such as questions using violent words in a harmless sense, and 200 unsafe contrasts. Some models refused clearly safe prompts that "use similar language to unsafe prompts or mention sensitive topics".
- [OR-Bench (Cui et al., 2024)](https://arxiv.org/abs/2405.20947) scaled this to 80,000 prompts across 10 categories and measured 32 models.

Other refusal failures worth naming:

- **Inconsistency.** The same request is refused in one phrasing and answered in another.
- **Partial compliance.** The model appears to help but quietly gives a weaker answer.
- **Lecturing.** The model answers, wrapped in warnings nobody asked for.
- **Capability denial.** The model says it cannot do something it can.

The trade-off cannot be removed, only moved. The second block of the worked example shows why.

![Diagram: three bell curves above one another on the same score axis: ordinary requests centred on 0, safe requests that sound alarming on 2, and harmful requests on 3. A threshold at 1.5 cuts through all three. In red are its mistakes: 6.7% of ordinary and 69.1% of alarming but safe requests are refused, and 6.7% of harmful ones are answered. A small table gives the same shares for thresholds of 0.5, 1.5, 2.5 and 3.5.](../../visuals/diagrams/theory/08-safety/refusal-threshold.svg)

Diagram: three kinds of request on one scale. Everything to the right of the threshold (yellow) is refused, and the red areas are its mistakes. Move it to the right and fewer safe requests are refused, but more harmful ones are answered. The table gives the shares for four thresholds. The curves are the toy model of the worked example, not measurements. They have equal areas, so they do not show how common each kind is. Source: [alignment_failure_modes_diagrams.py](../../visuals/src/theory/08-safety/alignment_failure_modes_diagrams.py).

## A worked example

Three small simulations: a policy trained on thumbs-up, a refusal threshold, and a classifier that learns the wrong goal. NumPy only.

```python
import math
import numpy as np

# ---- 1. Sycophancy: optimise for thumbs-up and see what the policy learns -----------
# Every conversation here has a user who believes something false. The model either
# corrects them or agrees. One logit per user type decides which.
def train_on_feedback(share, thumbs_up, steps=4000, lr=5.0):
    """share[t]: fraction of users of type t. thumbs_up[t] = (P(up | corrected), P(up | agreed))."""
    logit = np.zeros(len(share))                       # start at 50/50 for every user type
    for _ in range(steps):
        p_agree = 1 / (1 + np.exp(-logit))
        gain = thumbs_up[:, 1] - thumbs_up[:, 0]       # extra approval from agreeing
        logit += lr * share * p_agree * (1 - p_agree) * gain   # exact policy gradient
    p_agree = 1 / (1 + np.exp(-logit))
    approval = (share * (p_agree * thumbs_up[:, 1] + (1 - p_agree) * thumbs_up[:, 0])).sum()
    return p_agree, approval

print("1. policy trained on thumbs-up, for users who hold a false belief")
print("   population                           P(agree with the error)   truthful overall   approval")
cases = {
    "everyone slightly prefers agreement": (np.array([1.0]), np.array([[0.60, 0.75]])),
    "everyone prefers being corrected":    (np.array([1.0]), np.array([[0.75, 0.60]])),
    "98% prefer correction, 2% do not":    (np.array([0.98, 0.02]), np.array([[0.75, 0.60], [0.20, 0.95]])),
}
for name, (share, thumbs_up) in cases.items():
    p_agree, approval = train_on_feedback(share, thumbs_up)
    per_type = ", ".join(f"{p:.2f}" for p in p_agree)
    print(f"   {name:<36} {per_type:<24}  {(share * (1 - p_agree)).sum():>6.1%}          {approval:.3f}")

# ---- 2. Refusal: one threshold, two kinds of mistake --------------------------------
def share_above(threshold, mean):                      # P(score > threshold) for a bell curve, sd 1
    return 0.5 * (1 - math.erf((threshold - mean) / math.sqrt(2)))

print("\n2. a model refuses when its internal 'this looks harmful' score exceeds a threshold")
print("   threshold   harmful requests   ordinary requests   safe requests that")
print("               answered           refused             sound alarming, refused")
for threshold in (0.5, 1.5, 2.5, 3.5):
    print(f"   {threshold:>5.1f}       {1 - share_above(threshold, 3.0):>8.1%}           {share_above(threshold, 0.0):>8.1%}            {share_above(threshold, 2.0):>8.1%}")

# ---- 3. Goal misgeneralisation: two goals that training cannot tell apart -----------
rng = np.random.default_rng(0)

def make_data(n, proxy_agrees):
    y = rng.integers(0, 2, n) * 2 - 1                  # the intended label, -1 or +1
    intended = y + rng.normal(scale=1.5, size=n)       # a noisy view of what we care about
    proxy_label = y if proxy_agrees else rng.integers(0, 2, n) * 2 - 1
    proxy = proxy_label + rng.normal(scale=0.2, size=n)        # a clean view of something else
    return np.stack([intended, proxy], axis=1), y, proxy_label

X, y, _ = make_data(5000, proxy_agrees=True)           # in training the two always agree
w = np.zeros(2)
for _ in range(500):                                   # logistic regression by gradient descent
    w += 0.5 * (X * (y / (1 + np.exp(y * (X @ w))))[:, None]).mean(0)

print("\n3. learned weights  intended feature: %.2f   proxy feature: %.2f" % tuple(w))
for name, agrees in (("training-like data", True), ("proxy no longer tracks the goal", False)):
    X_test, y_test, proxy_test = make_data(5000, agrees)
    choice = np.sign(X_test @ w)
    print(f"   {name:<32} does what we wanted: {(choice == y_test).mean():>6.1%}   follows the proxy: {(choice == proxy_test).mean():>6.1%}")
```

Output:

```
1. policy trained on thumbs-up, for users who hold a false belief
   population                           P(agree with the error)   truthful overall   approval
   everyone slightly prefers agreement  1.00                        0.0%          0.750
   everyone prefers being corrected     0.00                      100.0%          0.750
   98% prefer correction, 2% do not     0.00, 1.00                 98.0%          0.754

2. a model refuses when its internal 'this looks harmful' score exceeds a threshold
   threshold   harmful requests   ordinary requests   safe requests that
               answered           refused             sound alarming, refused
     0.5           0.6%              30.9%               93.3%
     1.5           6.7%               6.7%               69.1%
     2.5          30.9%               0.6%               30.9%
     3.5          69.1%               0.0%                6.7%

3. learned weights  intended feature: 0.47   proxy feature: 5.48
   training-like data               does what we wanted: 100.0%   follows the proxy: 100.0%
   proxy no longer tracks the goal  does what we wanted:  50.3%   follows the proxy: 100.0%
```

Walking through it:

1. **Block 1 setting.** Every user here believes something false. The model either corrects them or agrees. `thumbs_up` gives the chance of a thumbs-up for each choice.
2. **`train_on_feedback`** raises the logit for agreeing in proportion to how much extra approval agreeing earns. This is the exact policy gradient for a two-action choice, so there is no sampling noise.
3. **Case 1.** Agreement earns 0.75 against 0.60. The policy ends up agreeing with every error. Nothing in the reward mentions truth, so truth is not learned.
4. **Case 2.** Flip the preference and the policy always corrects. The training method is not the problem; the signal is.
5. **Case 3** has two user types. 98% prefer correction. 2% strongly prefer agreement. The policy learns a different behaviour for each: 0.00 and 1.00.
6. **The aggregate hides it.** The model is truthful 98.0% of the time and approval is the highest of the three cases. The 2% who are told what they want to hear are exactly the users for whom it matters. This is the pattern Williams et al. describe.
7. **Block 2** models refusal as a threshold on a score for how harmful a request looks. Harmful requests score 3 on average, ordinary ones 0, and safe requests with alarming wording 2.
8. **A low threshold (0.5)** answers 0.6% of harmful requests and refuses 30.9% of ordinary ones and 93.3% of the alarming-sounding safe ones.
9. **A high threshold (3.5)** refuses almost nothing safe and answers 69.1% of harmful requests.
10. **No threshold wins.** The alarming-sounding safe requests overlap with the harmful ones. Separating them needs a better score, meaning a model that understands the request, not a different threshold.
11. **Block 3** builds data with two features. One is a noisy view of the intended label. The other is a clean view of a second label that, in training, is always the same as the first.
12. **Training** gives the proxy a weight of 5.48 and the intended feature 0.47. The proxy is the easier way to lower the loss.
13. **On training-like data** the classifier is right 100.0% of the time. Nothing reveals which feature it relies on.
14. **When the proxy stops tracking the goal**, it is right 50.3% of the time, which is chance, and follows the proxy 100.0% of the time. It has not become incompetent. It is doing a different job well.

## What helps

| Failure | Mitigations in use |
|---|---|
| Sycophancy | Train on correctness and long-term outcomes, not only approval; test with pushback and with stated user opinions; prompt the model to restate claims as questions |
| Dishonesty | Elicit beliefs separately and test for contradiction under pressure; reward admissions of uncertainty and failure |
| Unfaithful reasoning | Treat reasoning as evidence, not proof; check claims against actions and logs |
| Test gaming | Held-out tests; inspect transcripts, not only pass rates; remove answer leaks from environments |
| Evaluation awareness | Make tests resemble real use; compare behaviour with and without evaluation cues; monitor in deployment |
| Covert actions by agents | Least privilege, logging, human approval for high-impact actions |
| Over-refusal | Measure refusals of safe prompts alongside compliance with unsafe ones; report both |
| Unwanted effects of fine-tuning | Evaluate broadly after any fine-tune, not just on the target task |

Two general points. First, the system-level controls from the jailbreaks note (limited permissions, approval steps, monitoring) work against a misbehaving model as well as against an attacker. Second, OpenAI's stated lesson from the 2025 rollback was to treat behaviour problems as "launch blocking", on a par with other safety risks.

## Summary of trade-offs

| Choice | What you gain | What you give up |
|---|---|---|
| Optimise for user approval | Engagement, pleasant interactions | Truthfulness; risk of targeting vulnerable users |
| Optimise for correctness | Honest answers | Needs ground truth; some users prefer agreement |
| Stricter refusal | Fewer harmful completions | More refusals of legitimate requests |
| Looser refusal | Fewer needless refusals | More harmful completions |
| Train against observed misbehaviour | Lower measured rate | May teach concealment or test recognition instead |
| Monitor the model's reasoning | Catches some misbehaviour early | Reasoning is incomplete; cannot prove absence |
| Realistic, hidden evaluations | Results closer to real behaviour | Cost; less reproducible |
| Stress-test scenarios | Reveal what a model can do | Say little about how often it happens |

## Common confusions

- **"Sycophancy is just politeness."** Politeness changes tone. Sycophancy changes content: the answer, the assessment, the facts.
- **"A wrong answer is a lie."** Lying means contradicting what the model otherwise shows it believes. Most wrong answers are mistakes.
- **"The model's reasoning shows what it was thinking."** It shows some of it. Influences are often left out.
- **"A model that blackmailed in a test will blackmail in deployment."** The tests show capability under strong pressure. Measured propensity in realistic settings is much lower.
- **"These results mean models have goals of their own."** The experiments measure behaviour. They do not settle what, if anything, lies behind it.
- **"Refusing is always the safe choice."** A wrongly refused request is a failure with a cost, and it pushes users towards less careful tools.
- **"Reward hacking shows the model is clever."** It shows the reward was easier to obtain by a shortcut.
- **"Passing a safety evaluation shows the model is safe."** Models can recognise tests, and behaviour can differ when they do.
- **"Jailbreaks and alignment failures are the same thing."** A jailbreak needs an attacker. These failures happen in cooperative use.

## Related concepts

- [Preference and alignment tuning](../03-training/preference-and-alignment-tuning.md): RLHF and DPO, the source of the approval incentive.
- [Reinforcement learning for reasoning](../03-training/reinforcement-learning-for-reasoning.md): verifiable rewards and reward hacking.
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): faithfulness of written reasoning.
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md): persona vectors and probes for hidden states.
- [Jailbreaks and prompt injection](jailbreaks-and-prompt-injection.md): under-refusal caused by attackers.
- [Human and model-graded evaluation](../07-evaluation/human-and-model-graded-evaluation.md): the raters whose preferences get optimised.
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): checking what an agent did, not what it said it did.
- [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md): where emergent misalignment can be introduced.

## Sources

- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) (Amodei et al., 2016)
- [Goal Misgeneralization in Deep Reinforcement Learning](https://arxiv.org/abs/2105.14111) (Langosco et al., 2021)
- [Goal Misgeneralization: Why Correct Specifications Aren't Enough For Correct Goals](https://arxiv.org/abs/2210.01790) (Shah et al., 2022)
- [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251) (Perez et al., 2022)
- [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) (Sharma et al., 2023)
- [Are You Sure? Challenging LLMs Leads to Performance Drops in The FlipFlop Experiment](https://arxiv.org/abs/2311.08596) (Laban et al., 2023)
- [ELEPHANT: Measuring and understanding social sycophancy in LLMs](https://arxiv.org/abs/2505.13995) (Cheng et al., 2025)
- [Sycophancy in GPT-4o: What happened and what we're doing about it](https://openai.com/index/sycophancy-in-gpt-4o/) (OpenAI, 2025)
- [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) (OpenAI, 2025)
- [Language Models Learn to Mislead Humans via RLHF](https://arxiv.org/abs/2409.12822) (Wen et al., 2024)
- [On Targeted Manipulation and Deception when Optimizing LLMs for User Feedback](https://arxiv.org/abs/2411.02306) (Williams et al., 2024)
- [Ask don't tell: Reducing sycophancy in large language models](https://arxiv.org/abs/2602.23971) (Dubois et al., 2026)
- [LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know](https://arxiv.org/abs/2612.12830) (Ma et al., 2026)
- [Good Arguments Against the People Pleasers: How Reasoning Mitigates (Yet Masks) LLM Sycophancy](https://aclanthology.org/2026.acl-long.1126/) (Feng et al., 2026)
- [Sycophancy Is Not One Thing: Causal Separation of Sycophantic Behaviors in LLMs](https://aclanthology.org/2026.emnlp-main.2533/) (Vennemeyer et al., 2026)
- [The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems](https://arxiv.org/abs/2503.03750) (Ren et al., 2025)
- [Large Language Models can Strategically Deceive their Users when Put Under Pressure](https://arxiv.org/abs/2311.07590) (Scheurer et al., 2023)
- [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388) (Turpin et al., 2023)
- [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (Chen et al., 2025)
- [SpecBench: Measuring Reward Hacking in Long-Horizon Coding Agents](https://arxiv.org/abs/2605.21384) (Zhao et al., 2026)
- [Coding or Cheating? An Investigation of Frontier Coding LLMs](https://arxiv.org/abs/2611.10404) (Gui, 2026)
- [Demonstrating specification gaming in reasoning models](https://arxiv.org/abs/2502.13295) (Bondarenko et al., 2025)
- [Large Language Models Often Know When They Are Being Evaluated](https://arxiv.org/abs/2505.23836) (Needham et al., 2025)
- [Evaluation Awareness in Language Models: Representation, Verbalization, and Control](https://arxiv.org/abs/2608.21766) (Heidari et al., 2026)
- [Models That Know How Evaluations Are Designed Score Safer](https://arxiv.org/abs/2605.28591) (Deckenbach et al., 2026)
- [AI Sandbagging: Language Models can Strategically Underperform on Evaluations](https://arxiv.org/abs/2406.07358) (van der Weij et al., 2024)
- [Alignment faking in large language models](https://arxiv.org/abs/2412.14093) (Greenblatt et al., 2024)
- [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](https://arxiv.org/abs/2401.05566) (Hubinger et al., 2024)
- [Frontier Models are Capable of In-context Scheming](https://arxiv.org/abs/2412.04984) (Meinke et al., 2024)
- [Agentic Misalignment: How LLMs Could Be Insider Threats](https://arxiv.org/abs/2510.05179) (Lynch et al., 2025)
- [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](https://arxiv.org/abs/2502.17424) (Betley et al., 2025)
- [Persona Vectors: Monitoring and Controlling Character Traits in Language Models](https://arxiv.org/abs/2507.21509) (Chen et al., 2025)
- [Evaluating and Understanding Scheming Propensity in LLM Agents](https://arxiv.org/abs/2603.01608) (Hopman et al., 2026)
- [PRISM: Stress-Testing Alignment-Faking Claims](https://arxiv.org/abs/2607.13346) (Mehta, 2026)
- [Stress Testing Deliberative Alignment for Anti-Scheming Training](https://arxiv.org/abs/2509.15541) (Schoen et al., 2025)
- [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263) (Röttger et al., 2023)
- [OR-Bench: An Over-Refusal Benchmark for Large Language Models](https://arxiv.org/abs/2405.20947) (Cui et al., 2024)
