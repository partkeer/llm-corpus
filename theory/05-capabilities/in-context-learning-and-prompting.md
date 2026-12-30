# In-context learning and prompting

## In one sentence

In-context learning is a model's ability to pick up a new task from instructions and worked examples placed in its prompt, with no change to its weights, and prompting is the craft of arranging that prompt so the model picks up the task you meant.

## Why it matters

- It is the default way to adapt a model. Changing a prompt takes seconds; fine-tuning takes data, compute and a new set of weights to host.
- Everything else in "using models" builds on it. Retrieval, tool use and agents all work by putting more text into the context and relying on the model to use it.
- It is surprising. Nothing in the training objective says "learn from examples in the prompt", yet next-token prediction produces this ability.
- It is fragile in specific, well-documented ways. Knowing them turns prompt writing from guesswork into engineering.

## The vocabulary

| Term | Meaning |
|---|---|
| Context | All the tokens the model can see for this request |
| Demonstration (or shot, or exemplar) | One worked example in the prompt: an input together with its desired output |
| Zero-shot | Only an instruction; no demonstrations |
| One-shot, few-shot | One, or a handful of, demonstrations |
| Many-shot | Hundreds or thousands of demonstrations |
| In-context learning (ICL) | The model using the context to do a task better, with frozen weights |

The terms come from the [GPT-3 paper (Brown et al., 2020)](https://arxiv.org/pdf/2005.14165), which defines few-shot as giving the model "a few demonstrations of the task at inference time as conditioning", with "no weight updates". GPT-3's 2,048-token context held about 10 to 100 examples.

A few-shot prompt is nothing more than text with a pattern and a gap:

```
Review: The plot dragged and the acting was flat.
Sentiment: negative

Review: I laughed all the way through.
Sentiment: positive

Review: Two hours I will never get back.
Sentiment:
```

The model continues the text. The most likely next token after the pattern is `negative`.

## Where the "learning" lives

The word "learning" is used loosely here. Compare the two ways a model can acquire a task:

| | Training or fine-tuning | In-context learning |
|---|---|---|
| What changes | The weights | Only the activations for this one request |
| Mechanism | Gradient descent over many steps | A single forward pass |
| Lasts | Until the weights are changed again | Until the context is cleared |
| Capacity | Limited by data and compute | Limited by the context window |
| Cost | Paid once, up front | Paid on every request, because the examples are reprocessed each time |

So the "knowledge" gained from a prompt lives in the intermediate vectors that [self-attention](../02-architecture/self-attention.md) computes from the context. Remove the examples from the prompt and it is gone.

![Diagram: the same model before, during and after it sees some examples. Fine-tuning adjusts the weights over and over, and the changed weights remain afterwards. In-context learning leaves the weights alone and produces activations during one pass, which are gone afterwards](../../visuals/diagrams/theory/05-capabilities/where-learning-lives.svg)

Diagram: follow the yellow, which marks where the task is held. Fine-tuning leaves it in the weights (cells), and it is still there afterwards. A prompt leaves it only in the activations (dots) of one request, over weights that never change. Fine-tuning produces activations too (grey), but discards them after each step. The cells and dots are illustrative. Source: [in_context_learning_and_prompting_diagrams.py](../../visuals/src/theory/05-capabilities/in_context_learning_and_prompting_diagrams.py).

This is why the GPT-3 paper describes two loops. The outer loop is pretraining, which slowly shapes the weights. The inner loop is in-context learning, which happens "within the forward-pass upon each sequence".

## Why it works

There is no single agreed explanation. The research offers several partial ones, and they fit together reasonably well.

### 1. The training data rewards it

Real text is full of local patterns: a name introduced on page one recurs on page two; a table sets a format that later rows follow. A model that uses earlier context predicts later tokens better, so gradient descent pushes it to do so.

- [Chan et al. (2022)](https://arxiv.org/pdf/2205.05055) trained transformers on controlled data and found that ICL emerges when the data is "bursty" (items appear in clusters) and has many rare classes. In their first experiments it traded off against ordinary learning in the weights: the model did one or the other.
- [Xie et al. (2021)](https://arxiv.org/pdf/2111.02080) frame it as inference. During pretraining the model must guess the hidden "concept" behind a document (its topic, style, format) to predict well. At test time, the demonstrations are evidence about a shared hidden concept, and the model guesses that concept in the same way.
- The ability is not guaranteed to stay. [Singh et al. (2023)](https://arxiv.org/abs/2311.08360) show that in synthetic settings ICL can appear and then fade as training continues and learning in the weights takes over.

### 2. Attention can copy patterns: induction heads

The simplest known ICL mechanism is the **induction head**, described by [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). It implements the rule:

> `[A][B] … [A] → [B]`

In words: "the current token is `A`; find where `A` appeared before; look at what came next (`B`); predict `B` again."

It takes two attention heads working together, in different layers:

1. An earlier "previous token head" writes, into each position, a note of which token came just before it.
2. The induction head, sitting at the current `A`, searches for positions whose "previous token" note says `A`. That lands on `B`. It then copies `B` to the output.

Both steps are animated on a six-token prompt in [Residual stream and circuits](../06-interpretability/residual-stream-and-circuits.md#worked-example-an-induction-circuit-built-by-hand).

Key findings from the paper:

- Induction heads cannot form in a one-layer model, because they need this composition across layers.
- They appear suddenly during training, in what the authors call a "phase change", and the model's measured in-context learning ability jumps at the same moment.
- The heads also do a fuzzy version, `[A*][B*] … [A] → [B]`, where `A*` is merely similar to `A`. That is one step from few-shot learning: "inputs like this one were followed by labels like that one".
- The causal evidence is for small attention-only models. For large models the authors say the evidence is "mainly correlational".

### 3. The forward pass can run a learning algorithm

A stronger claim is that a transformer can carry out something like gradient descent inside one forward pass.

- [Garg et al. (2022)](https://arxiv.org/pdf/2208.01066) trained transformers from scratch on prompts of the form $(x_1, y_1, \dots, x_n, y_n, x_{\text{query}})$ where $y = w \cdot x$ for a hidden $w$ that changes with every prompt. The trained model predicted the query's label about as well as least squares, the textbook optimal method.
- [von Oswald et al. (2022)](https://arxiv.org/pdf/2212.07677) showed how this is possible. They wrote down weights for a single linear self-attention layer (attention without the softmax) that make it compute exactly one step of gradient descent on the examples in the prompt.
- [Akyürek et al. (2022)](https://arxiv.org/pdf/2211.15661) proved similar constructions for gradient descent and ridge regression, and found that trained models behave like those algorithms.

The intuition for the construction:

1. Each example is one token holding both parts, $(x_i, y_i)$. The query token is $(x_q, 0)$: its label slot is empty.
2. The query attends to every example with a score equal to the dot product $x_q \cdot x_i$. Similar inputs get more weight.
3. Each example hands over its label $y_i$, scaled by that score.
4. The query's label slot ends up holding $\frac{\eta}{N}\sum_i y_i \,(x_i \cdot x_q)$: a similarity-weighted vote of the labels.

That expression is also exactly what you get by starting from zero weights, taking one gradient step of size $\eta$ on the squared error over the $N$ examples, and applying the result to $x_q$.

### In code

The demonstration below builds that attention layer by hand and checks it against gradient descent.

```python
import numpy as np

rng = np.random.default_rng(0)
d = 8                                   # each input x has 8 numbers; each label y is 1 number

def make_prompt(n_shots):
    """One fresh task: a hidden rule w, n_shots worked examples, one query."""
    w = rng.normal(size=d)              # the rule to be learned; the model never sees it
    X = rng.normal(size=(n_shots, d))   # example inputs
    y = X @ w                           # example labels
    x_q = rng.normal(size=d)            # the query input
    tokens = np.zeros((n_shots + 1, d + 1))
    tokens[:n_shots, :d], tokens[:n_shots, d] = X, y   # example token = (x, y)
    tokens[n_shots, :d] = x_q                          # query token   = (x_q, 0)
    return tokens, X, y, x_q, w @ x_q

# Fixed weights, chosen by hand. They are the same for every task.
eta = 1.0
W_Q = np.zeros((d + 1, d + 1)); W_Q[:d, :d] = np.eye(d)   # queries look only at the x part
W_K = W_Q.copy()                                          # keys look only at the x part
W_V = np.zeros((d + 1, d + 1)); W_V[d, d] = -eta          # values carry only the label y

def linear_self_attention(tokens, n_shots):
    scores = (tokens @ W_Q.T) @ (tokens @ W_K.T).T        # score[j, i] = x_j . x_i  (no softmax)
    values = tokens @ W_V.T                               # value[i] = (0, ..., 0, -eta * y_i)
    return tokens + scores @ values / n_shots             # residual update

def one_gradient_step(X, y, x_q):
    w0 = np.zeros(d)                                      # start from "know nothing"
    grad = (X @ w0 - y) @ X / len(y)                      # gradient of the mean squared error
    return (w0 - eta * grad) @ x_q                        # predict with the updated weights

tokens, X, y, x_q, truth = make_prompt(32)
attn_pred = -linear_self_attention(tokens, 32)[-1, d]     # read the query's label slot, flip sign
print(f"attention layer : {attn_pred:+.6f}")
print(f"one GD step     : {one_gradient_step(X, y, x_q):+.6f}")
print(f"true answer     : {truth:+.6f}")

print("\nshots   mean squared error over 2,000 fresh tasks")
for n in [0, 4, 16, 64, 256, 1024]:
    errs = []
    for _ in range(2000):
        tokens, X, y, x_q, truth = make_prompt(n)
        pred = -linear_self_attention(tokens, max(n, 1))[-1, d]
        errs.append((pred - truth) ** 2)
    print(f"{n:5d}   {np.mean(errs):7.3f}")
```

Output:

```
attention layer : +5.313888
one GD step     : +5.313888
true answer     : +4.526676

shots   mean squared error over 2,000 fresh tasks
    0     8.075
    4    17.330
   16     4.327
   64     1.039
  256     0.265
 1024     0.070
```

![Diagram: mean squared error against the number of examples in the prompt, both on log scales. The error falls in a nearly straight line from 17.330 with 4 examples to 0.070 with 1,024. A dashed line marks 8.075, the error with no examples, and only the result with 4 examples lies above it](../../visuals/diagrams/theory/05-capabilities/error-against-examples.svg)

Diagram: the table above as a line. Every point uses the same weights, yet the error falls to about a quarter each time the examples increase fourfold (my arithmetic). Four examples (yellow) do worse than none, which is the dashed line. Zero has no place on a log scale, so that result is not a point. Source: [in_context_learning_and_prompting_diagrams.py](../../visuals/src/theory/05-capabilities/in_context_learning_and_prompting_diagrams.py).

Walking through it:

1. **`make_prompt`** invents a new task each time: a hidden rule `w`, some examples that follow it, and a query. The examples become tokens $(x, y)$; the query becomes $(x_q, 0)$.
2. **The weights** `W_Q`, `W_K` and `W_V` are set once and never change. The query and key matrices keep only the $x$ part of each token; the value matrix keeps only the label.
3. **`linear_self_attention`** is ordinary attention with the softmax removed: scores, then a weighted sum of values, then a residual add.
4. **`one_gradient_step`** does the textbook thing: start at zero, compute the gradient of the mean squared error, step once, predict.
5. **First three lines of output.** The attention layer and the gradient step agree to six decimal places. Neither is exactly right (5.31 against a true 4.53) because one step of gradient descent is a rough learner.
6. **The table.** With no examples the layer can only answer 0, giving an error of about 8. The error falls to 0.07 with 1,024 examples. The layer's weights are identical in every row; only the prompt changed.
7. **The 4-shot row is worse than zero-shot.** A single large step on four noisy examples overshoots. Real prompts show the same effect: a few unrepresentative examples can mislead more than they help.

Limits of this picture:

- It is a toy. Real models have softmax attention, many layers and language rather than numbers.
- It shows what attention can compute, not what a large model does compute.
- [Hill et al. (2025)](https://arxiv.org/pdf/2507.09440) found that transformers trained on this regression task fail when the prompt distribution shifts, which a model truly running least squares would not. The learned behaviour looks like the algorithm only near the training distribution.

### 4. The examples are compressed into a task vector

Two studies of real LLMs found that the model summarises the demonstrations into a single internal vector.

- [Hendel et al. (2023)](https://arxiv.org/pdf/2310.15916) show that ICL behaves like a two-step process: compress the examples into one "task vector", then apply the task named by that vector to the query.
- [Todd et al. (2023)](https://arxiv.org/pdf/2310.15213) find that a small number of attention heads carry a "function vector". Insert it into a run with no examples at all and the model performs the task anyway.

### 5. Recognising a task versus learning one

Demonstrations do two different jobs, separated by [Pan et al. (2023)](https://arxiv.org/pdf/2305.09731):

- **Task recognition**: the examples tell the model which task it already knows is wanted ("this is sentiment classification").
- **Task learning**: the examples teach an input-to-label mapping the model did not already have.

The evidence for each:

| Finding | Source |
|---|---|
| Replacing the labels in the demonstrations with random ones cost only 0 to 5 points of accuracy. Removing the input–label format was about as bad as having no examples. | [Min et al. (2022)](https://arxiv.org/pdf/2202.12837) |
| What mattered instead was the label space, the kind of input text, and the overall format. | [Min et al. (2022)](https://arxiv.org/pdf/2202.12837) |
| Small models ignore flipped labels and rely on what they know. Large models follow the flipped labels. | [Wei et al. (2023)](https://arxiv.org/pdf/2303.03846) |
| Task recognition does not improve with model size or more examples. Task learning does. | [Pan et al. (2023)](https://arxiv.org/pdf/2305.09731) |
| With hundreds of examples, performance on flipped and abstract labels approaches that with normal labels. | [Agarwal et al. (2024)](https://arxiv.org/pdf/2404.11018) |

A fair summary: with a few examples and a familiar task, the model is mostly being told which task to do. With many examples or a large model, it genuinely learns the mapping from the prompt.

## What makes it fragile

Few-shot results can swing widely on details that should not matter.

| Problem | What was measured | Source |
|---|---|---|
| Example order | Reordering the same examples moved GPT-3's accuracy on a sentiment task from 54.3% to 93.4% | [Zhao et al. (2021)](https://arxiv.org/pdf/2102.09690) |
| Order does not transfer | A good ordering for one model is not good for another | [Lu et al. (2021)](https://arxiv.org/pdf/2104.08786) |
| Majority label bias | The model favours whichever answer appears most often in the prompt | [Zhao et al. (2021)](https://arxiv.org/pdf/2102.09690) |
| Recency bias | The model favours answers that appear near the end of the prompt | [Zhao et al. (2021)](https://arxiv.org/pdf/2102.09690) |
| Common token bias | The model favours answer words that were frequent in pretraining | [Zhao et al. (2021)](https://arxiv.org/pdf/2102.09690) |
| Formatting | Changes such as separators and spacing shifted accuracy by up to 76 points on LLaMA-2-13B | [Sclar et al. (2023)](https://arxiv.org/pdf/2310.11324) |
| Position in a long context | With 20 documents, GPT-3.5-Turbo scored 75.8% when the answer was in the first document and 53.8% when it was in the tenth: lower than its 56.1% with no documents at all | [Liu et al. (2023)](https://arxiv.org/pdf/2307.03172) |
| Length itself | Across 18 models, performance fell as input length grew, on deliberately simple tasks | [Chroma, "Context Rot" (2025)](https://www.trychroma.com/research/context-rot) |

Two of these have names worth remembering:

- **Lost in the middle**: accuracy is highest when the needed information is at the start or end of the context and lowest in the middle, giving a U-shaped curve.
- **Context rot**: the name Chroma's report gives to the general decline in reliability as the input grows.

Many of the headline numbers come from 2021 to 2023 models, so treat the sizes as dated. The direction of each effect is still the right thing to test for.

## Choosing and arranging examples

What the research and the model vendors agree on:

1. **Start without examples.** Add them when instructions alone do not give the output you need. OpenAI's guidance for reasoning models is ["try zero shot first, then few shot if needed"](https://developers.openai.com/api/docs/guides/reasoning-best-practices). Google's guidance for Gemini leans the other way and [recommends always including a few](https://ai.google.dev/gemini-api/docs/prompting-strategies), so test both.
2. **Make examples look like the real inputs.** Example inputs from the wrong kind of text cost 3 to 16 points for several of the models in [Min et al. (2022)](https://arxiv.org/pdf/2202.12837).
3. **Pick examples similar to the current query when you can.** Retrieving the nearest examples from a pool consistently beat random choice in [Liu et al. (2021)](https://arxiv.org/pdf/2101.06804). This is retrieval used for examples rather than for facts.
4. **Vary them.** [Anthropic's guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) asks for examples that are relevant, diverse and clearly marked, and suggests 3 to 5. Uniform examples teach accidental patterns, such as "the answer is always short".
5. **Balance the labels and shuffle the order**, because of the majority and recency biases above.
6. **Keep the format identical across examples**, down to whitespace and separators. Google's guide notes that showing the response format is one of the main jobs of an example.
7. **Watch for over-copying.** Google's guide warns that too many examples can make the model overfit to them.

## Prompt structure

Modern chat models take a structured prompt, not one block of text. The roles are covered in [Instruction tuning and chat templates](../03-training/instruction-tuning-and-chat-templates.md); the points below are about what goes where.

| Practice | Reason | Source |
|---|---|---|
| Put standing rules in the system (or developer) message | Its instructions are given priority over user messages | [OpenAI](https://developers.openai.com/api/docs/guides/prompt-engineering) |
| Mark sections with delimiters such as XML tags or Markdown headings | The model can tell instructions from examples from data | [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices), [OpenAI](https://developers.openai.com/api/docs/guides/reasoning-best-practices) |
| Put long documents first and the question last | Anthropic reports up to 30% better responses in its tests; Google gives the same advice | [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices), [Google](https://ai.google.dev/gemini-api/docs/prompting-strategies) |
| Say why, not only what | The reason tells the model what you are aiming for, so its response is better targeted | [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) |
| Keep the unchanging part at the front | A stable prefix can be reused from cache | [OpenAI](https://developers.openai.com/api/docs/guides/prompt-engineering) |

The last row links prompting to hardware. A long block of fixed instructions and examples is expensive to reprocess on every request, but if it sits at the very start and never changes, the server can reuse the stored attention state. See [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md).

![Diagram: the same prompt sent twice. With the time at the start, the second request reuses nothing. With the time at the end, it reuses the tools, system prompt, documents and history.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/cache-friendly-prompt.svg)

Diagram: one prompt sent twice, a minute apart. A server can reuse saved work only up to the first difference. With the time at the start, nothing is reused, although the rest has not changed. With the time at the end, everything before it is reused (yellow). The lengths are made up. The user's new message, which would also go at the end, is left out. Source: [prompt_and_prefix_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching_diagrams.py).

A useful test from Anthropic's guide: show the prompt to a colleague who knows nothing about the task. If they would be confused, so will the model.

## Chain of thought, briefly

Examples can demonstrate how to reason, not only what to answer.

- [Wei et al. (2022)](https://arxiv.org/pdf/2201.11903) wrote out the working in each demonstration. The model then wrote its own working before answering, and accuracy on arithmetic, commonsense and symbolic reasoning tasks rose.
- [Kojima et al. (2022)](https://arxiv.org/pdf/2205.11916) found that no examples were needed: appending "Let's think step by step" raised accuracy on one arithmetic benchmark from 17.7% to 78.7%.

The usual explanation: one forward pass can only compute so much. Written-out steps become context that later tokens can attend to, so the model gets a scratchpad.

For current reasoning models this is built in. OpenAI's guide says to [avoid "think step by step" prompts](https://developers.openai.com/api/docs/guides/reasoning-best-practices) with them, since they already reason internally. This topic has its own note: [reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md).

## Many-shot learning

Context windows of a million tokens allow thousands of demonstrations. [Agarwal et al. (2024)](https://arxiv.org/pdf/2404.11018) tested this with Gemini 1.5 Pro, using up to 8,192 shots.

- **Gains are large on hard tasks.** Low-resource translation improved by 15.3 points (on a 0 to 100 overlap score) from 10 shots to 997. A maths benchmark improved by 7.9 points from 4 shots to 125.
- **It can override what the model learned in pretraining**, as in the flipped-label result above.
- **It approached fine-tuning** on translation: close on one language pair, slightly behind on another.
- **More is not always better.** On the maths benchmark performance peaked at about 125 examples and then declined, and the authors say they do not fully understand why.
- **Order still matters**, even with hundreds of examples.
- **Cost grows with every example**, since all of them are processed on each request. The authors used [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md) to cut it.

## In-context learning or fine-tuning?

| | In-context learning | Fine-tuning |
|---|---|---|
| Time to try an idea | Seconds | Hours |
| Data needed | A handful of examples | Usually hundreds or more |
| Cost per request | Higher: examples are processed every time | Lower: the prompt is short |
| Switching tasks | Change the prompt | Swap the weights or adapter |
| Limit | Context window, and the fragility above | Risk of forgetting, and upkeep of a custom model |

The research does not crown a winner:

- [Liu et al. (2022)](https://arxiv.org/pdf/2205.05638) found that parameter-efficient fine-tuning on a few examples was more accurate and far cheaper to run than few-shot ICL.
- [Mosbach et al. (2023)](https://arxiv.org/pdf/2305.16938) found that, when model size and example count are matched, the two generalise about equally, and both vary a lot.
- [Lampinen et al. (2025)](https://arxiv.org/pdf/2505.00661) found that ICL generalises some kinds of inference more flexibly: for example, using a fact "in reverse", which fine-tuned models often fail to do.

A common working order is: prompt first, add examples, add retrieval, and fine-tune only when those are not enough or the per-request cost is too high. See [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md).

## Common confusions

- **"The model learned from my prompt."** Only for that request. Nothing is stored unless a separate memory system writes it somewhere and puts it back into a later prompt.
- **"Few-shot means fine-tuning on a few examples."** In the LLM literature it almost always means examples in the prompt with frozen weights. "Few-shot fine-tuning" is the explicit name for the other thing.
- **"Examples must be correct to help."** Correct labels help, but format and label space carry much of the benefit for familiar tasks. This is not a licence for wrong examples: large models do follow the labels they are shown.
- **"Transformers do gradient descent in context."** A hand-built layer can, and small trained models behave similarly on toy tasks. Whether large language models do is unproven.
- **"More context is always better."** Position effects and context rot mean that relevant information can be ignored when buried.
- **"Prompt engineering is about magic words."** The dependable gains come from clear instructions, representative examples and good structure, not from particular phrases.

## Related concepts

- [Self-attention](../02-architecture/self-attention.md): the operation that moves information from examples to the query
- [Instruction tuning and chat templates](../03-training/instruction-tuning-and-chat-templates.md): how roles and system prompts are trained in
- [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md): the alternative that changes the weights
- [Retrieval-augmented generation (RAG)](retrieval-augmented-generation.md): choosing what goes into the context automatically
- [Decoding and sampling](../04-generation/decoding-and-sampling.md): how the next token is picked once the context has done its work
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): making long, fixed prompts cheap
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): chain of thought taken further
- [Tool use and function calling](tool-use-and-function-calling.md): tool definitions are part of the prompt
- [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md): guaranteeing the format a prompt asks for
- [Residual stream and circuits](../06-interpretability/residual-stream-and-circuits.md): an induction circuit built by hand
- [Probing, patching and steering](../06-interpretability/probing-patching-and-steering.md): function vectors and steering compared with prompting
- [Attention head roles](../06-interpretability/attention-head-roles.md): induction heads and function-vector heads compared

## Sources

- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/pdf/2005.14165) (Brown et al., 2020)
- [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/pdf/2102.09690) (Zhao et al., 2021)
- [Fantastically Ordered Prompts and Where to Find Them](https://arxiv.org/pdf/2104.08786) (Lu et al., 2021)
- [What Makes Good In-Context Examples for GPT-3?](https://arxiv.org/pdf/2101.06804) (Liu et al., 2021)
- [An Explanation of In-context Learning as Implicit Bayesian Inference](https://arxiv.org/pdf/2111.02080) (Xie et al., 2021)
- [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/pdf/2202.12837) (Min et al., 2022)
- [Data Distributional Properties Drive Emergent In-Context Learning in Transformers](https://arxiv.org/pdf/2205.05055) (Chan et al., 2022)
- [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (Olsson et al., 2022)
- [What Can Transformers Learn In-Context? A Case Study of Simple Function Classes](https://arxiv.org/pdf/2208.01066) (Garg et al., 2022)
- [Transformers Learn In-Context by Gradient Descent](https://arxiv.org/pdf/2212.07677) (von Oswald et al., 2022)
- [What Learning Algorithm Is In-Context Learning? Investigations with Linear Models](https://arxiv.org/pdf/2211.15661) (Akyürek et al., 2022)
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/pdf/2201.11903) (Wei et al., 2022)
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/pdf/2205.11916) (Kojima et al., 2022)
- [Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning](https://arxiv.org/pdf/2205.05638) (Liu et al., 2022)
- [Larger Language Models Do In-Context Learning Differently](https://arxiv.org/pdf/2303.03846) (Wei et al., 2023)
- [What In-Context Learning "Learns" In-Context: Disentangling Task Recognition and Task Learning](https://arxiv.org/pdf/2305.09731) (Pan et al., 2023)
- [Few-shot Fine-tuning vs. In-context Learning: A Fair Comparison and Evaluation](https://arxiv.org/pdf/2305.16938) (Mosbach et al., 2023)
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/pdf/2307.03172) (Liu et al., 2023)
- [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/pdf/2310.11324) (Sclar et al., 2023)
- [In-Context Learning Creates Task Vectors](https://arxiv.org/pdf/2310.15916) (Hendel et al., 2023)
- [Function Vectors in Large Language Models](https://arxiv.org/pdf/2310.15213) (Todd et al., 2023)
- [The Transient Nature of Emergent In-Context Learning in Transformers](https://arxiv.org/abs/2311.08360) (Singh et al., 2023)
- [Many-Shot In-Context Learning](https://arxiv.org/pdf/2404.11018) (Agarwal et al., 2024)
- [On the Generalization of Language Models from In-Context Learning and Finetuning: A Controlled Study](https://arxiv.org/pdf/2505.00661) (Lampinen et al., 2025)
- [Transformers Don't In-Context Learn Least Squares Regression](https://arxiv.org/pdf/2507.09440) (Hill et al., 2025)
- [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot) (Chroma, 2025)
- [Prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) (Anthropic documentation, read December 2026)
- [Prompt engineering](https://developers.openai.com/api/docs/guides/prompt-engineering) and [Reasoning best practices](https://developers.openai.com/api/docs/guides/reasoning-best-practices) (OpenAI documentation, read December 2026)
- [Prompt design strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies) (Google Gemini API documentation, read December 2026)
