# The language modelling objective

## In one sentence

A language model is trained on one task only: given the text so far, predict the next token, and be penalised according to how little probability it gave to the token that actually came next.

## Why it matters

- This single objective is all that pretraining consists of. Everything else an LLM can do is learned as a side effect of getting better at it.
- It needs no human labels. The text supplies its own answers, so any text can be training data.
- The training loss and the headline metric, perplexity, both come straight from it.

## The idea

### Text as a chain of predictions

The probability of a whole piece of text can be split into a chain of next-token probabilities. This is the chain rule of probability, as set out in [Jurafsky and Martin, chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf):

$$P(w_1, w_2, \dots, w_n) = \prod_{k=1}^{n} P(w_k \mid w_1, \dots, w_{k-1})$$

In words: the probability of the text is the probability of the first token, times the probability of the second given the first, times the third given the first two, and so on.

So a model that can predict the next token well can, in principle, score or generate any text.

### The objective

Training adjusts the model's weights to make real text as probable as possible. [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) writes this as maximising

$$L = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1})$$

where $k$ is the context window. The same idea goes back to the first neural language model, [Bengio et al. (2003)](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf).

In practice the sign is flipped and the sum is averaged, giving a **loss** to minimise. That loss is called **cross-entropy**.

## How one training step works

1. Take a chunk of text and [tokenise](tokenisation.md) it.
2. Make two copies: the inputs (all tokens but the last) and the targets (all tokens but the first). The targets are the inputs shifted along by one.
3. Run the inputs through the model. Because of the causal mask, the output at each position depends only on that token and the ones before it (see [Self-attention](../02-architecture/self-attention.md)).
4. At each position, the model gives a probability to every token in the vocabulary.
5. Look up the probability it gave to the correct next token. Take the negative logarithm. This is the loss at that position.
6. Average over all positions and all sequences in the batch.
7. Adjust the weights to reduce that number (see [Backpropagation](../03-training/backpropagation.md) and [Optimisers](../03-training/optimisers-and-schedules.md)).

### One sequence gives many training examples

```python
tokens = ["The", "cat", "sat", "on", "the", "mat"]
inputs, targets = tokens[:-1], tokens[1:]          # targets are the inputs shifted by one
for i in range(len(inputs)):
    print(f"sees {inputs[:i + 1]}  ->  must predict {targets[i]!r}")
```

Output:

```
sees ['The']  ->  must predict 'cat'
sees ['The', 'cat']  ->  must predict 'sat'
sees ['The', 'cat', 'sat']  ->  must predict 'on'
sees ['The', 'cat', 'sat', 'on']  ->  must predict 'the'
sees ['The', 'cat', 'sat', 'on', 'the']  ->  must predict 'mat'
```

All five predictions come from a single forward pass. This is a large part of why transformers train efficiently.

![Animation: a six-token sentence is copied into inputs and targets, the targets slide one place left, and one pass through the model gives a loss at each of five positions](../../visuals/gifs/theory/01-foundations/next-token-shifted-targets.gif)

Animation: the sentence is copied into inputs and targets, and the targets slide one place left so that each sits above the input that must predict it. Position 3 sees only `The cat sat` and must predict `on`. One pass through the model does the same at all five positions. Each position then gets a loss from the probability the model gave its target, and the five losses are averaged into one number. The bar heights are made up for the drawing; the next section works through real numbers. Source: [language_modelling_objective.py](../../visuals/src/theory/01-foundations/language_modelling_objective.py).

## Cross-entropy loss, with numbers

Why the negative logarithm? It turns a probability into a measure of surprise.

| Probability given to the correct token | Loss, $-\ln p$ |
|---|---|
| 1.0 (certain and right) | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |

Being confidently wrong is punished heavily. Being right and confident costs nothing.

![Diagram: the loss plotted against the probability given to the correct token. It rises slowly from 0 at probability 1 to 0.69 at 0.5 and 2.30 at 0.1, then climbs almost vertically through 4.61 at 0.01 to 10.8 for an untrained model](../../visuals/diagrams/theory/01-foundations/surprise-curve.svg)

Diagram: the table as a curve. Read it from right to left. Halving the probability from 1 to 0.5 costs little, but below 0.1 the curve turns sharply upwards (yellow). It has no top: as the probability approaches zero, the loss grows without limit. The dashed line is where a model that has learned nothing starts, explained below the code. Source: [language_modelling_objective_diagrams.py](../../visuals/src/theory/01-foundations/language_modelling_objective_diagrams.py).

```python
import numpy as np

# The model's probability for the token that actually came next, at four positions
p_correct = np.array([0.50, 0.25, 0.10, 0.80])

loss_per_token = -np.log(p_correct)        # 1. "surprise" at each position
loss = loss_per_token.mean()               # 2. cross-entropy loss = average surprise
perplexity = np.exp(loss)                  # 3. perplexity = e ** loss

print(loss_per_token.round(3))             # [0.693 1.386 2.303 0.223]
print(loss.round(3))                       # 1.151
print(perplexity.round(2))                 # 3.16
print(np.log(50_000).round(2))             # 10.82: loss of a model guessing uniformly over 50,000 tokens
```

The last line is a useful sanity check. An untrained model with a 50,000-token vocabulary should start with a loss near 10.8. If it starts far above that, something is wrong.

## Perplexity

Perplexity is the loss in a more intuitive unit. The [Hugging Face guide](https://huggingface.co/docs/transformers/perplexity) defines it as the exponentiated average negative log-likelihood:

$$\text{PPL} = \exp\left(-\frac{1}{t}\sum_{i} \log p(x_i \mid x_{<i})\right)$$

How to read it:

- [Jurafsky and Martin](https://web.stanford.edu/~jurafsky/slp3/3.pdf) describe it as the "weighted average branching factor": roughly, how many tokens the model is choosing between at each step.
- A perplexity of 3.16, as in the example, means the model is on average as unsure as if it were picking uniformly from about three options.
- Lower is better. A perfect predictor would score 1.

Their textbook example: a language of three colour words, each equally likely, has perplexity 3. If "red" has probability 0.8, a test string that is mostly "red" scores 1.89.

### Cautions when comparing perplexities

| Issue | Why it matters |
|---|---|
| Tokenisation | Perplexity is per token, so models with different tokenisers are not directly comparable ([Hugging Face guide](https://huggingface.co/docs/transformers/perplexity)) |
| Amount of context | Scoring text in separate chunks gives each prediction less context and a worse score. For GPT-2 on WikiText-2 the same guide reports 19.44 with no overlap and 16.44 with a sliding window. |
| Model type | It is defined for left-to-right models, not for masked models such as BERT |
| Test data seen in training | Text close to the training data scores far better. In [Lee et al. (2021)](https://arxiv.org/pdf/2107.06499), one model scored 10.11 on test examples that near-duplicated training data, against 23.58 on unique ones. |

## Teacher forcing

During training, the model always sees the **true** previous tokens, even if it would have predicted something different. This is called teacher forcing.

| | Training | Generation |
|---|---|---|
| What the model conditions on | The real text | Its own earlier outputs |
| Positions computed | All at once | One at a time |

This mismatch has a name, **exposure bias**. [Bengio et al. (2015)](https://arxiv.org/pdf/1506.03099) describe the risk: at generation time, an early mistake is fed back in and can push the model into situations it never saw in training, where errors compound. Their proposed fix, scheduled sampling, sometimes feeds the model its own predictions during training. Large language models today are still trained with plain teacher forcing.

![Diagram: the sentence "The cat sat on the mat" in two lanes. In both, the model wrongly predicts "in" after "The cat sat". In training the true token "on" goes in next, and the later predictions are right. In generation "in" goes in next, and the model continues with "a box"](../../visuals/diagrams/theory/01-foundations/teacher-forcing.svg)

Diagram: the same mistake in two settings. Look at the token that goes in straight after it (yellow). In training it comes from the text, so one wrong guess does no harm to the next. In generation it is the wrong guess itself, and everything after is built on it. The mistake and the words after it are made up, and a real model does not always drift. Source: [language_modelling_objective_diagrams.py](../../visuals/src/theory/01-foundations/language_modelling_objective_diagrams.py).

## Variations

| Variation | What changes | Source |
|---|---|---|
| Label smoothing | The target is not 100% on the correct token; a small share (0.1 in the original transformer) is spread over the rest. It worsens perplexity but improved translation quality. | [Vaswani et al. (2017)](https://arxiv.org/pdf/1706.03762) |
| Masked language modelling | Hide some tokens and predict them from both sides. Used by encoder models such as BERT, not by generative LLMs. | [Devlin et al. (2018)](https://arxiv.org/pdf/1810.04805) |
| Auxiliary language-model loss | Keep the next-token loss as a secondary term while fine-tuning on another task | [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) |

## Why such a simple objective teaches so much

To predict the next token well across all kinds of text, a model has to pick up whatever makes text predictable: spelling, grammar, facts, the steps of an argument, the conventions of code.

[GPT-2's authors](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) framed it this way: a task is just a mapping from input to output, and both can be written as text. A model that is good at continuing text can therefore attempt a task with no task-specific training, simply by being shown it as text to continue.

## Common confusions

- **The model is not trained to be truthful or helpful.** It is trained to predict what comes next in its training text. Helpfulness comes later, from [instruction tuning](../03-training/instruction-tuning-and-chat-templates.md) and [preference tuning](../03-training/preference-and-alignment-tuning.md).
- **Loss and perplexity are the same information.** One is the exponential of the other.
- **"Cross-entropy" and "negative log-likelihood" mean the same thing here.** With one correct token per position, the two formulas are identical.
- **Low perplexity does not guarantee good generated text.** Perplexity measures prediction of real text under teacher forcing. Generation also depends on the [decoding strategy](../04-generation/decoding-and-sampling.md).

## Related concepts

- [Tokenisation](tokenisation.md)
- [Probability essentials](probability-essentials.md)
- [Transformer overview](../02-architecture/transformer-overview.md)
- [Backpropagation through a transformer](../03-training/backpropagation.md)
- [Optimisers and schedules](../03-training/optimisers-and-schedules.md)
- [Decoding and sampling](../04-generation/decoding-and-sampling.md)
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md): perplexity and bits per byte as evaluation tools, and what they miss

## Sources

- [Speech and Language Processing, chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf) (Jurafsky and Martin)
- [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (Bengio et al., 2003)
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Radford et al., 2018)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019)
- [Perplexity of fixed-length models, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/perplexity)
- [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/pdf/1506.03099) (Bengio et al., 2015)
- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/pdf/1810.04805) (Devlin et al., 2018)
- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/pdf/2107.06499) (Lee et al., 2021)
