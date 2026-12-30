# Before transformers

## In one sentence

Before 2017, language models were first tables of word counts and then networks that read text one word at a time, and each design failed in a way that explains a specific part of the transformer.

## Why it matters

- Most transformer design choices are answers to older problems. Attention, residual connections and subword tokens all predate the transformer.
- The vocabulary is still in use: perplexity, teacher forcing, encoder, decoder, hidden state and gradient clipping all come from this period.
- Recurrent ideas have returned. [State-space models and xLSTM](../02-architecture/alternative-sequence-models.md) are modern recurrent networks, so the old trade-offs are current again.
- It makes the transformer's costs easier to understand. It gave up something (constant memory per step) to gain something (parallel training and direct access to every earlier token).

## The task has not changed

Every model in this note does the same job as a modern LLM: estimate the probability of the next token given the tokens so far. The [language modelling objective](language-modelling-objective.md) covers that job in detail.

What changed over time is the answer to one question: **how is the history summarised?**

| Era | Summary of the history | Main limit |
|---|---|---|
| n-grams (1980s to 2000s) | The last few words, looked up in a table | Cannot generalise to unseen word sequences |
| Feed-forward neural models (2003) | The last few words, as learned vectors | Fixed, short window |
| Recurrent networks (2010s) | One vector, updated word by word | Forgets, and cannot be trained in parallel |
| Recurrent networks with attention (2014) | One vector plus a look back at every input word | Still sequential |
| Transformers (2017) | No summary: every earlier token is kept and consulted | Cost grows with the square of the length |

![Diagram: four small pictures of the words "the cat sat on the" leading to "mat". In the first only the last two words feed the prediction. In the RNN a vector is passed from word to word and only the last one feeds it. With attention, every one of those vectors feeds it. In the transformer every word feeds it directly](../../visuals/diagrams/theory/01-foundations/how-history-is-kept.svg)

Diagram: the routes by which earlier words reach the prediction (yellow). Each circle is the vector after one more word. The first panel uses a window of two words, and dashed words are out of reach. The third panel is simplified: the 2014 models were translators, so they looked back at the sentence being translated, not at their own output. Inside a transformer, the words also read each other before this last step. Source: [before_transformers_diagrams.py](../../visuals/src/theory/01-foundations/before_transformers_diagrams.py).

## Stage 1: n-gram models

### The idea

An n-gram model assumes the next word depends only on the previous $n-1$ words. This is called the **Markov assumption**. A bigram model ($n = 2$) uses only the previous word ([Jurafsky and Martin, chapter 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf)).

The probabilities come from counting:

$$P(w_t \mid w_{t-1}) = \frac{\text{count}(w_{t-1}, w_t)}{\text{count}(w_{t-1})}$$

Training is a single pass over the text. There are no gradients and no parameters other than the counts.

### Why it runs out of road

Two problems, both visible in the code further down.

1. **Sparsity.** Most word sequences never appear in any training set. Jurafsky and Martin give the example of Shakespeare: a vocabulary of 29,066 words allows about 844 million possible bigrams and about $7 \times 10^{17}$ possible 4-grams. Anything unseen gets probability zero.
2. **No notion of similarity.** The table treats "cat" and "dog" as unrelated symbols. Seeing "the cat sat" teaches it nothing about "the dog sat".

**Smoothing** patches the first problem by moving a little probability to unseen sequences. It is a patch, not a fix: in one textbook example, add-one smoothing cuts the effective count of "want to" from 608 to 238, because so much probability has to be given away.

Raising $n$ makes sparsity worse, so in practice the context stayed at a handful of words.

## Stage 2: neural language models with word vectors

[Bengio et al. (2003)](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) named the underlying problem the **curse of dimensionality**: modelling the joint distribution of 10 consecutive words from a 100,000-word vocabulary could involve $10^{50} - 1$ free parameters.

Their answer has two parts, and both survive in every LLM today:

1. Give each word a learned vector of real numbers. Their experiments used 30, 60 or 100 numbers per word.
2. Feed the vectors of the previous few words into a neural network that outputs a probability for every word in the vocabulary.

The vectors and the network are trained together. Words used in similar ways end up with similar vectors, so a sentence the model has never seen still gets a sensible probability if it is built from words similar to ones it has seen.

Results, as reported in the paper: test perplexity about 24% lower than the best n-gram on the Brown corpus and about 8% lower on AP News.

Two follow-ups mattered:

- **word2vec** ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)) made word vectors cheap, learning them from 1.6 billion words in under a day. Vectors became a standard input to other models.
- The modern [embedding table](embeddings-and-unembedding.md) is the direct descendant of Bengio's word feature vectors.

The remaining weakness: the network still saw a fixed window of a few words.

## Stage 3: recurrent neural networks (RNNs)

### The idea

An RNN removes the fixed window. It keeps a **hidden state**, a vector that is updated once per word:

$$h_t = \tanh(W h_{t-1} + U x_t)$$

Here $x_t$ is the current word's vector and $h_{t-1}$ is the state after the previous word. The same weights $W$ and $U$ are reused at every step. The state $h_t$ is then used to predict the next word.

In principle $h_t$ can carry information from any distance back. [Karpathy's 2015 post](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) shows what this bought: character-level RNNs that produced correctly nested XML and plausible LaTeX.

### Problem 1: the gradient vanishes or explodes

Training an RNN means sending gradients backwards through every time step (see [backpropagation](../03-training/backpropagation.md)). The gradient from step $t$ back to step $k$ is a product of $t - k$ matrices, one per step ([Pascanu, Mikolov and Bengio, 2013](https://arxiv.org/pdf/1211.5063)).

A product of many similar matrices behaves like a number raised to a power:

- If each factor shrinks things slightly, the product heads to zero. This is the **vanishing gradient**. The model cannot learn that a word 50 steps back mattered.
- If each factor grows things slightly, the product blows up. This is the **exploding gradient**. Training becomes unstable.

The same effect across the layers of a deep network is animated under [Seeing it happen](../03-training/initialisation-and-stability.md#seeing-it-happen).

Pascanu and co-authors proposed **gradient norm clipping** for the exploding case: if the gradient is longer than a threshold, rescale it. That trick is still standard in LLM training (see [optimisers and schedules](../03-training/optimisers-and-schedules.md)). Vanishing gradients had no such simple fix.

The same post by Karpathy notes the practical symptom: the model may forget which LaTeX environment it opened by the time it has to close it.

### The LSTM: a protected memory lane

The **long short-term memory** network (LSTM), introduced by Hochreiter and Schmidhuber in 1997, attacks the vanishing gradient directly. The clearest walkthrough is [Olah's "Understanding LSTM Networks"](https://colah.github.io/posts/2015-08-Understanding-LSTMs/).

An LSTM carries a second vector, the **cell state** $c_t$, updated like this:

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

- $f_t$ is the **forget gate**: numbers between 0 and 1 that decide how much old memory to keep.
- $i_t$ is the **input gate**: how much new information $\tilde{c}_t$ to write.
- $\odot$ means element-by-element multiplication.

The important detail is that the old memory is multiplied by a gate and then **added** to, not pushed through a squashing function. If the forget gate stays near 1, information and gradients pass through almost untouched.

![Diagram: three steps of two memories, drawn as straight lines. The LSTM's cell state is multiplied by a forget gate and has new content added through an input gate at each word. The ordinary RNN's hidden state is multiplied by weights, has the new word added, and then goes through a tanh box at each word](../../visuals/diagrams/theory/01-foundations/lstm-memory-lane.svg)

Diagram: follow each memory from left to right. The LSTM's lane (yellow) meets only a multiplication and an addition at each word. The RNN's is mixed by a full weight matrix instead of a gate, and then runs through `tanh` every time. New content for the LSTM is squashed before it is added, but the old memory never is. How the gates are computed, and the LSTM's output, are left out. Source: [before_transformers_diagrams.py](../../visuals/src/theory/01-foundations/before_transformers_diagrams.py).

A **GRU** (gated recurrent unit) is a simplified variant that merges the forget and input gates into one update gate and merges the cell and hidden states.

This additive path is the same idea as the transformer's [residual connection](../02-architecture/normalisation-and-residuals.md): give gradients a route that does not shrink them.

### Problem 2: one word at a time

To compute $h_{100}$ the network must first compute $h_1$ to $h_{99}$ in order. The work inside one sequence cannot be spread across a GPU's parallel hardware. [Vaswani et al. (2017)](https://arxiv.org/pdf/1706.03762) put it plainly: the sequential nature "precludes parallelization within training examples".

LSTMs fixed forgetting well enough to be useful. They did not fix this.

## The two problems in code

Part 1 builds a bigram model from a 20-word corpus. Parts 2 and 3 measure how much gradient survives a trip back through time.

```python
import numpy as np
from collections import Counter

# Part 1: a bigram model is a table of counts
corpus = "the cat sat on the mat . the dog sat on the log . the cat saw the dog .".split()
pairs = Counter(zip(corpus, corpus[1:]))          # how often word b follows word a
firsts = Counter(corpus[:-1])                     # how often word a is followed by anything

def p(nxt, prev):
    return pairs[(prev, nxt)] / firsts[prev]

vocab = sorted(set(corpus))
print(f"{len(corpus)} words, {len(vocab)} distinct, "
      f"{len(vocab) ** 2} possible bigrams, {len(pairs)} seen")
print(f"P(cat | the) = {p('cat', 'the'):.3f}")
print(f"P(sat | cat) = {p('sat', 'cat'):.3f}")
print(f"P(sat | dog) = {p('sat', 'dog'):.3f}")
print(f"P(saw | dog) = {p('saw', 'dog'):.3f}   <- never seen, so judged impossible")

# Part 2: how much of a gradient survives a trip back through a plain RNN
rng = np.random.default_rng(0)
d, steps = 32, 50
print("\nSize of d(h_t)/d(h_0) in a tanh RNN, by weight scale:")
for scale in (0.5, 1.0, 2.0):
    W = rng.normal(0, scale / np.sqrt(d), (d, d))
    h, J, sizes = np.zeros(d), np.eye(d), {}
    for t in range(1, steps + 1):
        h = np.tanh(W @ h + 0.1 * rng.normal(size=d))
        J = (np.diag(1 - h ** 2) @ W) @ J         # one more Jacobian in the product
        if t in (1, 10, 25, 50):
            sizes[t] = np.linalg.norm(J, 2)
    print(f"  scale {scale}: " + " | ".join(f"t={t}: {v:9.2e}" for t, v in sizes.items()))

# Part 3: the LSTM's cell state is carried forward by multiplying by a forget gate
print("\nSize of d(c_t)/d(c_0) along an LSTM cell state, by forget-gate value:")
for f in (0.5, 0.9, 0.99):
    print(f"  forget gate {f}: " + " | ".join(f"t={t}: {f ** t:9.2e}" for t in (1, 10, 25, 50)))
```

Output:

```text
20 words, 9 distinct, 81 possible bigrams, 14 seen
P(cat | the) = 0.333
P(sat | cat) = 0.500
P(sat | dog) = 0.500
P(saw | dog) = 0.000   <- never seen, so judged impossible

Size of d(h_t)/d(h_0) in a tanh RNN, by weight scale:
  scale 0.5: t=1:  8.87e-01 | t=10:  3.12e-03 | t=25:  1.94e-07 | t=50:  1.94e-14
  scale 1.0: t=1:  1.94e+00 | t=10:  6.32e+00 | t=25:  5.76e+00 | t=50:  6.75e+00
  scale 2.0: t=1:  3.65e+00 | t=10:  8.38e+01 | t=25:  1.76e+03 | t=50:  1.28e+04

Size of d(c_t)/d(c_0) along an LSTM cell state, by forget-gate value:
  forget gate 0.5: t=1:  5.00e-01 | t=10:  9.77e-04 | t=25:  2.98e-08 | t=50:  8.88e-16
  forget gate 0.9: t=1:  9.00e-01 | t=10:  3.49e-01 | t=25:  7.18e-02 | t=50:  5.15e-03
  forget gate 0.99: t=1:  9.90e-01 | t=10:  9.04e-01 | t=25:  7.78e-01 | t=50:  6.05e-01
```

Walking through it:

1. `pairs` counts each adjacent pair of words, and `firsts` counts how often each word has a successor. Dividing the two gives the bigram probability. That is the whole model.
2. The corpus has 9 distinct words, so 81 bigrams are possible. Only 14 appear. The rest have probability zero.
3. `P(sat | dog)` is 0.5 because "dog sat" appears. `P(saw | dog)` is 0, even though "cat saw" appears and cats and dogs behave alike in this text. The table cannot transfer what it learned about one word to another. This is the failure word vectors fix.
4. Part 2 builds a random tanh RNN and tracks the matrix `J`, the derivative of the current state with respect to the first state. Each step multiplies in one more factor.
5. With small weights (scale 0.5) the gradient has shrunk by 14 orders of magnitude after 50 steps. With large weights (scale 2.0) it has grown past 10,000. Only a narrow band in between stays usable, and real training does not stay in that band by itself.
6. Part 3 shows the LSTM's cell-state path, where the factor per step is just the forget gate. At 0.99, 60% of the signal survives 50 steps. At 0.5 it vanishes as fast as the plain RNN. The LSTM does not remove the problem. It makes "remember this" something the network can learn to do.

The RNN here is random and untrained, so the exact numbers mean little. The exponential pattern is the point.

## Stage 4: sequence to sequence, and the bottleneck

By 2014, LSTMs were good enough to try on translation.

### Encoder and decoder

[Sutskever, Vinyals and Le (2014)](https://arxiv.org/pdf/1409.3215) used two LSTMs:

1. An **encoder** reads the source sentence and ends with a fixed-size vector.
2. A **decoder** starts from that vector and writes the translation one word at a time.

[Cho et al. (2014)](https://arxiv.org/abs/1406.1078) proposed the same encoder-decoder shape, with the gated unit that became the GRU.

Sutskever's model had 4 LSTM layers of 1,000 cells each. An ensemble of five reached 34.81 BLEU on English-to-French, against 33.30 for a strong phrase-based system. (BLEU is a translation score based on word overlap with reference translations. Higher is better.)

One odd detail shows the strain the design was under. Feeding the source sentence in **reverse** improved BLEU from 25.9 to 30.6. Reversal puts the first source words next to the first target words, shortening the distance the information has to survive.

### The bottleneck

The whole source sentence, however long, had to fit in one vector. [Bahdanau, Cho and Bengio (2015)](https://arxiv.org/pdf/1409.0473) identified this fixed-length vector as a bottleneck and showed that the basic encoder-decoder got worse as sentences got longer.

## Stage 5: attention, added to RNNs

Bahdanau's fix was to stop throwing away the encoder's intermediate states.

1. Keep the encoder's hidden state for every source word. Call them annotations.
2. Each time the decoder is about to write a word, score every annotation for relevance to the current decoder state.
3. Turn the scores into weights that sum to 1.
4. Take the weighted sum of the annotations as a **context vector**, and use it to help predict the next word.

The scoring network is trained along with everything else, so the model learns what to look at. The paper calls this learning to "align and translate" jointly.

The result: no drop in quality on sentences of 50 words or more, where the basic model fell away.

This is recognisably the attention in [self-attention](../02-architecture/self-attention.md): scores, a softmax, a weighted sum. Two things were still different:

- It connected a decoder to an encoder. It did not connect a sequence to itself.
- The RNNs were still there, still reading one word at a time.

Attention-equipped LSTMs went into production. Google's neural translation system used 8 encoder and 8 decoder LSTM layers with attention and residual connections, and cut translation errors by an average of 60% against the earlier phrase-based system in human evaluations ([Wu et al., 2016](https://arxiv.org/abs/1609.08144)). It also used wordpieces, an early form of [subword tokenisation](tokenisation.md).

![Animation: an encoder-decoder squeezing a sentence through one vector, then attention letting the decoder look back at every source word](../../visuals/gifs/theory/01-foundations/seq2seq-bottleneck-to-attention.gif)

Animation: first, only the encoder's last state reaches the decoder, so the whole sentence must fit in one vector. With attention every encoder state is kept, and for each output word the decoder weighs all of them and blends them into a context vector. The sentence and the weights are illustrative, chosen so that the word order differs between the two languages. Source: [before_transformers.py](../../visuals/src/theory/01-foundations/before_transformers.py).

## Stage 6: remove the recurrence

The transformer's argument, in [Attention Is All You Need](https://arxiv.org/pdf/1706.03762), was that once attention is doing the long-range work, the recurrence is only getting in the way. So the paper kept attention and dropped recurrence and convolution entirely.

The paper's own comparison of layer types explains the trade:

| | Recurrent layer | Self-attention layer |
|---|---|---|
| Work per layer | $O(n \cdot d^2)$ | $O(n^2 \cdot d)$ |
| Steps that must run in sequence | $O(n)$ | $O(1)$ |
| Longest path between two positions | $O(n)$ | $O(1)$ |

Here $n$ is the sequence length and $d$ is the vector width.

- **Sequential steps drop from $n$ to 1.** All positions are processed at once, so a GPU can be kept busy.
- **Path length drops from $n$ to 1.** Any token can read any earlier token directly. Nothing has to survive a long chain of updates, so the vanishing-gradient problem across time disappears.
- **Work per layer goes up with the square of the length.** This is the price, and the reason for [long-context attention variants](../02-architecture/long-context-attention-variants.md).

The base model trained in 12 hours on 8 GPUs. The large model took 3.5 days and reached 28.4 BLEU on English-to-German, more than 2 BLEU above the previous best.

With recurrence gone, the model had no built-in sense of word order, which is why [positional encoding](../02-architecture/positional-encoding.md) had to be added.

## The other half of the story: pretraining

The transformer was an architecture. The second ingredient of modern LLMs, pretraining on unlabelled text and then adapting, was established with LSTMs first.

- **ELMo** ([Peters et al., 2018](https://arxiv.org/abs/1802.05365)) took word representations from the internal states of a bidirectional LSTM language model. Adding them improved the state of the art on six tasks.
- **ULMFiT** ([Howard and Ruder, 2018](https://arxiv.org/abs/1801.06146)) fine-tuned a pretrained LSTM language model for classification. With 100 labelled examples it matched training from scratch on 100 times more data.

BERT and GPT then applied the same recipe to transformers, which trained faster on more data. See [encoder, decoder and encoder-decoder models](../02-architecture/encoder-decoder-models.md).

## What each stage contributed

| Idea | First seen in | Where it lives now |
|---|---|---|
| Predict the next token, score with perplexity | n-gram models | [Language modelling objective](language-modelling-objective.md) |
| Learned word vectors | Bengio et al. (2003) | [Embeddings](embeddings-and-unembedding.md) |
| Gradient clipping | RNN training | [Optimisers and schedules](../03-training/optimisers-and-schedules.md) |
| An additive path that protects gradients | LSTM cell state | [Residual connections](../02-architecture/normalisation-and-residuals.md) |
| Encoder and decoder | seq2seq | [Encoder-decoder models](../02-architecture/encoder-decoder-models.md) |
| Attention | Bahdanau et al. (2015) | [Self-attention](../02-architecture/self-attention.md) |
| Subword units | Neural machine translation | [Tokenisation](tokenisation.md) |
| Pretrain, then fine-tune | ELMo, ULMFiT | [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md) |

## Recurrence has not gone away

The transformer's weakness is that its memory grows with every token (the [KV cache](../../hardware-engineering/02-inference-optimisation/kv-caching.md)), while an RNN's state stays the same size. That keeps recurrent designs interesting.

- **xLSTM** ([Beck et al., 2024](https://arxiv.org/abs/2405.04517)) rebuilds the LSTM with exponential gating and a matrix-valued memory that can be trained in parallel.
- A 2026 follow-up trained 640 models from 80 million to 7 billion parameters and reported that xLSTM reached lower loss than a Llama-style transformer at the same training compute, with generation time per step that did not grow with prompt length ([Beck et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/aa1d8cf866c4a684ef2e066dd200f8e4-Paper-Conference.pdf)). The authors note their speed comparison is single-GPU and not exhaustive.

These are the xLSTM authors' own results. Frontier models remain transformers. The wider picture is in [alternative sequence models](../02-architecture/alternative-sequence-models.md).

## Trade-offs

| Model family | Memory of the past | Cost to process $n$ tokens | Parallel training within a sequence | Reach |
|---|---|---|---|---|
| n-gram | Last $n-1$ words, exactly | Table lookups | Counting is trivially parallel | A few words |
| RNN or LSTM | One fixed-size vector | Proportional to $n$ | No | Long in principle, lossy in practice |
| RNN with attention | Fixed vector plus all encoder states | Proportional to source length times target length | No | Whole source sentence |
| Transformer | Every earlier token | Proportional to $n^2$ | Yes | Whole context window |

## Common confusions

- **"Transformers invented attention."** Attention was introduced for RNN translation models about three years earlier. The transformer's contribution was to rely on attention alone.
- **"LSTMs solved the vanishing gradient."** They gave the network a way to learn to keep information. Gradients still shrink whenever the forget gate is below 1, as Part 3 of the code shows.
- **"RNNs lost because they were less accurate."** They lost mainly on training speed. A model that trains in parallel can be fed far more data in the same time, and scale won.
- **"n-grams are obsolete."** The model is, the ideas are not. Perplexity, smoothing-style reasoning and the next-word framing all carry over. Count-based statistics are still used in data filtering and in [memorisation tests](../08-safety/memorisation-and-privacy.md).
- **"An RNN's hidden state and a transformer's context window are the same kind of memory."** The hidden state is a fixed-size lossy summary. The context window keeps every token and re-reads them at each step.
- **"Encoder-decoder means transformer."** The encoder-decoder shape came from LSTM translation models. The original transformer inherited it.

## Related concepts

- [Language modelling objective](language-modelling-objective.md): the task all of these models share.
- [Embeddings and unembedding](embeddings-and-unembedding.md): the descendant of learned word vectors.
- [Self-attention](../02-architecture/self-attention.md): attention applied within one sequence.
- [Transformer overview](../02-architecture/transformer-overview.md): the architecture that replaced recurrence.
- [Normalisation and residuals](../02-architecture/normalisation-and-residuals.md): the additive path, generalised.
- [Positional encoding](../02-architecture/positional-encoding.md): what had to be added once recurrence was removed.
- [Encoder, decoder and encoder-decoder models](../02-architecture/encoder-decoder-models.md): what became of the seq2seq shape.
- [Alternative sequence models](../02-architecture/alternative-sequence-models.md): modern recurrent and state-space designs.
- [Backpropagation through a transformer](../03-training/backpropagation.md): how gradients flow in the replacement.

## Sources

- Jurafsky and Martin, [Speech and Language Processing, chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf)
- Bengio et al. (2003), [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- Mikolov et al. (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- Olah (2015), [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- Karpathy (2015), [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- Pascanu, Mikolov and Bengio (2013), [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/pdf/1211.5063)
- Cho et al. (2014), [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078)
- Sutskever, Vinyals and Le (2014), [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/pdf/1409.3215)
- Bahdanau, Cho and Bengio (2015), [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/pdf/1409.0473)
- Wu et al. (2016), [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144)
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/pdf/1706.03762)
- Peters et al. (2018), [Deep contextualized word representations](https://arxiv.org/abs/1802.05365)
- Howard and Ruder (2018), [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146)
- Beck et al. (2024), [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)
- Beck et al. (2026), [xLSTM Scaling Laws: Competitive Performance with Linear Time-Complexity](https://proceedings.iclr.cc/paper_files/paper/2026/file/aa1d8cf866c4a684ef2e066dd200f8e4-Paper-Conference.pdf)
