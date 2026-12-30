# Encoder, decoder and encoder-decoder models

## In one sentence

Transformers come in three shapes that differ in what each position is allowed to look at: an encoder sees the whole text in both directions, a decoder sees only what came before, and an encoder-decoder uses the first to read an input and the second to write an output.

## Why it matters

- The names explain the model families: BERT is an encoder, GPT is a decoder, T5 is an encoder-decoder.
- The shape decides what the model is good at. Seeing both directions suits understanding. Seeing only the past suits generation.
- Today's LLMs are almost all decoder-only, but encoders still do most retrieval and classification work.

## The one real difference: the attention mask

All three are built from the same blocks: [self-attention](self-attention.md), [feed-forward layers](feed-forward-and-activations.md), and [normalisation with residuals](normalisation-and-residuals.md).

What differs is the mask applied inside attention:

| Type | Each position can attend to | Called |
|---|---|---|
| Encoder | Every position, before and after | Bidirectional |
| Decoder | Itself and earlier positions only | Causal, or left-to-right |
| Encoder-decoder | Encoder: everything. Decoder: its own past, plus the whole encoder output | Both, joined by cross-attention |

Everything else follows from this: the training objective each can use, and the jobs each is suited to.

## The original: encoder-decoder

The transformer of [Vaswani et al. (2017)](https://arxiv.org/pdf/1706.03762) was built for translation, and has both halves:

1. **Encoder.** A stack of 6 layers reads the source sentence. Each layer has self-attention and a feed-forward block.
2. **Decoder.** A stack of 6 layers writes the translation one token at a time. Each layer has a third component in between.
3. **Cross-attention** is that third component. Its queries come from the decoder, and its keys and values come from the encoder's output. So every position in the decoder can look at every position of the input sentence.

In short: the encoder builds a representation of the input, and the decoder consults it while writing.

![Diagram: three models built from the same parts. The encoder's self-attention joins every position to every other, and the decoder's joins each position only to itself and earlier ones. The encoder-decoder has both halves, linked by cross-attention from the encoder's output into the decoder.](../../visuals/diagrams/theory/02-architecture/three-transformer-shapes.svg)

Diagram: in each attention box, a position in the lower row looks at the positions it is joined to in the upper row. The bright lines follow the second position: it sees everything in an encoder, and only the first two in a decoder. Cross-attention (yellow) is the only link between the halves, and every decoder layer has one. The outline behind each frame stands for the other layers. Normalisation and shortcuts are left out. Source: [encoder_decoder_models_diagrams.py](../../visuals/src/theory/02-architecture/encoder_decoder_models_diagrams.py).

## Encoder-only: BERT

[BERT](https://arxiv.org/pdf/1810.04805) keeps only the encoder. Its name stands for Bidirectional Encoder Representations from Transformers.

### The objective: masked language modelling

A bidirectional model cannot be trained to predict the next token, because it can already see it. So BERT hides tokens and asks the model to fill them in:

1. Choose 15% of the token positions at random.
2. Of those, replace 80% with a special `[MASK]` token, 10% with a random token, and leave 10% unchanged.
3. Train the model to predict the original token at each chosen position.

The 80/10/10 split exists because `[MASK]` never appears when the model is later used. Mixing in random and unchanged tokens reduces that mismatch.

BERT added a second task, next sentence prediction: given two sentences, say whether the second really followed the first. [RoBERTa](https://arxiv.org/pdf/1907.11692) later removed it, changed the masking pattern dynamically during training, and trained longer on more data. Its authors concluded that BERT had been significantly undertrained.

### What it is used for

BERT is not used to generate text. It produces a vector for each token, and a small extra layer on top is fine-tuned for a task such as classification.

Sizes were modest: 110 million parameters for BERT-Base and 340 million for BERT-Large.

## Decoder-only: GPT

[GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) keeps only the decoder: a 12-layer decoder-only transformer with masked self-attention. With no encoder to consult, there is no cross-attention either.

- **Objective.** Predict the next token. See [The language modelling objective](../01-foundations/language-modelling-objective.md).
- **Why the mask is essential.** It lets one forward pass train on every position at once, with no position able to see its own answer.
- **Use.** GPT-1 was still fine-tuned per task. [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) showed that a larger model of the same kind could do tasks zero-shot, with the task described in the prompt.

That last point is what made the decoder the general-purpose design. Any task that can be written as "text in, text out" becomes "continue this text".

## Encoder-decoder revisited: T5 and BART

Two models brought pretraining to the full encoder-decoder.

**[T5](https://arxiv.org/pdf/1910.10683)** treats every task as text-to-text. Translation, classification and summarisation all take text in and produce text out.

- Its pretraining objective drops 15% of the tokens and replaces each run of dropped tokens with one sentinel token.
- The decoder is trained to output the missing spans.
- The largest version has about 11 billion parameters.

**[BART](https://arxiv.org/pdf/1910.13461)** corrupts text with a noising function and trains the model to reconstruct the original. Its authors describe it as generalising BERT, through the bidirectional encoder, and GPT, through the left-to-right decoder.

## Seeing the difference in code

```python
import numpy as np
rng = np.random.default_rng(0)
T, d = 5, 8                                           # sequence length, vector width

def attention(x_q, x_kv, mask):                       # one attention head, random weights
    Wq, Wk, Wv = (np.random.default_rng(s).normal(size=(d, d)) / np.sqrt(d) for s in (1, 2, 3))
    scores = (x_q @ Wq) @ (x_kv @ Wk).T / np.sqrt(d)
    scores = np.where(mask, scores, -np.inf)          # blocked pairs get a score of minus infinity
    w = np.exp(scores - scores.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    return w @ (x_kv @ Wv)

full   = np.ones((T, T), dtype=bool)                  # encoder: every position sees every position
causal = np.tril(full)                                # decoder: position t sees positions 0..t only
print(causal.astype(int))

# Change the LAST token only, and see which output positions notice
x = rng.normal(size=(T, d)); x2 = x.copy(); x2[-1] += 1.0
for name, mask in (("encoder", full), ("decoder", causal)):
    changed = np.abs(attention(x, x, mask) - attention(x2, x2, mask)).max(-1) > 1e-9
    print(name, changed.astype(int))

# Cross-attention: 3 decoder positions each read all 5 encoder outputs
dec = rng.normal(size=(3, d))
out = attention(dec, x, np.ones((3, T), dtype=bool))
print(out.shape)

# BERT-style corruption: pick 15% of positions; 80% -> [MASK], 10% -> random token, 10% -> unchanged
n = 1_000_000
picked = rng.random(n) < 0.15
r = rng.random(n)
print(f"picked {picked.mean():.3f}  mask {(picked & (r < 0.8)).mean():.3f}  "
      f"random {(picked & (r >= 0.8) & (r < 0.9)).mean():.3f}  kept {(picked & (r >= 0.9)).mean():.3f}")
```

Output:

```
[[1 0 0 0 0]
 [1 1 0 0 0]
 [1 1 1 0 0]
 [1 1 1 1 0]
 [1 1 1 1 1]]
encoder [1 1 1 1 1]
decoder [0 0 0 0 1]
(3, 8)
picked 0.150  mask 0.120  random 0.015  kept 0.015
```

Walking through it:

1. **`attention`** is a single attention head with fixed random weights. `mask` says which pairs of positions may interact. Blocked pairs get a score of minus infinity, which the softmax turns into a weight of zero.
2. **The masks.** `full` allows everything. `causal` is a lower triangle: row $t$ has ones only up to column $t$.
3. **The test.** Change only the last token and see which output positions change.
   - Encoder: all five change. Every position can see the last token.
   - Decoder: only the last one changes. Earlier positions cannot see the future.
4. **Cross-attention.** Three decoder positions supply queries, five encoder outputs supply keys and values. The result has one vector per decoder position.
5. **BERT's corruption.** Over a million positions, 15% are picked: 12% become `[MASK]`, 1.5% a random token, and 1.5% stay as they are.

The decoder result in step 3 is also what makes [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md) possible. Since earlier positions never change when a token is appended, their work can be stored and reused.

![Animation: a full mask and a causal mask side by side, showing which outputs change when the last input token is swapped](../../visuals/gifs/theory/02-architecture/mask-full-vs-causal.gif)

Animation: step 3 of the code above. Each row of a grid shows the inputs one output may see. When the last token is swapped, every encoder output changes (1 1 1 1 1) but only the last decoder output does (0 0 0 0 1). The four unchanged outputs are what a KV cache keeps; the [KV caching animation](../../hardware-engineering/02-inference-optimisation/kv-caching.md#how-it-works-step-by-step) shows the saving. Source: [encoder_decoder_models.py](../../visuals/src/theory/02-architecture/encoder_decoder_models.py).

## Which is better?

It depends on the job, and the evidence is more mixed than the current dominance of decoders suggests.

- The T5 paper compared the shapes directly, in its own fine-tuning setting. The encoder-decoder with a denoising objective performed best on every task it tried, at the same computational cost as a decoder-only model with half the parameters.
- [ModernBERT](https://arxiv.org/pdf/2412.13663) argues that encoders remain the workhorse of many production systems, with a strong balance of quality and size for retrieval and classification. Its updated design handles sequences of 8,192 tokens.
- [LLM2Vec](https://arxiv.org/pdf/2404.05961) goes the other way: it turns a decoder-only LLM into a text encoder by enabling bidirectional attention and then training briefly.

## Comparison

| | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| Example | BERT, RoBERTa, ModernBERT | GPT family, Llama, most LLMs | Original transformer, T5, BART |
| Attention | Bidirectional | Causal | Both, plus cross-attention |
| Pretraining objective | Fill in masked tokens | Predict the next token | Reconstruct corrupted or missing text |
| Generates text | No | Yes | Yes |
| Typical use | Classification, retrieval, embeddings | General-purpose generation | Translation, summarisation |
| Reuse of earlier work when generating | Not applicable | Yes, through the KV cache | Yes, in the decoder; the input is encoded once |

## Why decoder-only became the default

These are common explanations, offered as reasoning rather than as results from a single paper:

- **One objective fits all text.** Next-token prediction needs no masking scheme and no split into input and output.
- **One stack is simpler.** The prompt and the answer pass through the same layers, with no cross-attention.
- **Everything is a continuation.** Instructions, examples and answers are all just text in the context, which is what makes prompting work.
- **Caching.** The causal mask allows earlier computation to be reused as text grows.

## Common confusions

- **"Decoder-only" models still read the prompt.** The name is historical. The prompt goes through the same stack as the output.
- **An encoder is not a tokeniser.** Tokenisation happens before any of these models. An encoder is a stack of transformer layers.
- **"Masked" has two meanings.** A masked language model hides input tokens (BERT). Masked self-attention hides future positions (GPT). They are unrelated mechanisms.
- **Bidirectional does not mean two passes.** One pass, in which every position attends to both sides.
- **Encoders are not obsolete.** Search and classification systems still rely on them. See [Embedding-model training](../03-training/embedding-model-training.md).

## Related concepts

- [Transformer overview](transformer-overview.md): the decoder-only data flow in detail.
- [Self-attention](self-attention.md): queries, keys, values and the causal mask.
- [The language modelling objective](../01-foundations/language-modelling-objective.md): next-token prediction.
- [Embedding-model training](../03-training/embedding-model-training.md): where encoders are used today.
- [Fine-tuning and PEFT](../03-training/fine-tuning-and-peft.md): adapting a pretrained model to a task.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): the efficiency the causal mask allows.
- [Multimodal architectures](multimodal-architectures.md): vision and audio encoders attached to LLMs.

## Sources

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/pdf/1810.04805) (Devlin et al., 2018)
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/pdf/1907.11692) (Liu et al., 2019)
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Radford et al., 2018)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019)
- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/pdf/1910.10683) (Raffel et al., 2019)
- [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/pdf/1910.13461) (Lewis et al., 2019)
- [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/pdf/2412.13663) (Warner et al., 2024)
- [LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders](https://arxiv.org/pdf/2404.05961) (BehnamGhader et al., 2024)
