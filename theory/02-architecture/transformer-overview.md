# Transformer overview

## In one sentence

A transformer language model takes a list of token IDs and, by passing them through a stack of identical layers, produces a probability for every possible next token.

## Why it matters

Every other file in this corpus zooms in on one part of this pipeline. This file is the map that shows where each part sits.

## The big picture

Modern LLMs are **decoder-only** transformers. The data flows in one direction:

![Diagram: token IDs pass through an embedding table and become the residual stream, which runs straight down through L identical layers. In each layer the stream feeds self-attention and then a feed-forward network, each after a normalisation, and each result is added back. A final normalisation, the unembedding and a softmax then give probabilities for the next token](../../visuals/diagrams/theory/02-architecture/decoder-only-transformer.svg)

Diagram: one stream of vectors (blue) runs from the embedding table to the unembedding. The layers never replace it. Each half of a layer reads from the stream, computes something and adds the result back (yellow). Position information is left out, because models add it in different places. Source: [transformer_overview_diagrams.py](../../visuals/src/theory/02-architecture/transformer_overview_diagrams.py).

## Step by step, with shapes

Take a prompt of $T$ tokens, a model width $D$ and a vocabulary of $V$ tokens.

1. **Tokenise.** Text becomes $T$ integers. See [Tokenisation](../01-foundations/tokenisation.md).
2. **Embed.** Each integer selects a row from a learned table of shape $V \times D$. The result is a $T \times D$ matrix: one vector per token.
3. **Add position information.** The model needs to know token order. See [Positional encoding](positional-encoding.md).
4. **Run $L$ layers.** Each layer has two sub-blocks:
   - [Self-attention](self-attention.md) lets each token gather information from earlier tokens.
   - A [feed-forward network](feed-forward-and-activations.md) transforms each token's vector on its own.
   - Each sub-block's output is added to its input. This running sum is the [residual stream](normalisation-and-residuals.md).
5. **Unembed.** A final $D \times V$ matrix turns each vector into $V$ scores, called logits.
6. **Softmax.** Logits become probabilities that sum to 1.
7. **Pick a token.** See [Decoding and sampling](../04-generation/decoding-and-sampling.md).

The shape stays $T \times D$ from step 2 until step 5. Layers refine the vectors; they never change the number of tokens or the width.

![Animation: four tokens become a table of numbers, pass through three identical layers and end as next-token probabilities](../../visuals/gifs/theory/02-architecture/transformer-forward-pass.gif)

Animation: the steps above for four tokens, drawn with $D = 6$ and three layers. Embedding fills a $T \times D$ table of numbers. In each layer, attention lets every token read from earlier tokens, and the feed-forward layer then works on each token alone. The table keeps its shape while the numbers in it change. At the end the last token's vector is unembedded into one probability per vocabulary token, and the tallest bar is the prediction. Every position is unembedded in the same way; only the last is drawn, because it is the one used when generating. The shades and bar heights are illustrative, not computed. The attention step is shown in detail in [Self-attention](self-attention.md). Source: [transformer_overview.py](../../visuals/src/theory/02-architecture/transformer_overview.py).

## One forward pass predicts at every position

- The output at position $t$ is the prediction for token $t+1$.
- During training, all $T$ predictions are scored against the real text at once. This is why training is efficient.
- During generation, only the last position's prediction is used. The chosen token is appended and the model runs again. This loop is why [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md) exists.

A causal mask inside attention stops position $t$ from seeing later positions, so the model cannot cheat during training. The original paper describes this as masking connections to subsequent positions ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)).

## From the 2017 design to today's models

The original transformer had an encoder and a decoder, built for translation. Today's LLMs keep only the decoder and have swapped several parts:

| Part | Original transformer (2017) | Typical modern LLM (LLaMA style) |
|---|---|---|
| Structure | Encoder and decoder | Decoder only |
| Normalisation | LayerNorm after each sub-block | RMSNorm before each sub-block |
| Position | Sinusoidal vectors added at the input | Rotary embeddings (RoPE) applied in every layer |
| Activation | ReLU | SwiGLU |
| Width of feed-forward layer | $4D$ | $\tfrac{2}{3} \cdot 4D$ with a gated design |

The left column is from [Attention Is All You Need](https://arxiv.org/pdf/1706.03762). The right column is from the [LLaMA paper](https://arxiv.org/pdf/2302.13971), which lists pre-normalisation with RMSNorm, SwiGLU and rotary embeddings as its three changes.

![Diagram: one layer of four designs side by side, each a stream that attention and then feed-forward read from and add to. From the 2017 transformer to GPT-2, normalisation moves in front of each block, positions become a learned table and ReLU becomes GELU. The Llama style brings RMSNorm, RoPE inside attention, grouped-query attention and SwiGLU. DeepSeek-V3 brings latent attention and 257 experts](../../visuals/diagrams/theory/02-architecture/block-line-up.svg)

Diagram: the table's changes inside one layer, with two more designs for context. The outline stays the same, and yellow marks what each design changed from the one to its left. The Llama column includes grouped-query attention, which the table leaves out because it is not one of the LLaMA paper's three changes. The 2017 model is shown by one encoder layer. [Model anatomy case studies](model-anatomy-case-studies.md) goes through the designs one by one. Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

## Typical sizes

The LLaMA paper gives these configurations:

| Model | Width $D$ | Heads | Layers $L$ |
|---|---|---|---|
| 6.7B | 4,096 | 32 | 32 |
| 13.0B | 5,120 | 40 | 40 |
| 32.5B | 6,656 | 52 | 60 |
| 65.2B | 8,192 | 64 | 80 |

For comparison, the 2017 base transformer used $D = 512$, 8 heads and 6 layers per stack.

## Counting parameters

Almost all parameters sit in two places per layer:

- **Attention**: four $D \times D$ matrices (query, key, value, output), so about $4D^2$.
- **Feed-forward**: about $8D^2$, for both the classic design ($2 \cdot D \cdot 4D$) and the gated SwiGLU design ($3 \cdot D \cdot \tfrac{8}{3}D$).

So each layer holds about $12D^2$ parameters, and the feed-forward block has twice as many as attention. The general formulas are in [How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/).

Check against the smallest LLaMA, with $D = 4096$ and $L = 32$, and assuming a vocabulary of $V = 32{,}000$ tokens:

1. Per layer: $12 \times 4096^2 \approx 201$ million.
2. All layers: $32 \times 201\text{M} \approx 6.44$ billion.
3. Embedding and unembedding tables: $2 \times 4096 \times 32{,}000 \approx 0.26$ billion.
4. Total: about 6.7 billion, matching the paper's stated size.

## Counting compute

Two rules of thumb are worth memorising:

- **Inference**: a forward pass costs about $2 \times$ (number of parameters) floating-point operations per token ([Pope et al., 2022](https://arxiv.org/pdf/2211.05102)).
- **Training**: about $6 \times$ (parameters) $\times$ (tokens), because the backward pass costs roughly twice the forward pass ([How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/)).

Both ignore the attention score computation itself, which only dominates when the context length $T$ exceeds about $8D$.

## Embedding and unembedding

- The embedding table maps token ID to vector. The unembedding matrix maps vector back to a score per token.
- They have the same shape, so some models share one matrix for both. This is called weight tying.
- [Press and Wolf (2017)](https://arxiv.org/pdf/1608.05859) showed that tying cuts parameters and lowers perplexity. The original transformer also shares these weights.
- [Embeddings and unembedding](../01-foundations/embeddings-and-unembedding.md) covers both matrices in full.

## Common confusions

- **"Decoder-only" still reads the prompt.** The name is historical. The prompt and the output go through the same stack.
- **Layers are identical in shape, not in weights.** Each layer has its own learned parameters.
- **The model outputs probabilities, not text.** Choosing a token is a separate step with its own settings.

## Related concepts

- [Self-attention](self-attention.md)
- [Positional encoding](positional-encoding.md)
- [Normalisation and residuals](normalisation-and-residuals.md)
- [Feed-forward layers and activations](feed-forward-and-activations.md)
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md)
- [Model anatomy case studies](model-anatomy-case-studies.md): real models' configurations side by side.
- [Before transformers](../01-foundations/before-transformers.md): what the transformer replaced.

## Sources

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
- [All the Transformer Math You Need to Know, How to Scale Your Model](https://jax-ml.github.io/scaling-book/transformers/)
- [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102) (Pope et al., 2022)
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/pdf/1608.05859) (Press, Wolf, 2017)
