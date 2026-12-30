# KV caching

## In one sentence

When generating text one token at a time, the model saves the attention keys and values it has already computed for earlier tokens, so each new step only has to process the one new token.

## Why it matters

- Without it, generating a long reply would redo almost all of its work at every step.
- It is switched on in every serious inference system. Most other inference topics (batching, paged memory, prompt caching, grouped-query attention) are about managing this cache.
- It trades compute for memory. The cache can become the largest consumer of GPU memory after the weights.

## The problem it solves

Recall the [generation loop](../../theory/04-generation/decoding-and-sampling.md): run the model, pick a token, append it, run the model again.

Done naively, step 1,000 re-processes all 999 earlier tokens just to produce one new one. [How to Scale Your Model](https://jax-ml.github.io/scaling-book/inference/) puts the total cost of generating $n$ tokens this way at $O(n^2)$ in the feed-forward layers and $O(n^3)$ in attention.

## The key observation

In a causal model, a token can only see earlier tokens (see [Self-attention](../../theory/02-architecture/self-attention.md)). Therefore:

- Adding a new token at the end cannot change anything computed for the earlier tokens.
- Their vectors at every layer are final the moment they are computed.

So what do later tokens need from earlier ones? Look at the attention formula. A new token brings its own **query**. It compares that query against the **keys** of earlier tokens and collects their **values**. Keys and values are the only things it reads from the past.

Hence: store every token's key and value vectors, at every layer, and never recompute them.

## How it works, step by step

There are two phases, described in [Pope et al. (2022)](https://arxiv.org/pdf/2211.05102) and the [scaling book](https://jax-ml.github.io/scaling-book/inference/).

**Prefill** (process the prompt):

1. Run all prompt tokens through the model in one parallel pass.
2. At every layer, save each token's key and value vectors. This is the KV cache.
3. Keep the output for the last position. It predicts the first new token.

**Decode** (generate), repeated per token:

1. Pick the next token from the latest output.
2. Run only that one token through the model.
3. At each layer, compute its query, key and value.
4. Attend: compare its query with all cached keys plus its own, and blend the matching values.
5. Append its key and value to the cache.
6. Use its output to predict the following token.

![Animation: generating four tokens with and without a KV cache](../../visuals/gifs/hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif)

Animation: the same four tokens generated twice. Without a cache, every step pushes all earlier tokens through the model again (18 token passes in total). With a cache, each token's keys and values are computed once and kept, so each decode step processes only the new token (6 passes). The loop itself, without the cost, is animated in [Autoregressive generation loop](../../theory/04-generation/autoregressive-generation-loop.md#the-loop). Why the cached work stays valid is animated in [Encoder, decoder and encoder-decoder models](../../theory/02-architecture/encoder-decoder-models.md#seeing-the-difference-in-code). Source: [kv_caching.py](../../visuals/src/hardware-engineering/02-inference-optimisation/kv_caching.py).

## A runnable check

This reuses `softmax`, `causal_self_attention`, `X`, `Wq`, `Wk`, `Wv` from the [self-attention example](../../theory/02-architecture/self-attention.md).

```python
def attend_with_cache(x_new, cache, Wq, Wk, Wv):
    q = x_new @ Wq                              # query for the new token only
    cache["K"].append(x_new @ Wk)               # compute its key and value once...
    cache["V"].append(x_new @ Wv)               # ...and keep them
    K, V = np.stack(cache["K"]), np.stack(cache["V"])
    a = softmax(q @ K.T / np.sqrt(K.shape[-1])) # one row of scores, not a T x T matrix
    return a @ V

cache = {"K": [], "V": []}
cached = np.stack([attend_with_cache(x, cache, Wq, Wk, Wv) for x in X])
full, _ = causal_self_attention(X, Wq, Wk, Wv)
print(np.allclose(cached, full))                # True
```

Two things to notice:

- The result is identical to full attention. KV caching is exact, not an approximation.
- No causal mask is needed. The cache only ever contains the past.

## What it saves

Per decode step, for a sequence of length $n$ so far:

| | Without cache | With cache |
|---|---|---|
| Tokens run through the feed-forward layers | $n$ | 1 |
| Attention score table | $n \times n$ | $1 \times n$ |

## What it costs: memory

Each token stores one key and one value vector per KV head per layer:

$$\text{bytes per token} = 2 \times (\text{bytes per number}) \times (\text{layers}) \times (\text{KV heads}) \times (\text{head size})$$

Worked example for a LLaMA-style 7B model (32 layers, 32 heads of size 128, 16-bit numbers; dimensions from the [LLaMA paper](https://arxiv.org/pdf/2302.13971)):

1. Per layer, keys: $32 \times 128 = 4{,}096$ numbers. Same again for values.
2. Per token: $2 \times 2 \text{ bytes} \times 32 \times 4{,}096 = 524{,}288$ bytes, about 0.5 MB.
3. For a 4,096-token conversation: about 2 GB.
4. For 32 such conversations at once: about 64 GB, far more than the 13 GB of weights.

![Diagram: A long box, 32 layers high and 32 heads deep, with one slice for every token. The last slice is pulled out and shown face on as two square tables of 32 by 32 cells, one for keys and one for values, 524,288 bytes in all. Bars underneath show 2 GB for one conversation of 4,096 tokens, 64 GB for 32 of them, and 13 GB for the weights.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/cache-size-box.svg)

Diagram: every new token adds one slice (yellow) to the box, and none is ever recomputed. The slice never changes size, so the cache grows in step with the conversation. The bars are to scale. The box is not: it shows 27 slices where a full conversation has 4,096. Source: [kv_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/kv_caching_diagrams.py).

Published examples of the same arithmetic:

| Model | Per token | Source |
|---|---|---|
| OPT-13B | 800 kB, so 1.6 GB for 2,048 tokens | [vLLM paper](https://arxiv.org/pdf/2309.06180) |
| 52B model, 64 layers, width 8,192 | About 2 MB | [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) |

## What it costs: memory traffic

The cache is not just stored. It is read in full on every decode step.

- With one new token per step, attention does very little arithmetic per byte loaded. The [scaling book](https://jax-ml.github.io/scaling-book/inference/) shows this ratio is low and does not improve as the sequence grows, so attention during generation is always memory-bound (see [the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)).
- At large batch sizes and long sequences (the paper's example is 2,048+ tokens with a batch of 512+), loading the KV cache takes longer than loading the weights ([Pope et al., 2022](https://arxiv.org/pdf/2211.05102)).
- The same book gives a lower bound on step time at small batch: (batch size × KV cache size + parameter size) ÷ memory bandwidth.

## Ways to shrink or manage the cache

| Technique | Idea | Where to read more |
|---|---|---|
| Grouped-query and multi-query attention | Fewer key/value heads, so fewer numbers per token | [Self-attention](../../theory/02-architecture/self-attention.md) |
| Cache quantisation | Store keys and values at lower precision | [KV cache compression and tiering](kv-cache-compression-and-tiering.md) |
| Paged allocation | Allocate the cache in small blocks to avoid waste | [Batching and PagedAttention](batching-and-paged-attention.md) |
| Token eviction | Drop the keys and values of tokens unlikely to matter again | [KV cache compression and tiering](kv-cache-compression-and-tiering.md) |
| Offloading and tiering | Move idle caches to CPU memory, SSD or remote storage | [KV cache compression and tiering](kv-cache-compression-and-tiering.md) |
| Prefix sharing | Share cache blocks between requests with the same opening | Next section, and [Prompt and prefix caching](prompt-and-prefix-caching.md) |

![Diagram: three rows, each with eight query heads. Multi-head attention gives them eight key and value heads, grouped-query attention two, and multi-query attention one. The cache on the right shrinks from full size to a quarter and an eighth.](../../visuals/diagrams/theory/02-architecture/mha-gqa-mqa.svg)

Diagram: the first row of the table. When several query heads share one key and value head, each token adds fewer numbers to the cache (yellow): a quarter with two groups, an eighth with one. Queries are not cached, so all eight can stay. Eight heads and two groups are example numbers. Source: [self_attention_diagrams.py](../../visuals/src/theory/02-architecture/self_attention_diagrams.py).

## Prompt caching: reusing the cache across requests

Because a token's keys and values depend only on the tokens before it, two requests that start with the same text have identical cache entries for that shared start.

This is the basis of **prompt caching** (also called prefix caching):

1. A request arrives. The server checks whether it has a stored KV cache for the beginning of the prompt.
2. If so, it skips prefill for that part and only processes what is new.
3. The match must be exact and must start from the first token. Any change invalidates everything after it.

How vLLM does it, from its [prefix caching design document](https://docs.vllm.ai/en/latest/design/prefix_caching/):

- The KV cache is stored in fixed-size blocks. Each full block gets a hash computed from its own tokens and the hash of the block before it.
- The chain of hashes means a block is only reused when the entire prefix matches.
- Unused blocks are evicted least-recently-used first.

Hosted APIs expose the same mechanism:

| Provider | What their docs describe |
|---|---|
| [OpenAI](https://platform.openai.com/docs/guides/prompt-caching) | The cache stores KV tensors for an unchanged prefix, not the text. A minimum prefix of 1,024 tokens applies on current models. Cached input is billed at a fraction of the normal rate. |
| [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | Cache breakpoints are set with `cache_control`. The default lifetime is 5 minutes, refreshed on each use. Writes cost 1.25× the base input price and reads generally 0.1×. |

Prices and minimums change often, so check the linked pages before relying on them.

Practical rule: put stable content (system prompt, tool definitions, reference documents) first, and changing content (the user's latest message) last.

The full treatment, including eviction, pricing arithmetic, prompt design rules and privacy, is in [Prompt and prefix caching](prompt-and-prefix-caching.md).

## Common confusions

- **The cache does not store text or final answers.** It stores intermediate key and value tensors for one specific model.
- **Queries are not cached.** A token's query is used once, when that token is processed, and never again.
- **Caching does not speed up generating the output.** Prompt caching removes prefill work. The decode steps still run one at a time.
- **It only works for causal models.** If earlier tokens could see later ones, their keys and values would change as text was added.

## Related concepts

- [Self-attention](../../theory/02-architecture/self-attention.md)
- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [Batching and PagedAttention](batching-and-paged-attention.md)
- [Quantisation](quantisation.md)
- [Prompt and prefix caching](prompt-and-prefix-caching.md): reusing the cache across requests.
- [KV cache compression and tiering](kv-cache-compression-and-tiering.md): making the cache smaller and moving it off the GPU.
- [Speculative decoding](speculative-decoding.md): using spare compute to produce several tokens per step.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): shipping the cache from one GPU to another.
- [Long-context attention variants](../../theory/02-architecture/long-context-attention-variants.md): architectures that shrink the cache.
- [Inference arithmetic](inference-arithmetic.md): the cache size and step-time sums in one place.
- [On-device inference](../05-serving-systems/on-device-inference.md): the cache on a device with a few gigabytes.

## Sources

- [All About Transformer Inference, How to Scale Your Model](https://jax-ml.github.io/scaling-book/inference/)
- [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102) (Pope et al., 2022)
- [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) (kipply, 2022)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180) (Kwon et al., 2023)
- [Cache strategies, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/kv_cache)
- [Automatic Prefix Caching design, vLLM documentation](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- [Prompt caching, OpenAI API documentation](https://platform.openai.com/docs/guides/prompt-caching)
- [Prompt caching, Claude Platform documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
