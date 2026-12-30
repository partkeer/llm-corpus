# KV cache compression and tiering

## In one sentence

The KV cache can be made smaller (fewer bits per number, fewer tokens kept, or smaller vectors by design), and the parts not needed right now can be moved off the GPU to cheaper memory and storage.

## Why it matters

- The cache grows with every token, and it lives in GPU memory, the scarcest resource in a server.
- Its size limits two things directly: how long a context can be, and how many requests fit in one batch.
- Saved caches are also what makes [prompt caching](prompt-and-prefix-caching.md) work. The more of them a system can afford to keep, the more prefill work it avoids.

Read [KV caching](kv-caching.md) first for what the cache is.

## The problem it solves

From the [KV caching](kv-caching.md) note, a 7-billion-parameter model without grouped-query attention stores about 0.5 MB per token at 16-bit precision.

- One 8,000-token conversation: about 4 GB.
- A long document at 100,000 tokens: about 52 GB, several times the size of the model's weights (my arithmetic).

Two different situations follow:

| Situation | The pressure |
|---|---|
| A request is running | Its cache must be on the GPU and is read at every step. Smaller means more requests per GPU and less memory traffic. |
| A conversation is idle | Its cache is not being read, but recomputing it later costs a full prefill. Keeping it on the GPU blocks other work. |

Compression addresses the first. Tiering addresses the second.

## The options at a glance

| Approach | What changes | Exact? | Needs retraining? |
|---|---|---|---|
| Quantise the cache | Bits per number | No, small error | No |
| Evict tokens | Number of tokens kept | No | No |
| Smaller vectors by design | Numbers stored per token | Yes, for that model | Yes, it is part of the architecture |
| Encode for storage or transfer | Bytes on disk or on the wire | Depends on the encoder | No |
| Tiering | Where the bytes live | Yes | No |

## 1. Fewer bits per number

Keys and values are normally stored as 16-bit floats. Quantisation stores them with fewer bits, in the same way as [weight quantisation](quantisation.md).

What is different from quantising weights:

- Weights are fixed, so they can be quantised once, offline, with care. Keys and values are created during the request, so they must be quantised on the fly.
- The cache keeps growing, so the saving grows with context length.

What the papers found:

- **Keys and values need different treatment.** [KIVI](https://arxiv.org/pdf/2402.02750) studied the numbers in real caches. In keys, a few fixed channels (positions within the vector) have very large values. So keys should be quantised per channel, each channel with its own range. Values should be quantised per token.
- **Recent tokens are kept at full precision.** KIVI leaves the newest tokens unquantised and compresses older ones in groups.
- **Results.** KIVI reports almost unchanged quality at 2 bits, with 2.6 times less peak memory including the weights, and up to 4 times larger batches.
- **Going further.** [KVQuant](https://arxiv.org/pdf/2401.18079) adds non-uniform levels, separate storage for outliers, and quantising keys before the rotary position step. It reports under 0.1 perplexity degradation at 3 bits, and a 1-million-token context for a 7-billion-parameter model on one 80 GB GPU.

In practice:

- The [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/kv_cache) describes a quantised cache with backends covering 1 to 8 bits, including an 8-bit floating-point option.
- The same page warns that quantising the cache can harm latency when the context is short and memory is not actually tight. The conversion is extra work.

## 2. Fewer tokens

Attention is uneven. At each step, most of the attention weight lands on a small share of the cached tokens. Eviction methods drop the keys and values of tokens judged unlikely to matter again.

| Method | What it keeps |
|---|---|
| [StreamingLLM](https://arxiv.org/pdf/2309.17453) | The first few tokens plus a sliding window of recent ones |
| [H2O](https://arxiv.org/pdf/2306.14048) | Recent tokens plus "heavy hitters", the tokens with the highest accumulated attention |
| [Scissorhands](https://arxiv.org/pdf/2305.17118) | Tokens that were important at earlier steps, on the hypothesis that importance persists |
| [FastGen](https://arxiv.org/pdf/2310.01801) | A different rule for each attention head, chosen by profiling what that head attends to |
| [SnapKV](https://arxiv.org/pdf/2404.14469) | For each head, the prompt tokens most attended to by the last part of the prompt |

![Diagram: the same row of 40 cached tokens under four methods, each keeping 12. A sliding window keeps only the newest and fails. StreamingLLM adds the first four. H2O adds the six with the tallest bars of attention so far. SnapKV adds the six that the end of the prompt attends to most.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/which-tokens-stay.svg)

Diagram: every method keeps some of the newest tokens (blue). They differ in what else they expect to matter (yellow), and in the evidence for it. The grey and yellow bars are attention weights. All four rows have the same budget, 12 tokens of 40. The weights are made up, and the picture shows one attention head at one moment. FastGen and Scissorhands are left out. Source: [kv_cache_compression_and_tiering_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/kv_cache_compression_and_tiering_diagrams.py).

Two findings worth knowing:

- **The first tokens matter for a strange reason.** StreamingLLM found that models put a lot of attention on the very first tokens, whatever they contain. The authors call these "attention sinks" and attribute them to softmax, which forces attention weights to sum to 1 even when nothing is relevant. Dropping them breaks the model, so a plain sliding window fails. Keeping them fixes it.
- **A small share carries most of the weight.** H2O reports cutting the cache by up to 5 times without accuracy loss on its benchmarks.

The risk is plain: a dropped token cannot be recovered. If the model needs it later, the information is gone.

An independent benchmark, [Yuan et al. (2024)](https://arxiv.org/pdf/2407.01527), compared more than ten methods on long-context tasks. Its summary: quantisation methods were often reliable across all task types, while token-dropping methods did well on some task types in particular.

One more consideration, which is my own reasoning: a cache pruned for one question is a poor prefix to share. Methods such as SnapKV choose what to keep using the end of the prompt, which is usually the question. A different question about the same document may need the tokens that were dropped.

## 3. Smaller vectors by design

These are choices made when the model is designed and trained. They cannot be applied to an existing model afterwards.

- **Grouped-query and multi-query attention** share key and value heads between query heads. See [Self-attention](../../theory/02-architecture/self-attention.md).
- **Multi-head latent attention (MLA).** [DeepSeek-V2](https://arxiv.org/pdf/2405.04434) stores one small "latent" vector per token per layer. Learned projection matrices turn it back into keys and values, and at inference those matrices can be merged into neighbouring ones so the full keys and values are never stored. The paper states that the cache per token equals that of grouped-query attention with only 2.25 groups, and that the cache is 93.3% smaller than in the company's previous 67-billion-parameter model.

## A runnable example

The numbers here are random, so the sizes of the errors mean little. What carries over is the comparison within each pair of lines.

```python
import numpy as np
rng = np.random.default_rng(0)

# 1. A toy cache for one attention head: 256 cached tokens, vectors of size 32
n, d = 256, 32
K = rng.normal(size=(n, d))
K[:, :2] *= 8.0                      # two key channels with much larger values
V = rng.normal(size=(n, d))
q = rng.normal(size=d)               # the new token's query

def attend(K, V, q):
    s = K @ q / np.sqrt(d)
    w = np.exp(s - s.max()); w /= w.sum()
    return w, w @ V

w_ref, out_ref = attend(K, V, q)
err = lambda out: np.linalg.norm(out - out_ref) / np.linalg.norm(out_ref)

# 2. Uniform quantisation: store each number as one of 2**bits levels between a min and a max
def quantise(x, bits, axis=None):
    lo = x.min(axis=axis, keepdims=True)
    hi = x.max(axis=axis, keepdims=True)
    step = (hi - lo) / (2 ** bits - 1)
    return np.round((x - lo) / step) * step + lo

# 3. Whole-tensor ranges versus one range per key channel (column)
for bits in (8, 4):
    whole = attend(quantise(K, bits), quantise(V, bits), q)[1]
    per_ch = attend(quantise(K, bits, axis=0), quantise(V, bits), q)[1]
    print(f"{bits}-bit: {16 // bits}x smaller | error whole-tensor {err(whole):.3f} | per-channel keys {err(per_ch):.3f}")

# 4. Eviction: keep only a quarter of the tokens
keep = n // 4
recent = np.arange(n - keep, n)                 # the most recent tokens
heavy = np.argsort(w_ref)[-keep:]               # the most-attended tokens
for name, idx in (("most recent", recent), ("most attended", heavy)):
    out = attend(K[idx], V[idx], q)[1]
    print(f"keep {name:<13}: attention kept {w_ref[idx].sum():.2f} | error {err(out):.3f}")

# 5. Tiering: is loading a stored cache faster than recomputing it?
bytes_per_token = 524_288                        # 7B-class model, 16-bit (see the KV caching note)
tokens = 8_000
size_gb = bytes_per_token * tokens / 1e9
print(f"cache for {tokens} tokens: {size_gb:.1f} GB")
for name, gb_per_s in (("CPU memory", 20.0), ("local SSD", 3.0), ("10 Gbit network", 1.25)):
    print(f"  load from {name:<16} {size_gb / gb_per_s:5.2f} s")
for prefill in (2_000, 10_000):
    print(f"  recompute at {prefill:>6} tokens/s  {tokens / prefill:5.2f} s",
          f"(break-even {bytes_per_token * prefill / 1e9:.1f} GB/s)")
```

Output:

```
8-bit: 2x smaller | error whole-tensor 0.039 | per-channel keys 0.011
4-bit: 4x smaller | error whole-tensor 0.777 | per-channel keys 0.189
keep most recent  : attention kept 0.26 | error 1.853
keep most attended: attention kept 0.66 | error 0.487
cache for 8000 tokens: 4.2 GB
  load from CPU memory        0.21 s
  load from local SSD         1.40 s
  load from 10 Gbit network   3.36 s
  recompute at   2000 tokens/s   4.00 s (break-even 1.0 GB/s)
  recompute at  10000 tokens/s   0.80 s (break-even 5.2 GB/s)
```

Walking through it:

1. **Block 1.** A cache of 256 keys and values for one head. Two key channels are made 8 times larger than the rest, to imitate the outlier channels KIVI found in real models. `attend` is ordinary attention for one query.
2. **Block 2.** The simplest quantiser: find the smallest and largest value, divide that range into equal steps, and round each number to the nearest step. With `axis=0`, each column gets its own range.
3. **Block 3.** With one range for the whole tensor, the two large channels stretch the range, so the ordinary channels get very few usable levels. Giving each key channel its own range cuts the error by about a factor of four at both bit widths. This is the reason behind per-channel key quantisation.
4. **Block 4.** Both options keep a quarter of the tokens. The most recent quarter holds 26% of the attention weight, about what chance would give. The most-attended quarter holds 66%, and the output is much closer to the original. Real methods must guess which tokens will be attended to in future, which is harder than this.
5. **Block 5.** A stored cache is worth loading only if loading is faster than recomputing. The last section explains this.

## 4. Tiering: moving the cache off the GPU

A tier is a level of storage. Lower tiers are larger and cheaper per byte, and slower to reach.

| Tier | Role |
|---|---|
| GPU memory | Caches of requests that are running now |
| CPU memory in the same server | Recently used caches, quick to bring back |
| Local SSD | Larger store for idle conversations and shared prefixes |
| Remote storage or other servers | Sharing across machines, and survival across restarts |

The basic cycle:

1. A conversation goes idle. Its cache is copied to a lower tier and the GPU memory is freed.
2. The user returns. The cache is loaded back, and only the new message needs prefill.
3. When a tier fills up, its least valuable entries move down or are deleted.

### Systems that do this

| System | What it does | Reported result |
|---|---|---|
| [CachedAttention](https://arxiv.org/pdf/2403.19708) | Saves the caches of idle conversations to host memory and disks. Loads the next layer's cache while the current layer computes. Uses the scheduler's queue to fetch caches before they are needed. | Time to first token down by up to 87% on multi-turn conversations |
| [Mooncake](https://arxiv.org/pdf/2407.00079) | The serving platform for the Kimi assistant. Pools CPU memory and SSDs across the GPU cluster into one distributed cache, with fast network transfer between machines. | 75% more requests handled under real workloads |
| [LMCache](https://arxiv.org/pdf/2510.09665) | An open-source layer that moves caches out of vLLM and SGLang into CPU memory, local disk, remote disk or Redis | Up to 15 times higher throughput on multi-round question answering and document analysis |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Options to save a slot's cache to a file, and an experimental disk tier for its prompt cache | None stated |

Details worth noting:

- **Scheduling becomes cache-aware.** For each candidate machine, Mooncake's scheduler estimates the queueing time, the time to transfer any missing cache blocks there, and the time to prefill the rest. It sends the request to the machine with the lowest total.
- **Blocks are named by content.** Mooncake names stored blocks with a hash of the block and its prefix, the same idea as in [prefix caching](prompt-and-prefix-caching.md), so identical prefixes are stored once.
- **Trimming old turns is expensive.** When a conversation outgrows the context window, the usual fix is to drop the oldest turns. That changes the start of the prompt and invalidates the saved cache. The LMCache authors report that this practice can halve the cache hit ratio in production use. CachedAttention proposes a way to cut the saved cache directly.

A different use of the same idea: the [Hugging Face documentation](https://huggingface.co/docs/transformers/kv_cache) describes an offloaded cache that keeps only the current layer's keys and values on the GPU during generation. That is for fitting one long request into a small GPU, at a cost in speed. It is not for sharing caches between requests.

### Shrinking the cache for storage and transfer

When a cache is stored or sent over a network, it no longer needs to be in a form the GPU can compute on directly. So it can be compressed harder.

[CacheGen](https://arxiv.org/pdf/2310.07240) encodes caches into compact bitstreams using quantisation and arithmetic coding, and decodes them on the GPU. It also picks the compression level to suit the network speed at that moment. The authors report caches 3.5 to 4.3 times smaller and total delay 3.2 to 3.7 times lower than earlier cache-reuse systems, with negligible effect on response quality.

### When does loading beat recomputing?

Two times must be compared:

$$\text{load time} = \frac{\text{cache size}}{\text{transfer speed}} \qquad \text{recompute time} = \frac{\text{tokens}}{\text{prefill speed}}$$

Setting them equal gives a break-even transfer speed:

$$\text{break-even speed} = \text{bytes per token} \times \text{prefill tokens per second}$$

Worked estimate, from block 5 of the snippet. The transfer and prefill speeds are round-number assumptions for illustration, not measurements.

- The cache for 8,000 tokens is 4.2 GB.
- If prefill runs at 2,000 tokens per second, recomputing takes 4 seconds. Any tier faster than 1 GB per second wins.
- If prefill runs at 10,000 tokens per second, recomputing takes 0.8 seconds. Now the tier must deliver over 5 GB per second, and the assumed SSD and network both lose.

![Diagram: three bars on a time axis: loading 4.2 GB takes 0.21 seconds from CPU memory, 1.40 from a local SSD and 3.36 over a 10 Gbit network. One line marks recomputing in 0.80 seconds, which only CPU memory beats. Another marks 4.00 seconds, which all three beat.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/load-or-recompute.svg)

Diagram: a tick means that loading (blue) finishes before the GPU could have rebuilt the cache (yellow). The bars stay the same in both cases. Only the speed of the GPU moves the yellow line, and that decides whether the SSD and the network are worth using. The speeds are the assumed round numbers above. Source: [kv_cache_compression_and_tiering_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/kv_cache_compression_and_tiering_diagrams.py).

What this shows:

- **Loading is not automatically a win.** For small models on fast GPUs, recomputing can beat a slow tier.
- **Compression moves the break-even.** A cache four times smaller loads four times faster. This is why storage systems and compression go together.
- **Load matters.** The estimate assumes an idle GPU. On a busy server, recomputing also occupies a GPU that other requests are queuing for, while loading does not. Reported gains from tiering are largely about this freed capacity.
- **Larger models favour loading**, by my own reasoning. Cache size per token grows roughly with layers times width, while compute per token grows roughly with layers times width squared. So as models get larger, recomputing gets slower faster than loading does.

## Trade-offs

| Approach | Gain | Cost |
|---|---|---|
| Quantised cache | 2 to 8 times less memory per token | Small errors, plus conversion work at each step |
| Token eviction | Fixed or slowly growing cache size | Dropped information is lost for good, and results vary by task |
| MLA and grouped heads | Large saving with no run-time overhead | Must be designed into the model before training |
| Storage encoding | Smaller and faster transfers | Encode and decode time |
| Tiering | Many more caches kept than GPU memory allows | Load time on the path to the first token, plus the storage and its management |

These combine. A system can use grouped heads in the model, quantise the running cache, and keep idle caches compressed on SSD.

## Common confusions

- **Quantising the cache is not quantising the model.** The weights can stay at full precision while the cache is compressed, and the reverse.
- **"Eviction" means two things.** Dropping tokens from inside one sequence changes what the model can see, and so changes its output. Evicting a whole stored prefix from a cache only means it must be recomputed, and changes nothing about the output.
- **None of this speeds up reading a new prompt.** The benchmark by Yuan et al. notes that for the quantisation methods it tested, the compressed cache is not used during prefill. It affects decoding only.
- **Offloading is not free memory.** A cache in CPU memory or on disk must travel back before the request can run.
- **MLA is not a compression pass run afterwards.** It is a different attention design, trained from the start.
- **A smaller cache does not always mean faster generation.** It does when memory traffic is the limit. When the conversion work dominates, it can be slower.

## Related concepts

- [KV caching](kv-caching.md): what is being compressed.
- [Prompt and prefix caching](prompt-and-prefix-caching.md): the reuse that makes stored caches valuable.
- [Quantisation](quantisation.md): the same idea applied to weights.
- [Batching and PagedAttention](batching-and-paged-attention.md): how cache memory is allocated on the GPU.
- [Self-attention](../../theory/02-architecture/self-attention.md): grouped-query and multi-query attention.
- [Number formats](../01-compute-fundamentals/number-formats.md): what "8-bit" and "16-bit" mean.
- [Data loading and storage](../04-training-systems/data-loading-and-storage.md): storage tiers on the training side.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): transferring caches between prefill and decode workers.
- [Alternative sequence models](../../theory/02-architecture/alternative-sequence-models.md): hybrids that need a cache in only some layers.
- [Memory technology](../01-compute-fundamentals/memory-technology.md): the memory tiers a cache can be moved between.
- [Memory roadmap](../06-hardware-landscape/memory-roadmap.md): where the memory tiers are heading.

## Sources

- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/pdf/2402.02750) (Liu et al., 2024)
- [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/pdf/2401.18079) (Hooper et al., 2024)
- [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/pdf/2309.17453) (Xiao et al., 2023)
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models](https://arxiv.org/pdf/2306.14048) (Zhang et al., 2023)
- [Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time](https://arxiv.org/pdf/2305.17118) (Liu et al., 2023)
- [Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs](https://arxiv.org/pdf/2310.01801) (Ge et al., 2023)
- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/pdf/2404.14469) (Li et al., 2024)
- [KV Cache Compression, But What Must We Give in Return? A Comprehensive Benchmark of Long Context Capable Approaches](https://arxiv.org/pdf/2407.01527) (Yuan et al., 2024)
- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/pdf/2405.04434) (DeepSeek-AI, 2024)
- [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention](https://arxiv.org/pdf/2403.19708) (Gao et al., 2024)
- [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/pdf/2407.00079) (Qin et al., 2024)
- [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/pdf/2510.09665) (Liu et al., 2025)
- [CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving](https://arxiv.org/pdf/2310.07240) (Liu et al., 2023)
- [A Survey on Large Language Model Acceleration based on KV Cache Management](https://arxiv.org/pdf/2412.19442) (Li et al., 2024)
- [Cache strategies, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/kv_cache)
- [llama.cpp HTTP server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
