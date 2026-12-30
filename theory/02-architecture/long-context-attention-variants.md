# Long-context attention variants

## In one sentence

Full attention compares every token with every earlier token, so its cost grows with the square of the length, and long-context variants cut that cost by looking at fewer tokens, by shrinking what is stored for each token, or both.

## Why it matters

- Context windows grew from about 2,000 tokens to a million in a few years. Plain attention cannot follow that growth cheaply.
- Two separate bills grow with length: the **compute** to score pairs of tokens, and the **memory** to hold the [KV cache](../../hardware-engineering/02-inference-optimisation/kv-caching.md).
- Several production models now ship with non-standard attention: sliding windows in Mistral 7B and Gemma, latent attention in DeepSeek-V2 and V3, learned sparse attention in DeepSeek-V3.2 and V4.
- A decade of earlier "efficient transformer" designs mostly did not make it into LLMs. Knowing why saves time when reading new proposals.

## The two bills

[Self-attention](self-attention.md) for a sequence of $n$ tokens does two things that scale badly.

| Bill | What grows | How fast |
|---|---|---|
| Compute | Number of (query, key) pairs scored | $n^2 / 2$ over a whole causal sequence |
| Memory | Keys and values kept for reuse | $n$ per layer, read in full on every decode step |

During generation, each new token needs only $n$ comparisons, not $n^2$. But it must read the whole cache to do them, and decode speed is limited by memory bandwidth (see [GPU architecture and roofline](../../hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md)). So at long context, a smaller cache is also a faster decode.

Every variant below attacks one or both bills with one of four moves:

1. **Local**: only look at nearby tokens.
2. **Selected**: look at a chosen subset of distant tokens.
3. **Approximated**: replace the exact calculation with a cheaper estimate.
4. **Compressed**: look at everything, but store less per token.

## Move 1: local attention (sliding windows)

### The idea

Each token attends only to the most recent $W$ tokens. Cost per token is fixed at $W$, so total cost grows in a straight line with length.

Information from further back is not lost outright. Layer 2 reads the outputs of layer 1, which already contain information from one window earlier. With $k$ layers, information can travel roughly $W \times k$ tokens. This is the same way a convolutional network's field of view grows with depth.

### Where it is used

- **Longformer** ([Beltagy, Peters and Cohan, 2020](https://arxiv.org/pdf/2004.05150)) combined a sliding window with a few **global** tokens that attend to everything and are attended to by everything. The pretrained model used a window of 512.
- **Mistral 7B** ([Jiang et al., 2023](https://arxiv.org/pdf/2310.06825)) used a window of 4,096 in every layer. The paper gives a theoretical reach of about 131,000 tokens at the last layer. Because old keys and values are never needed again, the cache becomes a fixed-size rolling buffer, which cut cache memory by 8 times for a 32,000-token sequence.
- **Gemma 3** ([Gemma Team, 2025](https://arxiv.org/pdf/2503.19786)) alternates: five local layers with a 1,024-token window for every one global layer. The report measured KV cache overhead at 32,000 tokens falling from 60% with global-only attention to under 15% with local layers mixed in, and found minimal effect on perplexity from changing the ratio.

![Diagram: six rows with one cell per layer. Llama 3.1 8B has full attention in all 32 layers. Gemma 3 27B and Gemma 4 31B have sliding-window layers with full attention in every 6th. Qwen3.5 9B and Kimi K3 have recurrent layers with full attention in every 4th, and Kimi K3 also in its last layer. Jamba is recurrent with full attention in every 8th](../../visuals/diagrams/theory/02-architecture/layer-stripes.svg)

Diagram: each cell is one layer, in order. The Gemma rows show the pattern above: five layers with a sliding window (blue), then one that can look back at every earlier token (yellow). Llama 3.1 has no windows. The last three models use recurrent layers in place of windows, as described in [Alternative sequence models](alternative-sequence-models.md#hybrids-mostly-recurrent-some-attention). The sources of the layer counts are listed in [Model anatomy case studies](model-anatomy-case-studies.md#case-5-the-2026-long-context-designs). Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

### The catch

The "reach" from stacking windows is a best case. Information must be relayed layer by layer, and each relay is lossy. Exact recall of a distant detail is unreliable with windows alone.

That is why Gemma keeps some global layers, and why later Mistral models returned to full attention. Local-only attention also breaks down if the first tokens are dropped: models put heavy attention on the initial tokens as a kind of resting place, and keeping those few tokens restores most of the lost quality ([Xiao et al., 2024](https://arxiv.org/abs/2309.17453)).

![Animation: the region one token can draw on widening by 7 tokens with each of five stacked layers, and growing fainter with each relay](../../visuals/gifs/theory/02-architecture/sliding-window-reach.gif)

Animation: a window of 8 tokens under five stacked layers, following the last token. One layer reaches 7 tokens back, and each further layer adds 7: 14, 21, 28 and 35, the figures printed by Part 2 of [The numbers](#the-numbers). The bands are shaded by how many relays the information needs, from one hop to five. The fading is a picture of the warning above, not a measurement of how much is lost. The row has 38 tokens where the code uses 64. Source: [long_context_attention_variants.py](../../visuals/src/theory/02-architecture/long_context_attention_variants.py).

## Move 2: selected attention (sparse patterns)

Local attention fixes which tokens are visible by distance. Sparse attention also lets a token see some distant ones.

![Diagram: six triangular grids for the same 16 tokens, with the cells each pattern reads filled in. Full attention fills the triangle, a sliding window fills a diagonal band, and the others add columns, stripes or scattered cells to the band. The last has no band, only four scattered cells per row.](../../visuals/diagrams/theory/02-architecture/attention-pattern-gallery.svg)

Diagram: blue cells are read because they are near, or because everything is. Yellow cells are chosen in some other way. The black corner is the future. The window and the top-scoring pattern both read at most four tokens, so they cost the same and differ only in where they look. The random links and the scores are made up. With only 16 tokens the savings look small, and BigBird was designed without the causal limit drawn here. Source: [long_context_attention_variants_diagrams.py](../../visuals/src/theory/02-architecture/long_context_attention_variants_diagrams.py).

### Fixed patterns

The pattern is chosen by the designer, not by the content.

- **Sparse Transformer** ([Child et al., 2019](https://arxiv.org/abs/1904.10509)) used strided patterns to bring cost down to $O(n\sqrt{n})$.
- **BigBird** ([Zaheer et al., 2020](https://arxiv.org/abs/2007.14062)) combined a window, a few global tokens and random links. It handled sequences up to 8 times longer on the same hardware.

### Content-based patterns

The tokens to attend to are chosen by looking at the data.

- **Reformer** ([Kitaev, Kaiser and Levskaya, 2020](https://arxiv.org/abs/2001.04451)) used locality-sensitive hashing, a way of bucketing similar vectors together, so that each query is compared only with keys in its own bucket. Cost falls to $O(n \log n)$.

### Learned selection in current models

The modern form of this idea trains a cheap scorer to pick the tokens.

**Native Sparse Attention (NSA)** ([Yuan et al., 2025](https://aclanthology.org/2025.acl-long.1126.pdf)) runs three branches side by side:

1. **Compressed**: blocks of tokens squeezed into one summary each, for a coarse view of everything.
2. **Selected**: the full-detail tokens from the few blocks that score highest.
3. **Sliding window**: recent tokens, for local detail.

It is trained with sparsity from the start, which is what "native" refers to. The paper reports kernel speedups at 64,000 tokens of 9 times for the forward pass and up to 11.6 times for decoding.

**DeepSeek Sparse Attention (DSA)** ([DeepSeek-V3.2](https://arxiv.org/html/2512.02556)) simplifies this to two parts:

1. A **lightning indexer**, a small and cheap scoring network, rates every earlier token against the current one.
2. Ordinary attention then runs only over the **top-k** rated tokens. Training used $k = 2{,}048$.

The main attention cost falls from $O(L^2)$ to $O(Lk)$ for length $L$. The indexer is still $O(L^2)$, but each comparison is much cheaper than a full attention comparison. The model was not trained from scratch: an existing dense model was adapted in two stages, first training only the indexer, then the whole model with sparse selection.

**DeepSeek-V4** ([DeepSeek-AI, 2026](https://arxiv.org/html/2606.19348)) combines selection with compression, covered under Move 4.

## Move 3: approximated attention

These methods keep every token visible but replace the exact $n \times n$ calculation.

- **Linformer** ([Wang et al., 2020](https://arxiv.org/abs/2006.04768)) argued that the attention matrix is close to low-rank and projected it down, reaching $O(n)$.
- **Performer** ([Choromanski et al., 2021](https://arxiv.org/abs/2009.14794)) rewrote the softmax as a product of random feature maps, also reaching $O(n)$ with provable accuracy bounds.

On paper these are the best deal: linear cost, full visibility. In practice they are almost absent from LLMs. The next section explains why.

## Why most early variants faded

Between 2019 and 2021 dozens of efficient transformers appeared. A [survey](https://arxiv.org/abs/2009.06732) and a benchmark, [Long Range Arena](https://arxiv.org/abs/2011.04006), were written to make sense of them. Long Range Arena noted that the field had no agreed way to evaluate these models.

Few of them are used in LLMs today. The reasons below are my reading of what followed, not a claim from a single source.

- **Exact attention got faster instead.** [FlashAttention](../../hardware-engineering/02-inference-optimisation/flash-attention.md) removed the memory blow-up of exact attention without changing its output. That took away much of the motivation.
- **Approximation costs accuracy where LLMs need it.** A language model sometimes needs one exact token from far back, such as a name or a number. Low-rank and kernel approximations blur exactly that.
- **Hardware favours regular patterns.** A GPU is fastest on dense, contiguous blocks. Irregular sparsity saves arithmetic but wastes memory bandwidth. NSA's subtitle, "hardware-aligned", is a response to this.
- **The crossover length was long.** Many methods only beat full attention at lengths that were uncommon at the time.
- **Causal decoding is a harder setting.** Several methods were designed for encoders that see the whole input at once.

The pattern in what survived: sliding windows (simple, regular, exact inside the window), and learned selection or compression introduced by labs that trained large models with it end to end.

## Move 4: compress what is stored

These methods leave the set of visible tokens alone and shrink the cache.

### Sharing keys and values across heads

**Grouped-query attention (GQA)** lets several query heads share one set of keys and values. It is covered in [self-attention](self-attention.md). With 8 groups in place of 128 heads, the cache is 16 times smaller.

![Diagram: three rows, each with eight query heads. Multi-head attention gives them eight key and value heads, grouped-query attention two, and multi-query attention one. The cache on the right shrinks from full size to a quarter and an eighth.](../../visuals/diagrams/theory/02-architecture/mha-gqa-mqa.svg)

Diagram: eight query heads served in three ways. Each yellow square is one head's key and value for one token, and the right side packs those squares together to scale. Two groups in place of eight heads cut the cache to a quarter. With the 8 groups and 128 heads mentioned above, it falls to a sixteenth. Source: [self_attention_diagrams.py](../../visuals/src/theory/02-architecture/self_attention_diagrams.py).

### Multi-head latent attention (MLA)

MLA, from [DeepSeek-V2](https://arxiv.org/pdf/2405.04434), goes further. Instead of storing keys and values, it stores one small **latent vector** per token, from which the keys and values for all heads are rebuilt when needed.

Step by step:

1. For each token, project its hidden state down to a latent vector of size $d_c$. DeepSeek-V2 uses $d_c = 512$.
2. Store only that latent in the cache.
3. When attention runs, multiply the latent by two matrices to produce the per-head keys and values.
4. In practice those matrices can be folded into the query and output projections, so the full keys and values are never materialised.

There is one complication. [RoPE](positional-encoding.md) rotates keys by position, and a rotation applied after step 3 cannot be folded away. The paper's fix is **decoupled RoPE**: a small extra key of size $d_h^R = 64$ carries the positional part separately and is cached alongside the latent.

The cache per token per layer is therefore $d_c + d_h^R = 576$ numbers. The paper states this equals GQA with 2.25 groups, while performing better than standard multi-head attention in its tests.

![Diagram: three bars on one scale. Multi-head attention stores 32,768 numbers per token and layer and fills the page. Grouped-query attention with 8 groups stores 2,048. Multi-head latent attention stores 576, a thin sliver, from which an arrow leads to a dashed bar as long as the first one.](../../visuals/diagrams/theory/02-architecture/latent-cache.svg)

Diagram: the three caches to scale, for 128 heads of 128 numbers each. The latent vector (yellow) carries enough to produce keys and values as large as the whole first bar. The dashed bar shows what the vector stands for: with the shortcut in step 4 it is never written out in full. The thin white edge is the position key, which is stored as it is. Source: [long_context_attention_variants_diagrams.py](../../visuals/src/theory/02-architecture/long_context_attention_variants_diagrams.py).

MLA is harder to implement and serve than GQA. One [practitioner summary](https://sebastianraschka.com/llm-architecture-gallery/mla/) notes it becomes more attractive at large model sizes and long contexts, when cache traffic dominates.

### Compressing along the sequence

MLA shrinks each token's entry. The next step is to store fewer entries than tokens.

DeepSeek-V4 does this with two layer types, used in alternation after two initial sliding-window layers:

| Layer type | Compression | Then |
|---|---|---|
| Compressed Sparse Attention (CSA) | One cache entry per $m$ tokens ($m = 4$ in V4-Flash) | Top-k selection over the compressed entries, as in DSA |
| Heavily Compressed Attention (HCA) | One entry per $m'$ tokens ($m' = 128$ in V4-Flash) | Dense attention over the few entries that remain |

Both also keep a small sliding window of uncompressed recent tokens for local detail.

So one model combines all three surviving ideas: local windows, learned selection and compression. The paper reports that at a million tokens V4-Pro needs 27% of the per-token compute and 10% of the KV cache of V3.2, which itself already used sparse attention. These are the developer's own figures.

## The numbers

Part 1 counts scored pairs. Part 2 checks how reach grows when windows are stacked. Part 3 computes cache sizes from DeepSeek-V2's published dimensions.

```python
import numpy as np

# Part 1: how many (query, key) pairs each pattern scores, for one head in one layer
def full(n):            return n * (n + 1) // 2
def window(n, w):       return w * n - w * (w - 1) // 2 if n > w else full(n)
def top_k(n, k):        return k * n - k * (k - 1) // 2 if n > k else full(n)

print(f"{'tokens':>10} {'full':>12} {'window 4,096':>14} {'top-k 2,048':>13} {'full / top-k':>13}")
for n in (4_096, 32_768, 131_072, 1_048_576):
    f, w, k = full(n), window(n, 4096), top_k(n, 2048)
    print(f"{n:>10,} {f:>12.2e} {w:>14.2e} {k:>13.2e} {f / k:>13.1f}")

# Part 2: how far back information can travel through stacked sliding windows
n, w = 64, 8
A = np.tril(np.ones((n, n), dtype=int)) - np.tril(np.ones((n, n), dtype=int), -w)  # token i sees i-w+1..i
reach = np.eye(n, dtype=int)
print("\nSliding window of 8 tokens: how far back the last token can see")
for layer in range(1, 6):
    reach = ((reach @ A) > 0).astype(int)
    furthest = n - 1 - np.argmax(reach[-1])        # distance to the earliest reachable token
    print(f"  after {layer} layer(s): {furthest:2d} tokens back   (formula (w - 1) x layers = {(w - 1) * layer})")

# Part 3: numbers stored in the KV cache per token, per layer (DeepSeek-V2 sizes)
heads, d_head, d_latent, d_rope = 128, 128, 512, 64
mha = 2 * heads * d_head                           # a key and a value for every head
gqa8 = 2 * 8 * d_head                              # 8 shared key/value groups
mla = d_latent + d_rope                            # one latent vector plus one positional key
print("\nKV cache entries per token per layer")
print(f"  multi-head attention : {mha:6,}")
print(f"  grouped-query, 8     : {gqa8:6,}")
print(f"  latent attention     : {mla:6,}   ({mha / mla:.1f}x smaller, same as {mla / (2 * d_head):.2f} groups)")
```

Output:

```text
    tokens         full   window 4,096   top-k 2,048  full / top-k
     4,096     8.39e+06       8.39e+06      6.29e+06           1.3
    32,768     5.37e+08       1.26e+08      6.50e+07           8.3
   131,072     8.59e+09       5.28e+08      2.66e+08          32.3
 1,048,576     5.50e+11       4.29e+09      2.15e+09         256.3

Sliding window of 8 tokens: how far back the last token can see
  after 1 layer(s):  7 tokens back   (formula (w - 1) x layers = 7)
  after 2 layer(s): 14 tokens back   (formula (w - 1) x layers = 14)
  after 3 layer(s): 21 tokens back   (formula (w - 1) x layers = 21)
  after 4 layer(s): 28 tokens back   (formula (w - 1) x layers = 28)
  after 5 layer(s): 35 tokens back   (formula (w - 1) x layers = 35)

KV cache entries per token per layer
  multi-head attention : 32,768
  grouped-query, 8     :  2,048
  latent attention     :    576   (56.9x smaller, same as 2.25 groups)
```

Walking through it:

1. `full(n)` counts pairs under a causal mask: token 1 sees 1 token, token 2 sees 2, and so on, giving $n(n+1)/2$.
2. `window` and `top_k` cap each token at a fixed number of pairs. Early tokens have fewer predecessors than the cap, which is what the subtracted term corrects for.
3. At 4,096 tokens there is nothing to save: the window covers the whole sequence. Savings only appear once the context is much longer than the cap.
4. At a million tokens, full attention scores $5.5 \times 10^{11}$ pairs per head per layer. Top-k selection with $k = 2{,}048$ scores 256 times fewer.
5. Part 2 builds the window mask as a matrix `A` and multiplies it by itself once per layer. A nonzero entry means "information can flow from that token to this one".
6. The reach grows by exactly $w - 1$ per layer, because each window includes the token itself. This is the straight-line growth that the Mistral paper's $W \times k$ formula describes.
7. Part 3: standard attention with 128 heads of width 128 stores 32,768 numbers per token per layer. MLA stores 576, which is 56.9 times smaller and matches the paper's "2.25 groups" statement.

Part 2 shows that information **can** flow, not that the model uses the route well. And the pair counts ignore the indexer's own cost in DSA, which still scales with $n^2$ at a much lower cost per pair.

![Diagram: pairs scored against sequence length on two logarithmic axes, from 4,096 to 1,048,576 tokens. The line for full attention climbs twice as steeply as the lines for a 4,096-token window and for top-k with 2,048 tokens. At the right-hand end full attention is 256 times above top-k.](../../visuals/diagrams/theory/02-architecture/pairs-against-length.svg)

Diagram: the table from Part 1. On these axes a steeper line means a higher power of the length, so the slopes matter more than the heights. All three start close together, and the gap (yellow) opens only as the text outgrows the cap. Source: [long_context_attention_variants_diagrams.py](../../visuals/src/theory/02-architecture/long_context_attention_variants_diagrams.py).

## Other approaches worth knowing

- **Segment recurrence.** Transformer-XL ([Dai et al., 2019](https://arxiv.org/abs/1901.02860)) reused hidden states from the previous segment so that context could extend beyond a fixed length. It also introduced relative positions, which later position schemes built on.
- **Not using attention for long range at all.** State-space and recurrent layers carry a fixed-size state. See [alternative sequence models](alternative-sequence-models.md).
- **Keeping the model standard and managing the cache.** Token eviction, quantised caches and offloading are serving-side techniques, covered in [KV cache compression and tiering](../../hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md).
- **Not putting everything in context.** [Retrieval](../05-capabilities/retrieval-augmented-generation.md) and [context engineering](../05-capabilities/context-engineering-and-memory.md) reduce $n$ itself.

## Variants and trade-offs

| Approach | Compute for $n$ tokens | Cache | Exact? | Main risk | Used in |
|---|---|---|---|---|---|
| Full attention | $n^2$ | Grows with $n$ | Yes | Cost | Most LLMs |
| Sliding window | $n \times W$ | Fixed at $W$ | Inside the window | Loses distant detail | Mistral 7B; Gemma local layers |
| Fixed sparse patterns | $n\sqrt{n}$ or $n$ | Grows with $n$ | On the chosen pairs | Pattern may not suit the data | Longformer, BigBird |
| Low-rank or kernel | $n$ | Varies | No | Blurs precise lookups | Rare in LLMs |
| Learned top-k selection | $n \times k$, plus a cheap $n^2$ scorer | Grows with $n$ | On the selected tokens | Scorer misses a needed token | DeepSeek-V3.2 |
| GQA | $n^2$ | Smaller per token | Yes | Slight quality cost at few groups | Llama, Qwen, Gemma and others |
| Latent attention (MLA) | $n^2$ | Much smaller per token | Yes | Implementation complexity | DeepSeek-V2 and V3 |
| Compression along the sequence | Below $n^2$ | Fewer entries than tokens | No, summaries | Detail lost inside a block | DeepSeek-V4 |

## Common confusions

- **"Linear attention is always better than quadratic."** Only if it keeps the accuracy and runs well on real hardware. The linear-cost methods of 2020 mostly failed one of those tests.
- **"A sliding window limits the context to the window size."** It limits one layer. Stacked layers relay information further, with loss. Mixed local and global layers avoid most of the loss.
- **"MLA is a sparse attention method."** MLA attends to every token. It only changes what is stored for each one.
- **"GQA and MLA reduce compute."** Mostly they reduce memory. Decode gets faster because less memory has to be read, not because fewer pairs are scored.
- **"Sparse attention means the model cannot see most of the context."** With learned selection every token is a candidate at every step. The scorer chooses which to read in full.
- **"FlashAttention is a long-context variant."** It computes exactly the same result as full attention. It is a faster implementation, not a different pattern.
- **"A million-token window means the model uses a million tokens well."** Capacity and effective use are different. See [context window behaviour](context-window-behaviour.md).

## Related concepts

- [Self-attention](self-attention.md): the full version, and GQA.
- [Context window behaviour](context-window-behaviour.md): how well models use long contexts once they fit.
- [Positional encoding](positional-encoding.md): RoPE, which MLA has to work around.
- [Alternative sequence models](alternative-sequence-models.md): replacing attention with a fixed-size state.
- [Model anatomy case studies](model-anatomy-case-studies.md): which models use which variant.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): the memory bill in detail.
- [KV cache compression and tiering](../../hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md): serving-side ways to shrink the cache.
- [FlashAttention](../../hardware-engineering/02-inference-optimisation/flash-attention.md): making exact attention fast.

## Sources

- Child et al. (2019), [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509)
- Dai et al. (2019), [Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context](https://arxiv.org/abs/1901.02860)
- Kitaev, Kaiser and Levskaya (2020), [Reformer: The Efficient Transformer](https://arxiv.org/abs/2001.04451)
- Beltagy, Peters and Cohan (2020), [Longformer: The Long-Document Transformer](https://arxiv.org/pdf/2004.05150)
- Zaheer et al. (2020), [Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062)
- Wang et al. (2020), [Linformer: Self-Attention with Linear Complexity](https://arxiv.org/abs/2006.04768)
- Choromanski et al. (2021), [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)
- Tay et al. (2020), [Efficient Transformers: A Survey](https://arxiv.org/abs/2009.06732)
- Tay et al. (2020), [Long Range Arena: A Benchmark for Efficient Transformers](https://arxiv.org/abs/2011.04006)
- Jiang et al. (2023), [Mistral 7B](https://arxiv.org/pdf/2310.06825)
- Xiao et al. (2024), [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- DeepSeek-AI (2024), [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/pdf/2405.04434)
- Raschka, [Multi-Head Latent Attention (MLA)](https://sebastianraschka.com/llm-architecture-gallery/mla/)
- Gemma Team (2025), [Gemma 3 Technical Report](https://arxiv.org/pdf/2503.19786)
- Yuan et al. (2025), [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://aclanthology.org/2025.acl-long.1126.pdf)
- DeepSeek-AI (2025), [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/html/2512.02556)
- DeepSeek-AI (2026), [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/html/2606.19348)
