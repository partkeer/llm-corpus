# Model anatomy case studies

## In one sentence

Published LLMs from GPT-2 to the 2026 open models share one skeleton, and reading their configuration files side by side shows which parts have settled into a standard recipe and which parts each lab still changes.

## Why it matters

- The earlier architecture notes cover components one at a time. This note shows how real models assemble them.
- A model's `config.json` is a few dozen numbers. Once you can read it, you can work out the model's size, its memory needs and its KV cache cost without running it.
- The differences between open models are smaller than the marketing suggests, and they are concentrated in a few places: attention for long context, the feed-forward block, and multimodal input.
- Only open-weight models can be studied this way. The architectures of the closed frontier models are not published.

## The shared skeleton

Every model in this note is a decoder-only transformer, as described in the [transformer overview](transformer-overview.md):

1. A token [embedding table](../01-foundations/embeddings-and-unembedding.md).
2. A stack of identical **layers**. Each has an attention block and a feed-forward block, with [normalisation and a residual connection](normalisation-and-residuals.md) around each.
3. A final normalisation and an output layer that produces a score for every token in the vocabulary.

The numbers that define an instance:

| Config field (Hugging Face name) | Meaning |
|---|---|
| `vocab_size` | Number of tokens the model knows |
| `hidden_size` | Width of the vector carried through the model, written $d$ |
| `num_hidden_layers` | Depth |
| `num_attention_heads` | Query heads per layer |
| `num_key_value_heads` | Key and value heads per layer. Fewer than query heads means grouped-query attention |
| `head_dim` | Width of each head |
| `intermediate_size` | Width inside the feed-forward block |
| `max_position_embeddings` | Longest supported sequence |
| `tie_word_embeddings` | Whether the input and output tables are the same matrix |

## Case 1: GPT-2 (2019), the baseline

GPT-2 is the reference point because it is small, fully documented and still widely used for teaching. The smallest version has 124 million parameters ([model card](https://huggingface.co/openai-community/gpt2)).

From its [config](https://huggingface.co/openai-community/gpt2/raw/main/config.json):

| Property | GPT-2 small |
|---|---|
| Layers | 12 |
| Width | 768 |
| Heads | 12 |
| Vocabulary | 50,257 |
| Context | 1,024 tokens |
| Position | Learned table, one vector per position |
| Normalisation | LayerNorm, before each block |
| Activation | GELU |
| Feed-forward width | 4 × width |
| Embeddings | Tied |

Everything since can be described as changes to this table.

## Case 2: the 2023 to 2025 standard recipe

Mistral 7B, Llama 3 and Qwen3 are close to interchangeable in structure. The [Llama 3 paper](https://arxiv.org/pdf/2407.21783) says so directly: it uses a standard dense transformer and does not deviate significantly from Llama 2. The [Qwen3 report](https://arxiv.org/pdf/2505.09388) lists the same ingredients.

What changed from GPT-2:

| Component | GPT-2 | Standard recipe | Covered in |
|---|---|---|---|
| Position | Learned absolute table | RoPE, applied inside attention | [Positional encoding](positional-encoding.md) |
| Normalisation | LayerNorm | RMSNorm, before each block | [Normalisation and residuals](normalisation-and-residuals.md) |
| Activation | GELU, two matrices | SwiGLU, three matrices | [Feed-forward and activations](feed-forward-and-activations.md) |
| Attention heads | Same number for queries, keys, values | Grouped-query attention: 8 key-value heads | [Self-attention](self-attention.md) |
| Biases | Present | Mostly removed | |
| Embeddings | Tied | Untied in larger models | |
| Vocabulary | 50,000 | 128,000 to 262,000 | [Tokenisation](../01-foundations/tokenisation.md) |
| Context | 1,024 | 32,000 to 131,072 | [Context window behaviour](context-window-behaviour.md) |

The three models at the 7 to 8 billion size, from their published configs:

| | Mistral 7B | Llama 3.1 8B | Qwen3-8B |
|---|---|---|---|
| Layers | 32 | 32 | 36 |
| Width | 4,096 | 4,096 | 4,096 |
| Query / key-value heads | 32 / 8 | 32 / 8 | 32 / 8 |
| Feed-forward width | 14,336 | 14,336 | 12,288 |
| Vocabulary | 32,000 | 128,256 | 151,936 |
| RoPE base | 10,000 | 500,000 | 1,000,000 |
| Maximum positions | 32,768 | 131,072 | 40,960 |

The differences worth noticing:

- **Vocabulary.** Llama 3 moved to 128,000 tokens, partly to support non-English languages better. A larger vocabulary means larger embedding tables: about 1 billion of Llama 3.1 8B's parameters.
- **RoPE base.** A larger base stretches the slowest rotations so that distant positions stay distinguishable. Llama 3 raised it to 500,000 for longer contexts.
- **Depth against width.** Qwen3-8B spends its budget on four more layers and a narrower feed-forward block.
- **Mistral's sliding window.** Its config carries `sliding_window: 4096`, described in [long-context attention variants](long-context-attention-variants.md).
- **QK-norm.** Qwen3 normalises queries and keys before the attention scores are computed, for training stability, and drops the biases Qwen2 had there.

Scaling up within a family mostly means turning the same dials. Llama 3's three sizes:

| | 8B | 70B | 405B |
|---|---|---|---|
| Layers | 32 | 80 | 126 |
| Width | 4,096 | 8,192 | 16,384 |
| Query heads | 32 | 64 | 128 |
| Key-value heads | 8 | 8 | 8 |
| Feed-forward width | 14,336 | 28,672 | 53,248 |

The key-value head count stays at 8 at every size, so the KV cache per layer grows far more slowly than the model.

## Case 3: Gemma 3 (2025), built for small hardware

[Gemma 3](https://arxiv.org/pdf/2503.19786) keeps the skeleton and changes what affects memory.

- **Local and global layers.** Five layers with a 1,024-token sliding window for every one full-attention layer (`sliding_window_pattern: 6` in the config). This cuts the KV cache at long context.
- **Very large vocabulary.** 262,144 tokens. In the 1B model the embedding table is about 30% of all parameters (my arithmetic: 262,144 × 1,152 ≈ 302 million of 1 billion).
- **Tied embeddings**, which stops that table being paid for twice.
- **Few, wide heads.** The 1B model has 4 query heads of width 256 and a single key-value head.
- **Extra normalisation.** RMSNorm both before and after each block, and QK-norm in attention.
- **Vision.** A SigLIP encoder producing 256 soft tokens per image, shared across the 4B, 12B and 27B sizes. See [multimodal architectures](multimodal-architectures.md).

[Gemma 4](https://arxiv.org/pdf/2607.02770) (2026) continues the pattern: local-to-global ratios of 4:1 or 5:1, sizes from 2.3 to 31 billion parameters, a mixture-of-experts variant with 26 billion total and 3.8 billion active, and one 12B model with no separate vision or audio encoder.

## Case 4: DeepSeek-V3 (2024), sparse and compressed

[DeepSeek-V3](https://arxiv.org/pdf/2412.19437) is the best-documented very large open model: 671 billion parameters, 37 billion of them used for any one token.

It changes two blocks.

**Feed-forward: mixture of experts.** After three ordinary layers, each of the remaining 58 replaces the feed-forward block with 256 small **routed experts** plus 1 **shared expert** that is always on. A router picks 8 routed experts per token. See [mixture of experts](mixture-of-experts.md).

**Attention: multi-head latent attention.** Keys and values are rebuilt from one cached latent of 512 numbers plus a 64-number positional key, as explained in [long-context attention variants](long-context-attention-variants.md). The config fields are `kv_lora_rank: 512` and `qk_rope_head_dim: 64`.

Other details from the paper:

- Experts are kept evenly loaded by adjusting a per-expert bias instead of adding a penalty term to the loss.
- A small extra module was trained to predict the token after next. It can be discarded at inference or reused for [speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md).
- Training used 8-bit floating point for much of the arithmetic, and took 2.788 million H800 GPU-hours on 14.8 trillion tokens.

The shape is unusual: very wide (7,168), with 128 attention heads, but each expert is small (2,048 wide). Almost all the parameters are experts that sit idle for any given token.

## Case 5: the 2026 long-context designs

The models released in 2026 differ from each other more than the 2024 models did. The pressure is the same in each case: a million-token context is too expensive with full attention in every layer.

| Model | Size (total / active) | Answer to long context | Source |
|---|---|---|---|
| Qwen3.5 (9B dense) | 9B | 3 Gated DeltaNet layers per 1 full-attention layer | [Config](https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json), [documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) |
| DeepSeek-V4-Pro | 1.6T / 49B | Compressed and sparse attention, layer by layer | [Paper](https://arxiv.org/html/2606.19348) |
| Kimi K3 | 2.8T / 104B | 3 Kimi Delta Attention layers per 1 latent-attention layer | [Paper](https://arxiv.org/html/2607.24653v1) |
| Gemma 4 | up to 31B | 4 or 5 sliding-window layers per 1 global layer | [Paper](https://arxiv.org/pdf/2607.02770) |

Three different mechanisms, one shared structure: **most layers are cheap, and every fourth to sixth layer can see everything**. The recurrent layers are explained in [alternative sequence models](alternative-sequence-models.md).

![Diagram: six rows with one cell per layer. Llama 3.1 8B has full attention in all 32 layers. Gemma 3 27B and Gemma 4 31B have sliding-window layers with full attention in every 6th. Qwen3.5 9B and Kimi K3 have recurrent layers with full attention in every 4th, and Kimi K3 also in its last layer. Jamba is recurrent with full attention in every 8th](../../visuals/diagrams/theory/02-architecture/layer-stripes.svg)

Diagram: each cell is one layer, in order. Full-attention layers (yellow) can look back at every earlier token. Kimi K3's are latent attention, which can do that too. Jamba, from 2024, spaces them more widely than the 2026 designs. The layer counts and orders are from the published configs of [Gemma 3 27B](https://huggingface.co/unsloth/gemma-3-27b-it/raw/main/config.json) (a mirror), [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/raw/main/config.json), [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json), [Jamba](https://huggingface.co/ai21labs/Jamba-v0.1/raw/main/config.json) and the two models covered above. Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

The Qwen3.5-9B config shows what a hybrid looks like on disk. It has 32 layers, and a `layer_types` list naming each one: `linear_attention` three times, then `full_attention`, repeated eight times. The full-attention layers have 16 query heads and 4 key-value heads. The same file holds a vision encoder configuration, because the model is multimodal from the start.

DeepSeek-V4 also changes two things outside attention: the residual connections are replaced by a learned mixing scheme, and training uses a different optimiser from the usual AdamW. Both are developer-reported and recent, so their general value is not yet established.

## Counting parameters from a config

The functions below turn config values into a parameter count. The numbers passed in are copied from the published `config.json` files.

```python
# Count parameters from published config.json values (Hugging Face, read December 2026).

def gpt2(vocab, d, layers, positions):
    embed = vocab * d + positions * d                 # token + learned position tables
    attn = (d * 3 * d + 3 * d) + (d * d + d)          # fused q,k,v matrix, output matrix, biases
    mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)       # up and down, with biases
    norms = 2 * 2 * d                                 # two LayerNorms, scale + shift each
    return embed + layers * (attn + mlp + norms) + 2 * d   # output layer reuses the token table

def llama_style(vocab, d, layers, heads, kv_heads, head_dim, ffn, tied):
    embed = vocab * d * (1 if tied else 2)            # input table (+ separate output table)
    attn = d * heads * head_dim                       # queries
    attn += 2 * d * kv_heads * head_dim               # keys and values (fewer heads: GQA)
    attn += heads * head_dim * d                      # output
    mlp = 3 * d * ffn                                 # SwiGLU: gate, up, down
    norms = 2 * d                                     # two RMSNorms, scale only
    return embed + layers * (attn + mlp + norms) + d

models = {
    "GPT-2 small (2019)":  gpt2(50257, 768, 12, 1024),
    "GPT-2 XL (2019)":     gpt2(50257, 1600, 48, 1024),
    "Mistral 7B (2023)":   llama_style(32000, 4096, 32, 32, 8, 128, 14336, tied=False),
    "Llama 3.1 8B (2024)": llama_style(128256, 4096, 32, 32, 8, 128, 14336, tied=False),
    "Qwen3-8B (2025)":     llama_style(151936, 4096, 36, 32, 8, 128, 12288, tied=False),
    "Gemma 3 1B (2025)":   llama_style(262144, 1152, 26, 4, 1, 256, 6912, tied=True),
}
print("Dense models")
for name, n in models.items():
    print(f"  {name:<20} {n:>14,}  ({n / 1e9:.2f}B)")

# Where do Llama 3.1 8B's parameters sit?
d, ffn, L, V = 4096, 14336, 32, 128256
attn = L * (2 * d * 32 * 128 + 2 * d * 8 * 128); mlp = L * 3 * d * ffn; emb = 2 * V * d
total = attn + mlp + emb
print(f"\nLlama 3.1 8B split: attention {attn / total:.0%}, feed-forward {mlp / total:.0%}, "
      f"embedding tables {emb / total:.0%}")

# DeepSeek-V3: latent attention (MLA) + mixture of experts (MoE).
d, L, V = 7168, 61, 129280
heads, q_rank, kv_rank, nope, rope, v_dim = 128, 1536, 512, 128, 64, 128
mla = d * q_rank + q_rank * heads * (nope + rope)     # queries via a low-rank bottleneck
mla += d * (kv_rank + rope)                           # latent + positional key (what is cached)
mla += kv_rank * heads * (nope + v_dim)               # latent -> keys and values
mla += heads * v_dim * d                              # output
dense_ffn = 3 * d * 18432                             # first 3 layers are ordinary
expert = 3 * d * 2048                                 # one small feed-forward network
routed, shared, active = 256, 1, 8
moe_layers = L - 3
total = 2 * V * d + L * mla + 3 * dense_ffn + moe_layers * (routed + shared) * expert
used = 2 * V * d + L * mla + 3 * dense_ffn + moe_layers * (active + shared) * expert
print("\nDeepSeek-V3")
print(f"  one expert          {expert / 1e6:>8.1f}M")
print(f"  attention, 1 layer  {mla / 1e6:>8.1f}M")
print(f"  total               {total / 1e9:>8.1f}B   (paper: 671B)")
print(f"  used per token      {used / 1e9:>8.1f}B   (paper: 37B)")
print(f"  share in experts    {moe_layers * (routed + shared) * expert / total:>8.1%}")
```

Output:

```text
Dense models
  GPT-2 small (2019)      124,439,808  (0.12B)
  GPT-2 XL (2019)       1,557,611,200  (1.56B)
  Mistral 7B (2023)     7,241,732,096  (7.24B)
  Llama 3.1 8B (2024)   8,030,261,248  (8.03B)
  Qwen3-8B (2025)       8,190,726,144  (8.19B)
  Gemma 3 1B (2025)       999,812,736  (1.00B)

Llama 3.1 8B split: attention 17%, feed-forward 70%, embedding tables 13%

DeepSeek-V3
  one expert              44.0M
  attention, 1 layer     187.1M
  total                  670.9B   (paper: 671B)
  used per token          37.4B   (paper: 37B)
  share in experts       97.8%
```

Walking through it:

1. `gpt2` counts the token table, the position table, and for each layer the attention matrices, the two feed-forward matrices and the normalisation weights. GPT-2 has biases everywhere, which is what the `+ 3 * d` style terms are. The result, 124,439,808, is the well-known "124M".
2. `llama_style` covers the standard recipe. Three differences from GPT-2 show up in the formula: no biases, keys and values use `kv_heads` instead of `heads`, and the feed-forward block has **three** matrices because of SwiGLU.
3. `tied` decides whether the vocabulary table is counted once or twice. For Llama 3.1 8B, untied tables cost 1.05 billion parameters.
4. The four modern dense models land on their advertised sizes: 7.24B, 8.03B, 8.19B and 1.00B. The formula ignores Gemma's extra normalisation layers, which are too small to change the rounded figure.
5. The split for Llama 3.1 8B: 70% of parameters are in feed-forward blocks, 17% in attention, 13% in the embedding tables. Attention gets the publicity. The feed-forward blocks hold most of the weights.
6. The DeepSeek-V3 block counts latent attention piece by piece. The line with `kv_rank + rope` is the down-projection whose output is the cache entry: 576 numbers per token per layer.
7. One expert is 44 million parameters. There are 257 per layer over 58 layers, which is 97.8% of the model.
8. Per token, only 9 experts per layer run (8 routed, 1 shared). That gives 37.4 billion, matching the paper's 37 billion "activated" figure. The total, 670.9 billion, matches the paper's 671 billion.

![Diagram: seven bars of equal length, one per model, split into feed-forward, attention and embedding tables. Feed-forward is the largest part of every one: 46% in GPT-2 small, 63% in GPT-2 XL, 78% in Mistral 7B, 70% in Llama 3.1 8B, 66% in Qwen3-8B, 62% in Gemma 3 1B. In DeepSeek-V3 the experts alone are 97.8%](../../visuals/diagrams/theory/02-architecture/where-parameters-sit.svg)

Diagram: feed-forward weights (yellow) are the largest part of every model here, and DeepSeek-V3's experts are feed-forward networks too. Every bar is 100% of its own model, so lengths compare shares and not sizes. Only the Llama and DeepSeek splits are printed above. The others are calculated with the same formulas. Normalisation weights, under 0.1%, are left out, and rounding makes some rows add up to 99 or 101%. Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

The count covers language-model weights only. It leaves out vision encoders, DeepSeek-V3's extra next-next-token module and router weights, which are small by comparison.

## What has converged and what has not

| Settled since about 2023 | Still varying in 2026 |
|---|---|
| Decoder-only | Full attention in every layer, or only in some |
| Normalisation before each block, RMSNorm | Dense feed-forward or mixture of experts, and how many experts |
| RoPE for position | How keys and values are compressed (GQA, latent, along the sequence) |
| SwiGLU feed-forward | Vocabulary size, from 128,000 to 262,000 |
| Grouped-query attention or a stronger compression | Separate vision encoder, or raw patches |
| No biases, untied embeddings at large sizes | Extra normalisation: QK-norm, post-norm |

![Diagram: one layer of four designs side by side, each a stream that attention and then feed-forward read from and add to. From the 2017 transformer to GPT-2, normalisation moves in front of each block, positions become a learned table and ReLU becomes GELU. The Llama style brings RMSNorm, RoPE inside attention, grouped-query attention and SwiGLU. DeepSeek-V3 brings latent attention and 257 experts](../../visuals/diagrams/theory/02-architecture/block-line-up.svg)

Diagram: the outline stays the same, and each design swaps a few parts of the one to its left (yellow). GPT-2's LayerNorm counts as changed because it moved. Position is added once, before the first layer, until RoPE takes it inside every attention block. The 2017 model is shown by one encoder layer. DeepSeek-V3's first three layers have an ordinary feed-forward block instead of experts. Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

A [gallery of architecture diagrams](https://sebastianraschka.com/llm-architecture-gallery/) maintained by Sebastian Raschka makes the same point visually: most open models are small variations on one drawing.

A caution on reading too much into this. Convergence shows what is good enough and easy to train, not what is optimal. And architecture is a small part of why one model outperforms another: data, training recipe and scale matter more. See [scaling laws](../03-training/scaling-laws.md).

## Trade-offs

| Design decision | Option A | Option B |
|---|---|---|
| Embeddings | Tied: saves a vocabulary-sized table, good for small models | Untied: more capacity, negligible cost at large sizes |
| Feed-forward | Dense: simple to serve, every weight used | Mixture of experts: far more capacity per unit of compute, harder to train and serve |
| Depth and width | Deeper and narrower: more sequential steps | Wider and shallower: more parallel work per layer |
| Attention in every layer | Full: best recall | Mixed with local or recurrent layers: much cheaper at long context |
| Vocabulary | Small: small tables | Large: fewer tokens per text, better multilingual coverage, bigger tables |

## Common confusions

- **"Newer models have fundamentally different architectures from GPT-2."** The skeleton is the same. The parts were upgraded one by one.
- **"Parameter count tells you how much compute a token needs."** Only for dense models. DeepSeek-V3 has 671 billion parameters and uses 37 billion per token.
- **"Most parameters are in attention."** In a standard dense model about 70% are in the feed-forward blocks.
- **"A bigger `max_position_embeddings` means better long-context ability."** It is the limit the model will accept. How well the model uses it is a separate question.
- **"Llama, Mistral and Qwen differ a lot architecturally."** At the same size they differ in a handful of numbers. Their behaviour differs mainly because of training data and recipe.
- **"The config file describes the whole model."** It gives shapes. The learned weights, the tokeniser and the chat template are separate files, and all are needed to reproduce behaviour.
- **"This is what GPT, Claude and Gemini look like inside."** Their architectures are unpublished. Anything said about them is inference.

## Related concepts

- [Transformer overview](transformer-overview.md): the skeleton.
- [Self-attention](self-attention.md), [positional encoding](positional-encoding.md), [normalisation and residuals](normalisation-and-residuals.md), [feed-forward and activations](feed-forward-and-activations.md): the components.
- [Mixture of experts](mixture-of-experts.md): the feed-forward variant in DeepSeek, Qwen and Kimi.
- [Long-context attention variants](long-context-attention-variants.md): sliding windows, latent attention and sparse attention.
- [Alternative sequence models](alternative-sequence-models.md): the recurrent layers in 2026 hybrids.
- [Multimodal architectures](multimodal-architectures.md): the vision and audio parts.
- [Scaling laws](../03-training/scaling-laws.md): how size relates to quality.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): what the head counts mean for memory.
- [Inference arithmetic](../../hardware-engineering/02-inference-optimisation/inference-arithmetic.md): turning these counts into memory and speed estimates.

## Sources

- OpenAI, [GPT-2 model card](https://huggingface.co/openai-community/gpt2) and [config.json](https://huggingface.co/openai-community/gpt2/raw/main/config.json) (Hugging Face)
- Jiang et al. (2023), [Mistral 7B](https://arxiv.org/pdf/2310.06825) and [config.json](https://huggingface.co/mistralai/Mistral-7B-v0.1/raw/main/config.json)
- Llama Team, Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783); config values from a [public mirror of Llama 3.1 8B Instruct](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/raw/main/config.json)
- Qwen Team (2025), [Qwen3 Technical Report](https://arxiv.org/pdf/2505.09388) and [Qwen3-8B config.json](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json)
- Gemma Team (2025), [Gemma 3 Technical Report](https://arxiv.org/pdf/2503.19786); config values from a [public mirror of Gemma 3 1B](https://huggingface.co/unsloth/gemma-3-1b-it/raw/main/config.json)
- Gemma Team (2026), [Gemma 4 Technical Report](https://arxiv.org/pdf/2607.02770)
- DeepSeek-AI (2024), [DeepSeek-V3 Technical Report](https://arxiv.org/pdf/2412.19437) and [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- DeepSeek-AI (2026), [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/html/2606.19348)
- Kimi Team (2026), [Kimi K3: Open Frontier Intelligence](https://arxiv.org/html/2607.24653v1)
- Qwen Team (2026), [Qwen3.5-9B config.json](https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json) and [Hugging Face Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- Raschka, [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/)

All configuration files were read in December 2026.
