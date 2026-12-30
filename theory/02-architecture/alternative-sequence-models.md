# Alternative sequence models

## In one sentence

Two families of alternatives to the standard transformer are in real use: recurrent layers that squeeze the whole past into a fixed-size state (state-space models and linear attention), and diffusion models that write many tokens at once and refine them, and both are now mostly used in combination with attention, not in place of it.

## Why it matters

- Attention's cost and memory grow with context length. A fixed-size state does not.
- By late 2026 several large open models are **hybrids**: mostly recurrent layers with a few attention layers. Reading their papers needs this vocabulary.
- Diffusion language models are the main challenge to the left-to-right, one-token-at-a-time way of generating text.
- Each alternative has a known weakness. Understanding it explains why attention has not been replaced outright.

## Two different things being replaced

"Alternative to transformers" can mean two unrelated changes.

| What is replaced | Standard choice | Alternative | Family |
|---|---|---|---|
| How tokens exchange information | [Self-attention](self-attention.md) over all earlier tokens | A running state updated token by token | State-space models, linear attention, modern RNNs |
| How text is generated | Left to right, one token per pass ([autoregressive loop](../04-generation/autoregressive-generation-loop.md)) | Many tokens per pass, refined over several passes | Diffusion language models |

They are independent. A diffusion language model is normally still a transformer inside. A state-space model normally still generates left to right.

## Part A: fixed-state sequence layers

### The core idea

Attention keeps every earlier token available and looks back at all of them for each new token. That is the [KV cache](../../hardware-engineering/02-inference-optimisation/kv-caching.md), and it grows with the context.

A recurrent layer keeps one **state**: a block of numbers of fixed size. Each new token updates the state, and the output is read from it.

- Memory per layer is constant, however long the context.
- Work per token is constant.
- The price: whatever the state does not keep is gone.

This is the same idea as the RNNs in [before transformers](../01-foundations/before-transformers.md). The modern versions fix the two things that sank RNNs: slow training and poor long-range memory.

### State-space models

A **state-space model (SSM)** is a recurrence borrowed from control theory. In its simplest discrete form:

$$h_t = A\,h_{t-1} + B\,x_t, \qquad y_t = C\,h_t$$

- $x_t$ is the input at step $t$, $h_t$ the state, $y_t$ the output.
- $A$ decides how much old state is kept. $B$ decides how much of the input is written in. $C$ reads the output.

The steps in the family's development:

1. **S4** ([Gu, Goel and Ré, 2022](https://arxiv.org/abs/2111.00396)) found a way to structure $A$ so that very long sequences could be modelled stably and efficiently. It solved a 16,000-step benchmark task that earlier models had failed outright. But $A$, $B$ and $C$ were the same for every token, which suits signals like audio better than text.
2. **Mamba** ([Gu and Dao, 2023](https://arxiv.org/pdf/2312.00752)) made the parameters depend on the current input. This is **selection**: the model can decide, token by token, whether to keep or overwrite its state. It also came with a GPU implementation that does the recurrence in fast on-chip memory. The paper reported language modelling on par with a strong transformer recipe at the sizes tested, and 4 to 5 times higher generation throughput.
3. **Mamba-2** ([Dao and Gu, 2024](https://arxiv.org/abs/2405.21060)) showed that these SSMs and certain forms of attention are two views of the same mathematical object, and used that to build a layer 2 to 8 times faster to train.
4. **Mamba-3** ([Lahoti et al., 2026](https://arxiv.org/pdf/2603.15569)) changed the state update in three ways, one of which lets the state rotate instead of only decaying. That fixes a known failure on simple counting tasks such as parity. At 1.5 billion parameters the paper reports 2.2 points better average downstream accuracy than a transformer baseline.

Training is not sequential in the way old RNN training was. The recurrence is linear in the state, so it can be computed for all positions in parallel with a scan algorithm.

### Linear attention and the delta rule

A second route arrives at nearly the same place.

Take attention and remove the softmax. The sum over all past tokens can then be folded into a single matrix that is updated as each token arrives:

$$S_t = S_{t-1} + v_t\,k_t^\top, \qquad \text{output} = S_t\,q_t$$

Here $k_t$, $v_t$ and $q_t$ are the token's key, value and query. The matrix $S$ is a fixed-size associative memory: it stores "this key goes with this value" pairs on top of each other.

Plain addition never forgets and never corrects, so stored pairs interfere. Two fixes are now standard:

- **Gating**: multiply the old state by a decay before adding, so stale content fades.
- **The delta rule**: before writing a new value for a key, subtract what the memory currently returns for that key. This replaces an entry instead of piling onto it.

**Gated DeltaNet** ([Yang, Kautz and Hatamizadeh, 2025](https://arxiv.org/abs/2412.06464)) combines both and reports consistent gains over Mamba-2. **Kimi Delta Attention** refines it by giving each channel of the state its own decay rate ([Kimi Team, 2025](https://arxiv.org/html/2510.26692v2)).

These are called "linear attention" because cost grows linearly with length. In behaviour they are recurrent layers with a matrix-shaped state.

### Other modern recurrent models

- **RWKV** ([Peng et al., 2023](https://arxiv.org/abs/2305.13048)) can be written either as a transformer for parallel training or as an RNN for constant-memory inference. It was scaled to 14 billion parameters.
- **xLSTM** ([Beck et al., 2024](https://arxiv.org/abs/2405.04517)) revisits the LSTM with a new form of gating and a matrix memory.

### The weakness: a fixed state has a fixed capacity

A state of fixed size cannot hold an unlimited amount of exact information. Three results make this concrete.

- **Copying.** [Jelassi et al. (2024)](https://arxiv.org/abs/2402.01032) prove that a small transformer can copy strings exponentially longer than its size, while any model with a fixed-size state is fundamentally limited. In their experiments, pretrained transformers dramatically outperformed SSMs at copying and retrieving from context.
- **Following formats.** The Jamba authors observed that pure Mamba models sometimes failed to follow the answer format shown in the prompt, which they link to weaker in-context learning ([Lieber et al., 2024](https://arxiv.org/pdf/2403.19887)).
- **State tracking.** Despite the name, [Merrill, Petty and Sabharwal (2024)](https://arxiv.org/abs/2404.08819) show that SSMs of the Mamba type cannot express some simple step-by-step tracking problems, such as composing a sequence of permutations. On this measure they are no more powerful than transformers. Mamba-3's rotating state is aimed at part of this gap.

The summary from one of Mamba's authors, quoted in a [2026 news report](https://aiweekly.co/alerts/mamba-3-lands-as-hybrid-ssm-transformer-models-spread): attention is very good at information recall, and that is the weakness recurrent layers have to address.

### Hybrids: mostly recurrent, some attention

The practical answer has been to mix the two.

- Recurrent layers do most of the token mixing cheaply.
- A few attention layers provide exact lookup into the full context.
- Only the attention layers need a KV cache, so the cache shrinks in proportion.

| Model | Recurrent layer | Mix | Source |
|---|---|---|---|
| Jamba (AI21, 2024) | Mamba | 1 attention layer per 7 Mamba layers | [Lieber et al.](https://arxiv.org/pdf/2403.19887) |
| Nemotron-H (Nvidia, 2025) | Mamba-2 | Most attention layers replaced | [Blakeman et al.](https://arxiv.org/abs/2504.03624) |
| Kimi Linear (Moonshot, 2025) | Kimi Delta Attention | 3 recurrent per 1 full attention | [Kimi Team](https://arxiv.org/html/2510.26692v2) |
| Qwen3.5 (Alibaba, 2026) | Gated DeltaNet | 3 recurrent per 1 full attention | [Hugging Face documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) |
| Kimi K3 (Moonshot, 2026) | Kimi Delta Attention | 3 recurrent per 1 full attention | [Kimi Team](https://arxiv.org/html/2607.24653v1) |

![Diagram: six rows with one cell per layer. Llama 3.1 8B has full attention in all 32 layers. Gemma 3 27B and Gemma 4 31B have sliding-window layers with full attention in every 6th. Qwen3.5 9B and Kimi K3 have recurrent layers with full attention in every 4th, and Kimi K3 also in its last layer. Jamba is recurrent with full attention in every 8th](../../visuals/diagrams/theory/02-architecture/layer-stripes.svg)

Diagram: each cell is one layer, in order. In the last three models most layers are recurrent (violet), and only the full-attention layers (yellow) need a KV cache. Kimi K3 repeats its 3 to 1 pattern for 92 layers and ends with one more full-attention layer. Llama 3.1 and Gemma are there for contrast: they have no recurrent layers, and Gemma uses sliding windows (blue) instead. The sources of the layer counts are listed in [Model anatomy case studies](model-anatomy-case-studies.md#case-5-the-2026-long-context-designs). Source: [model_anatomy_case_studies_diagrams.py](../../visuals/src/theory/02-architecture/model_anatomy_case_studies_diagrams.py).

Reported results, all from the developers themselves:

- Jamba needed 4 GB of KV cache at 256,000 tokens where a comparable transformer needed 32 GB. Even with one attention layer in eight, in-context learning worked.
- Nemotron-H matched or beat similar-size transformers and ran up to 3 times faster.
- Kimi Linear cut KV cache use by up to 75% and was 6.3 times faster per output token at a million tokens of context than its full-attention counterpart.
- Kimi K3 is a 2.8 trillion parameter mixture-of-experts model with a million-token window, built on the same 3:1 pattern.

A [2026 interpretability study](https://arxiv.org/html/2611.01909) of Qwen3.5 gives a picture of the division of labour. In a lookup task, the recurrent layers worked out **what to ask for**, and the attention layer **fetched it**. Retrieval ability appeared abruptly at the first attention layer that was kept. This is one study on one task, but it matches the capacity argument above.

The closed labs have not published their architectures, so it is not known whether their models are hybrids.

### Serving a hybrid

A recurrent state changes what the serving stack has to manage.

- The state is small but is **rewritten on every token**, where a KV cache is only appended to.
- That makes the state sensitive to rounding. Error re-enters the recurrence on every step. An [Nvidia engineering post](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/) describes a model served with 4-bit weights and an 8-bit KV cache but a full 32-bit recurrent state for this reason.
- The same post notes that the decode step for these layers is limited by memory bandwidth, not arithmetic, and describes storing recent inputs and replaying them instead of rewriting the full state each step.
- Features that rely on rewinding, such as [speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md) and reusing a shared prompt prefix, need a saved copy of the state at the rewind point. A KV cache can simply be truncated.

## Part B: diffusion language models

### The core idea

An autoregressive model writes one token per pass through the network. A diffusion model starts from a fully hidden block of text and reveals it over a few passes, deciding many positions at once.

For images, diffusion adds and removes continuous noise. Text is discrete, so the "noise" is different. The version that works best is **masking**:

1. **Forward process (training data preparation).** Take real text. Pick a noise level $t$ between 0 and 1. Replace each token with a `[MASK]` symbol with probability $t$.
2. **Training.** The network sees the partly masked text and predicts every masked token at once. The loss is ordinary cross-entropy on the masked positions.
3. **Generation.** Start with all masks. Predict all positions. Keep the confident predictions, re-mask the rest, and repeat with fewer masks each time.

If this looks like BERT's masked language modelling, it is. The difference is that the masking rate varies from 0 to 100% during training, which is what turns a fill-in-the-blank model into a generator.

![Animation: one sentence written twice: one token per pass from left to right, then from all masks in four passes that each keep several tokens](../../visuals/gifs/theory/02-architecture/masked-diffusion-unmasking.gif)

Animation: the generation step above beside the autoregressive loop. The top row writes a twelve-word sentence one token per pass, as in the [generation loop animation](../04-generation/autoregressive-generation-loop.md#the-loop). The bottom row starts as all masks, predicts every position, keeps the confident ones and masks the others again, finishing in four passes. One early guess, "dog", is replaced once more of the sentence is fixed. The sentence, the kept positions and the wrong guesses are illustrative. The closing line is Part 4 of [Seeing it in numbers](#seeing-it-in-numbers): 256 passes against 12 for a 256-token block. A diffusion pass costs more than an autoregressive step, so the animation compares passes, not seconds. Source: [alternative_sequence_models.py](../../visuals/src/theory/02-architecture/alternative_sequence_models.py).

### How the field got here

- **D3PM** ([Austin et al., 2021](https://arxiv.org/abs/2107.03006)) set out diffusion for discrete data and showed that the "absorbing state" (mask) version links diffusion to both masked and autoregressive models.
- **SEDD** ([Lou, Meng and Ermon, 2024](https://arxiv.org/abs/2310.16834)) introduced a new training loss and reported outperforming GPT-2 at comparable model size.
- **MDLM** ([Sahoo et al., 2024](https://arxiv.org/abs/2406.07524)) showed that the training objective simplifies to a weighted mix of ordinary masked-language-model losses, and that with good engineering the gap to autoregressive models narrows.
- **LLaDA** ([Nie et al., 2025](https://arxiv.org/pdf/2502.09992)) scaled the recipe to 8 billion parameters, trained from scratch on 2.3 trillion tokens, and reported results broadly competitive with Llama 3 8B.
- **Mercury** ([Inception Labs, 2025](https://arxiv.org/abs/2506.17298)) brought diffusion LLMs to commercial scale. Its smaller coding model reached 1,109 tokens per second on H100 GPUs in independent measurements. Its successor, Mercury 2, added reasoning ([Inception, 2026](https://www.inceptionlabs.ai/blog/introducing-mercury-2)).
- **DiffusionGemma** ([Google DeepMind, 2026](https://arxiv.org/html/2608.00146)) is an open-weight diffusion version of a Gemma 4 model.

### DiffusionGemma as a worked example

The DiffusionGemma report shows how a current design handles the practical problems.

- **It is fine-tuned from an autoregressive model**, not trained from scratch.
- **Text is generated in blocks.** Each block, called a canvas, is 256 tokens. A canvas is refined by denoising, then committed to the history, and the next canvas starts.
- **Two modes share one set of weights.** The history is read causally, like a normal LLM, so its KV cache can be reused. The current canvas is processed bidirectionally, so every position sees every other.
- **The number of steps adapts.** Up to 48 are allowed, and early stopping brings the average to about 12.
- **Speed.** About 20 tokens per forward pass on average, and roughly 1,500 tokens per second on one H100.
- **The cost.** The report states plainly that converting to diffusion introduces a performance penalty relative to the original model. Tokens can be revised inside the current canvas, but earlier canvases are frozen.

![Diagram: an attention grid with history and canvas along both sides. The history rows fill a triangle, so each token reads only what came before it, and none reads the canvas. The canvas rows are filled all the way across, over the whole history and the whole canvas.](../../visuals/diagrams/theory/02-architecture/diffusion-canvas-mask.svg)

Diagram: one denoising step as an attention grid. The triangle is ordinary causal attention. In the yellow block every canvas token reads every other, including those to its right, which is what lets early words be revised to suit later ones. The history never reads the canvas, so its cache stays valid from step to step. Each cell stands for 32 tokens, and the history of 384 is an example. Source: [alternative_sequence_models_diagrams.py](../../visuals/src/theory/02-architecture/alternative_sequence_models_diagrams.py).

### Strengths and weaknesses

| | Diffusion | Autoregressive |
|---|---|---|
| Passes per token | Well under 1 | 1 |
| Cost per pass | Higher: the whole block is recomputed | Low, thanks to the KV cache |
| Can revise earlier output | Yes, within the block being refined | No |
| Sees both directions | Yes, within the block | No |
| KV caching | Not for the block in progress | Full |
| Streaming | Arrives in blocks | Token by token |
| Quality at equal size | Behind, by the developers' own accounts | Reference point |

Two details from LLaDA are worth knowing:

- Because a pure diffusion model recomputes everything each step, LLaDA could not use KV caching at all.
- Seeing both directions helps on tasks that punish left-to-right habits. LLaDA scored 45.6 on a reversed poem-completion test where GPT-4o scored 34.3. This is one task, not a general ranking.

Where diffusion is used in practice is where speed matters more than peak quality: code completion, voice interfaces and other latency-critical work.

## Seeing it in numbers

Four small experiments: selective memory, memory growth, capacity of a fixed state, and passes needed by diffusion.

```python
import numpy as np

rng = np.random.default_rng(0)

# Part 1: a selective recurrence. One number of state, updated per token.
#   h_t = keep_t * h_{t-1} + (1 - keep_t) * x_t
# The gate keep_t depends on the input: "important" tokens open it.
def run(xs, important, selective):
    h = 0.0
    for x, imp in zip(xs, important):
        keep = (0.0 if imp else 1.0) if selective else 0.9
        h = keep * h + (1 - keep) * x
    return h

n = 10_000
xs = rng.normal(size=n)
important = np.zeros(n, dtype=bool)
xs[3], important[3] = 42.0, True            # the one token worth remembering
print("Part 1: remember the value 42 seen at step 3, read out at step 10,000")
print(f"  fixed gate (0.9)    final state = {run(xs, important, False):8.3f}")
print(f"  selective gate      final state = {run(xs, important, True):8.3f}")

# Part 2: what must be stored to generate the next token (numbers per layer).
d_model, kv_per_token = 4096, 2 * 8 * 128   # GQA with 8 KV heads of width 128
state = 16 * 128 * 128                      # e.g. 16 heads, each a 128 x 128 matrix
print("\nPart 2: memory per layer, in numbers stored")
print(f"{'tokens':>10} {'attention KV cache':>20} {'recurrent state':>17}")
for t in (1_000, 32_000, 128_000, 1_000_000):
    print(f"{t:>10,} {t * kv_per_token:>20,} {state:>17,}")

# Part 3: a fixed-size state has a fixed capacity.
# Store key->value pairs in one d x d matrix (S += value * key^T), then look up.
d = 64
def recall_accuracy(n_pairs, trials=20):
    hits = 0
    for _ in range(trials):
        keys = rng.normal(size=(n_pairs, d)) / np.sqrt(d)
        vals = rng.normal(size=(n_pairs, d))
        S = vals.T @ keys                   # sum of outer products
        out = keys @ S.T                    # look up every key
        best = np.argmax(out @ vals.T, axis=1)
        hits += np.mean(best == np.arange(n_pairs))
    return hits / trials

print(f"\nPart 3: exact recall from a {d} x {d} state")
for n_pairs in (8, 32, 64, 256, 1024):
    print(f"  {n_pairs:>5} stored pairs -> {recall_accuracy(n_pairs):6.1%} recalled correctly")

# Part 4: network passes needed to produce a 256-token block.
print("\nPart 4: forward passes for 256 tokens")
print(f"  autoregressive, one token per pass: {256}")
for steps in (48, 12):
    print(f"  diffusion with {steps:>2} denoising steps:   {steps}  ({256 / steps:.1f} tokens per pass)")
```

Output:

```text
Part 1: remember the value 42 seen at step 3, read out at step 10,000
  fixed gate (0.9)    final state =    0.029
  selective gate      final state =   42.000

Part 2: memory per layer, in numbers stored
    tokens   attention KV cache   recurrent state
     1,000            2,048,000           262,144
    32,000           65,536,000           262,144
   128,000          262,144,000           262,144
 1,000,000        2,048,000,000           262,144

Part 3: exact recall from a 64 x 64 state
      8 stored pairs -> 100.0% recalled correctly
     32 stored pairs ->  99.8% recalled correctly
     64 stored pairs ->  98.8% recalled correctly
    256 stored pairs ->  66.6% recalled correctly
   1024 stored pairs ->   9.0% recalled correctly

Part 4: forward passes for 256 tokens
  autoregressive, one token per pass: 256
  diffusion with 48 denoising steps:   48  (5.3 tokens per pass)
  diffusion with 12 denoising steps:   12  (21.3 tokens per pass)
```

Walking through it:

1. **Part 1** runs the simplest possible recurrence: one number of state. With a fixed gate of 0.9 the state forgets steadily, and the value 42 from step 3 has vanished by step 10,000.
2. With a **selective** gate, the model opens the gate for the important token and closes it for everything else. The value survives 9,996 steps of noise untouched. This is the idea behind Mamba's input-dependent parameters, in its most extreme form.
3. **Part 2** compares what must be stored. The attention cache grows with every token: 2 billion numbers per layer at a million tokens for this configuration. The recurrent state stays at 262,144 numbers. The sizes are illustrative, not taken from a specific model.
4. **Part 3** shows the price. It stores key-value pairs by adding outer products into one 64 by 64 matrix, which is linear attention with no gating.
5. Up to about 64 pairs, the same as the key dimension, recall is nearly perfect. At 256 pairs a third are lost. At 1,024 almost all are. Nothing was deleted: the entries overlap until they cannot be told apart.
6. This is the copying and retrieval limit in miniature, and the reason hybrids keep some attention layers. Attention would recall all 1,024, at the cost of storing all 1,024.
7. **Part 4** is arithmetic on DiffusionGemma's published step counts: a 256-token canvas in 12 passes is about 21 tokens per pass. Each pass costs more than an autoregressive step, so the real speedup is smaller than 21 times.

These are toy calculations with random vectors. Trained models use their state more cleverly, with gating and the delta rule, but the capacity is still bounded by the state's size.

![Diagram: two plots. On the left, numbers stored against tokens read: the attention cache climbs from about 2 million to 2 billion, and the fixed state stays flat at 262,144. On the right, recall from a fixed state against pairs stored: close to 100% up to 64 pairs, then 66.6% at 256 and 9.0% at 1,024.](../../visuals/diagrams/theory/02-architecture/fixed-state-capacity.svg)

Diagram: the results of Parts 2 and 3. The flat line on the left is the saving, and the fall on the right (yellow) is its price. The two panels use different states: 262,144 numbers on the left, and one 64 by 64 matrix, or 4,096 numbers, on the right. A larger state would move the fall to the right but not remove it. Source: [alternative_sequence_models_diagrams.py](../../visuals/src/theory/02-architecture/alternative_sequence_models_diagrams.py).

## Trade-offs

| Design | Cost as context grows | Exact recall from context | Maturity (late 2026) |
|---|---|---|---|
| Full attention | Compute and memory grow | Strong | Default |
| Pure SSM or linear attention | Constant per token | Weak beyond state capacity | Research and small models |
| Hybrid (mostly recurrent, some attention) | Reduced: only attention layers keep a cache | Strong, via the attention layers | In several large open models |
| Diffusion generation | Like its backbone, usually a transformer | Like its backbone | Commercial for speed-critical uses; quality behind |

## Common confusions

- **"Mamba replaced transformers."** Pure SSMs have not displaced transformers at large scale. What spread is the hybrid.
- **"State-space models are good at tracking state."** The name refers to the mathematics. On formal state-tracking tasks, Mamba-style models share the transformer's limits.
- **"Linear attention is attention that happens to be cheaper."** Behaviourally it is a recurrent layer with a fixed-size memory. It gives up the exact lookup that makes softmax attention what it is.
- **"Diffusion language models are not transformers."** Most are transformers. What changes is the training objective and the generation procedure.
- **"Diffusion text models add noise to words like image models add noise to pixels."** The successful ones mask tokens. Nothing continuous is added.
- **"A fixed-size state means the model forgets everything old."** A selective gate can hold one thing indefinitely. The limit is on how **much** can be held, not for how long.
- **"Hybrids are a compromise that is worse at both."** The published results show hybrids matching full-attention models of the same size while being cheaper at long context. Those results come from the developers, so independent confirmation matters.

## Related concepts

- [Before transformers](../01-foundations/before-transformers.md): the RNNs and LSTMs these ideas descend from.
- [Self-attention](self-attention.md): what is being replaced or thinned out.
- [Long-context attention variants](long-context-attention-variants.md): making attention itself cheaper.
- [Model anatomy case studies](model-anatomy-case-studies.md): published model designs side by side.
- [Autoregressive generation loop](../04-generation/autoregressive-generation-loop.md): the generation method diffusion departs from.
- [Mixture of experts](mixture-of-experts.md): often combined with hybrids in large models.
- [KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md): the memory that a fixed state avoids.
- [Speculative decoding](../../hardware-engineering/02-inference-optimisation/speculative-decoding.md): another way to produce more than one token per large-model pass.

## Sources

- Gu, Goel and Ré (2022), [Efficiently Modeling Long Sequences with Structured State Spaces](https://arxiv.org/abs/2111.00396)
- Gu and Dao (2023), [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/pdf/2312.00752)
- Dao and Gu (2024), [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)
- Lahoti et al. (2026), [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/pdf/2603.15569)
- Peng et al. (2023), [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048)
- Beck et al. (2024), [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)
- Yang, Kautz and Hatamizadeh (2025), [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- Kimi Team (2025), [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/html/2510.26692v2)
- Kimi Team (2026), [Kimi K3: Open Frontier Intelligence](https://arxiv.org/html/2607.24653v1)
- Lieber et al. (2024), [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/pdf/2403.19887)
- Blakeman et al. (2025), [Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models](https://arxiv.org/abs/2504.03624)
- Hugging Face, [Qwen3.5 model documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5) (read December 2026)
- Zeng, Feng and Chen (2026), [Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models](https://arxiv.org/html/2611.01909)
- Jelassi et al. (2024), [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032)
- Merrill, Petty and Sabharwal (2024), [The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819)
- Liou et al. (2026), [ReplaySSM: Rethinking State Storage for Faster Hybrid-Model Decoding](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- AI Weekly (2026), [Mamba-3 lands as hybrid SSM-transformer models spread](https://aiweekly.co/alerts/mamba-3-lands-as-hybrid-ssm-transformer-models-spread)
- Austin et al. (2021), [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006)
- Lou, Meng and Ermon (2024), [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834)
- Sahoo et al. (2024), [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524)
- Nie et al. (2025), [Large Language Diffusion Models](https://arxiv.org/pdf/2502.09992)
- Inception Labs (2025), [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298)
- Inception (2026), [Introducing Mercury 2](https://www.inceptionlabs.ai/blog/introducing-mercury-2)
- DiffusionGemma Team, Google DeepMind (2026), [DiffusionGemma Technical Report](https://arxiv.org/html/2608.00146)
