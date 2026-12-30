# Inference arithmetic

## In one sentence

Inference arithmetic is the handful of back-of-envelope sums, operations per token, bytes read per step, and bytes of cache per token, that predict how fast and how cheaply a model can generate text on given hardware before anything is measured.

## Why it matters

- It tells you what is possible. A measured speed means little without the ceiling to compare it with.
- It explains pricing. Output tokens cost several times more than input tokens for a reason the sums make plain.
- It tells you which optimisation will help. Quantisation helps when memory is the limit. Batching helps when arithmetic sits idle.
- Every other note in this section is a way of moving one of these numbers.

## Three numbers per model

### 1. Operations per token

Running one token through the model uses each weight once, in one multiplication and one addition. So:

$$\text{operations per token} \approx 2 \times \text{parameters}$$

An 8-billion-parameter model needs about 16 billion operations per token. This rule comes from [kipply (2022)](https://kipp.ly/transformer-inference-arithmetic/) and ignores the attention scores themselves, which only matter at very long context.

### 2. Bytes of weights

Every forward pass reads every weight from memory once.

$$\text{weight bytes} = \text{parameters} \times \text{bytes per weight}$$

At 16 bits that is 2 bytes per weight: 16 GB for the 8-billion-parameter model. This read happens once per pass however many tokens are in the pass.

### 3. Bytes of KV cache per token

The [KV cache](kv-caching.md) stores a key and a value for every token, in every layer.

$$\text{cache bytes per token} = 2 \times \text{bytes per number} \times \text{layers} \times \text{KV heads} \times \text{head size}$$

For Llama 3.1 8B that is 128 KiB per token. A 2,000-token conversation holds about 260 MB.

## Two numbers per chip

- **Arithmetic rate.** Operations per second. About $990 \times 10^{12}$ for an H100 at 16 bits.
- **Memory bandwidth.** Bytes per second from main memory. About $3.35 \times 10^{12}$ for an H100.

A step can go no faster than the slower of the two allows. That is the [roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md).

## The two phases

Generation has two phases with opposite profiles.

| | Prefill | Decode |
|---|---|---|
| What happens | The whole prompt is processed in one pass | One new token per pass |
| Tokens per pass | Hundreds to thousands | One per sequence |
| Weight reads per token | A tiny share of one | A whole one, at batch 1 |
| Limited by | Arithmetic | Memory bandwidth |
| Sets | Time to first token | Tokens per second |

### Prefill

All prompt tokens go through together, so the weights are read once and used thousands of times.

$$t_\text{prefill} \approx \frac{\text{prompt tokens} \times 2 \times \text{parameters}}{\text{arithmetic rate}}$$

### Decode

Each step reads all the weights, and every sequence's cache, to produce one token per sequence.

$$t_\text{step} \geq \frac{\text{weight bytes} + \text{batch} \times \text{cache bytes per sequence}}{\text{memory bandwidth}}$$

This is the lower bound given in the [Scaling Book](https://jax-ml.github.io/scaling-book/inference/) (Austin et al., 2025). The arithmetic bound, batch × operations per token ÷ arithmetic rate, applies too, but at realistic context lengths the memory bound is the larger.

## The crossover batch size

For the weights alone, memory and arithmetic take equal time when the batch equals the chip's operations per byte:

$$B_\text{crit} = \frac{\text{arithmetic rate}}{\text{memory bandwidth}} \times \frac{\text{bytes per weight}}{2}$$

- For an H100 at 16 bits this is about 295. The Scaling Book gives the same figure, and 240 for Google's TPU v5e.
- kipply's worked example on an older A100 arrives at 208.

Below it, arithmetic units wait for memory. Above it, the chip is fully used.

Two things follow.

- **Prefill passes the threshold easily.** A prompt of a few hundred tokens is enough.
- **Decode rarely does.** It would need hundreds of sequences generating at once, each with its own cache. The cache both fills memory and adds to the bytes read per step.

![Animation: decode step time as the batch grows past the crossover](../../visuals/gifs/hardware-engineering/02-inference-optimisation/decode-crossover-batch.gif)

Animation: one decode step of an 8-billion-parameter model at 16 bits on an H100, counting the weights alone as the formula above does. Reading the weights takes a fixed 4.8 ms, and the arithmetic takes 0.016 ms per sequence. Up to a batch of 295 the step time does not move, so the total tokens per second climb while each user still gets 209. Past it the arithmetic sets the step time: the total stays near 62,000 and each user slows down. Cache reads are left out here. The worked example further down adds them, and with them decode rarely reaches this point. Source: [inference_arithmetic.py](../../visuals/src/hardware-engineering/02-inference-optimisation/inference_arithmetic.py).

## The metrics

| Metric | Definition | Set by |
|---|---|---|
| Time to first token (TTFT) | From sending the request to receiving the first token | Queueing, then prefill |
| Inter-token latency (ITL), also time per output token (TPOT) | Average gap between consecutive tokens | Decode step time |
| Output speed | Output tokens per second | 1 ÷ ITL, roughly |
| End-to-end latency | From sending the request to the last token | TTFT + ITL × output tokens |
| Throughput | Total tokens per second across all users | Batch ÷ step time |

Definitions follow [NVIDIA's benchmarking guide](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html) (read December 2026). Its formula for ITL is (end-to-end latency − TTFT) ÷ (output tokens − 1).

![Diagram: Two timelines. In the first, one request waits in a queue, goes through prefill and then produces ten evenly spaced tokens, with brackets for time to first token, inter-token latency and end-to-end latency. In the second, four overlapping requests share the GPU, and a frame picks out a stretch of time in which 11 tokens arrive.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/request-timeline.svg)

Diagram: every metric counts from the moments when tokens (yellow) reach the user. The first three belong to one request. Throughput belongs to the server: it counts the tokens of every request in a stretch of time and divides by that time. All the times are made up, and requests 2 and 3 began before the picture starts. Source: [inference_arithmetic_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/inference_arithmetic_diagrams.py).

Two traps:

- **Output speed is defined in more than one way.** [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) divides output tokens by the whole request duration, including the wait for the first token. That is lower than 1 ÷ ITL.
- **Reasoning models shift the meaning of "first token".** Artificial Analysis reports both the first token of any kind and the first token of the answer, since thinking comes first.

## Latency against throughput

Batching makes each step slower and the system faster.

- Per user: each step takes longer, so tokens arrive more slowly.
- In total: each step yields more tokens, so cost per token falls.

The worked example below shows one user getting 205 tokens per second alone, or 102 when sharing with 63 others, while total output rises from 205 to over 6,500 tokens per second.

![Diagram: a curve of cost per million output tokens, on a log scale, against the speed each user sees. Batch 1 gives 205 tokens per second at \$3.546, batch 8 gives 185 at \$0.493, batch 32 gives 137 at \$0.166, batch 64 gives 102 at \$0.111, and batch 128 gives 68 at \$0.084.](../../visuals/diagrams/hardware-engineering/05-serving-systems/speed-against-cost.svg)

Diagram: the same trade in money, for the model and chip of the worked example below. Each point is a batch: the number of users served together. Going from one user to 64 halves each user's speed and makes a token 32 times cheaper (yellow). The GPU is assumed to cost \$2.62 an hour and to be always busy. [Inference economics](../05-serving-systems/inference-economics.md) works out the prices. Source: [inference_economics_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/inference_economics_diagrams.py).

This is the central trade of serving. See [batching and paged attention](batching-and-paged-attention.md).

## Why output tokens cost more than input tokens

- An input token is one of thousands sharing a single read of the weights during prefill. Its cost is arithmetic only.
- An output token needs a full pass of its own. At batch 1 it pays for a whole read of the weights.

In the worked example an output token takes 300 times the GPU time of an input token at batch 1, and 9 times at batch 64. API price lists generally charge more for output than for input, which reflects the batched case.

Cached input tokens cost less still, because prefill is skipped for them. See [prompt and prefix caching](prompt-and-prefix-caching.md).

## The sums in code

```python
# Llama 3.1 8B on one NVIDIA H100, everything stored as 16-bit numbers.
PARAMS, LAYERS, KV_HEADS, HEAD_DIM = 8.03e9, 32, 8, 128
BYTES = 2                                        # bytes per number
BANDWIDTH, FLOPS, HBM = 3.35e12, 990e12, 80e9    # bytes/s, operations/s, bytes

weights = PARAMS * BYTES                         # bytes read once per forward pass
flops_per_token = 2 * PARAMS                     # one multiply and one add per weight
kv_per_token = 2 * BYTES * LAYERS * KV_HEADS * HEAD_DIM   # keys and values, every layer

print(f"weights {weights / 1e9:.1f} GB, {flops_per_token / 1e9:.1f} GFLOPs per token, "
      f"KV cache {kv_per_token / 1024:.0f} KiB per token")

def decode_step(batch, context):
    """Lower bound on the time for one decode step that yields one token per sequence."""
    kv = batch * context * kv_per_token
    t_memory = (weights + kv) / BANDWIDTH        # read the weights once, plus every cache
    t_compute = batch * flops_per_token / FLOPS
    return max(t_memory, t_compute), t_memory > t_compute, weights + kv

print("\nDecode, 2,000 tokens of context per sequence")
print(f"{'batch':>6} {'step ms':>8} {'tok/s per user':>15} {'tok/s total':>12} {'limit':>8} {'memory GB':>10}")
for batch in (1, 8, 64, 128, 295):
    t, mem_bound, used = decode_step(batch, 2000)
    fits = "" if used <= HBM else "  does not fit"
    print(f"{batch:>6} {t * 1e3:>8.2f} {1 / t:>15.0f} {batch / t:>12.0f} "
          f"{'memory' if mem_bound else 'compute':>8} {used / 1e9:>10.1f}{fits}")

print("\nPrefill (time to first token, ignoring queueing)")
for prompt in (100, 2_000, 32_000):
    t = max(prompt * flops_per_token / FLOPS, weights / BANDWIDTH)
    print(f"  {prompt:>6} prompt tokens: {t * 1e3:>7.1f} ms")

t_in = flops_per_token / FLOPS                   # GPU time per prompt token in a long prefill
print("\nGPU time per token")
print(f"  input token (prefill):        {t_in * 1e6:>8.1f} microseconds")
for batch in (1, 64):
    t, _, _ = decode_step(batch, 2000)
    print(f"  output token, batch {batch:>3}:      {t / batch * 1e6:>8.1f} microseconds  ({t / batch / t_in:.0f}x input)")

GPU_PER_HOUR = 2.50                              # assumed rental price, US dollars
t, _, _ = decode_step(64, 2000)
print(f"\nAt batch 64 and ${GPU_PER_HOUR:.2f}/hour: ${GPU_PER_HOUR / (64 / t * 3600) * 1e6:.3f} per million output tokens")
```

Output:

```text
weights 16.1 GB, 16.1 GFLOPs per token, KV cache 128 KiB per token

Decode, 2,000 tokens of context per sequence
 batch  step ms  tok/s per user  tok/s total    limit  memory GB
     1     4.87             205          205   memory       16.3
     8     5.42             185         1476   memory       18.2
    64     9.80             102         6529   memory       32.8
   128    14.81              68         8643   memory       49.6
   295    27.88              36        10582   memory       93.4  does not fit

Prefill (time to first token, ignoring queueing)
     100 prompt tokens:     4.8 ms
    2000 prompt tokens:    32.4 ms
   32000 prompt tokens:   519.1 ms

GPU time per token
  input token (prefill):            16.2 microseconds
  output token, batch   1:        4872.3 microseconds  (300x input)
  output token, batch  64:         153.2 microseconds  (9x input)

At batch 64 and $2.50/hour: $0.106 per million output tokens
```

Walking through it:

1. The first block sets the model and chip figures. The model's shape is from [model anatomy case studies](../../theory/02-architecture/model-anatomy-case-studies.md).
2. The next three lines compute the three per-model numbers: 16.1 GB of weights, 16.1 billion operations per token, 128 KiB of cache per token.
3. `decode_step` returns the larger of the memory time and the arithmetic time, and the memory in use.
4. At batch 1 the step takes 4.87 ms: the time to read 16 GB at 3.35 TB/s. Nothing can make one sequence faster on this chip without shrinking the weights.
5. At batch 64 the step takes 9.8 ms. Half of that is now reading caches: 64 sequences × 2,000 tokens × 128 KiB is 16.8 GB, as much as the weights.
6. At batch 295, the crossover for weights alone, the caches would need 77 GB and no longer fit beside the weights in 80 GB. The step is still memory-bound.
7. Prefill of 2,000 tokens takes 32 ms. A 32,000-token prompt takes about half a second.
8. The last block divides step time by batch size to get GPU time per output token, and compares it with the time per input token.
9. The final line turns throughput into a cost, using an assumed rental price.

These are ceilings from first principles, not measurements. The price is an assumption for illustration.

## How close real systems get

- kipply compared a prediction of 16.8 ms per step with a measured 22.0 ms on one benchmark: the real system reached about three quarters of the ceiling.
- [zeux.io (2024)](https://zeux.io/2024/03/15/llm-inference-sol/) calls the memory bound the "speed of light" for inference: a 7-billion-parameter model at 16 bits on a consumer GPU with 1,008 GB/s cannot beat about 14 ms per token.

What the simple sums leave out:

- Queueing and scheduling, which often dominate TTFT under load.
- Sampling, tokenisation and network time.
- Kernel launch overhead. See [graph compilation and operator fusion](graph-compilation-and-operator-fusion.md).
- Attention over very long contexts, where the cache read grows with position.
- Communication between GPUs when a model is split across several.

## Which lever moves which number

| Technique | What it changes |
|---|---|
| [Quantisation](quantisation.md) | Bytes per weight, so decode step time |
| [Batching](batching-and-paged-attention.md) | Tokens per weight read |
| [KV caching](kv-caching.md) | Turns each decode step from a full re-read of the context into one token's work |
| [Cache compression](kv-cache-compression-and-tiering.md) | Cache bytes per token |
| [Prompt caching](prompt-and-prefix-caching.md) | Prefill tokens |
| [Speculative decoding](speculative-decoding.md) | Tokens accepted per large-model pass |
| [Pruning](pruning-and-sparsity.md) | Parameters |
| [Routing](model-routing-and-cascades.md) | Which model runs at all |
| Faster memory | Memory bandwidth. See [memory technology](../01-compute-fundamentals/memory-technology.md) |

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Larger batch | Lower cost per token | Slower tokens per user; more cache memory |
| Fewer bits per weight | Faster decode; smaller footprint | Possible quality loss |
| Longer context | More information for the model | Longer prefill; larger cache; slower steps |
| Splitting a model across GPUs | Fits larger models; adds bandwidth | Communication overhead |
| Optimising for TTFT | Responsive feel | May cost throughput |

## Common confusions

- **"A faster GPU means faster generation."** At small batch, speed follows memory bandwidth, not arithmetic rate.
- **"Operations per token set the speed."** They set prefill time. Decode is set by bytes read.
- **"Tokens per second is one number."** Per-user speed and total throughput move in opposite directions as batch grows.
- **"TTFT is prefill time."** Under load it is mostly queueing.
- **"Input and output tokens are the same work."** The same operations, but output tokens cannot share a read of the weights within a sequence.
- **"The KV cache is small beside the weights."** At batch 64 and 2,000 tokens it equals them.
- **"These sums predict real speed."** They give the ceiling. Real systems reach a fraction of it.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): where the two limits come from.
- [KV caching](kv-caching.md): the cache whose size appears above.
- [Batching and paged attention](batching-and-paged-attention.md): using the idle arithmetic.
- [Quantisation](quantisation.md): shrinking the bytes.
- [Disaggregated prefill and decode](../05-serving-systems/disaggregated-prefill-and-decode.md): giving each phase its own hardware.
- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): chips built around the decode bound.
- [Inference economics](../05-serving-systems/inference-economics.md): from tokens per second to price.
- [The autoregressive generation loop](../../theory/04-generation/autoregressive-generation-loop.md): the loop being timed.
- [Profiling and utilisation](../03-gpu-kernels/profiling-and-utilisation.md): checking the estimates against measurements.
- [Multi-GPU inference](../05-serving-systems/multi-gpu-inference.md): the single-GPU bound this extends.
- [Memory roadmap](../06-hardware-landscape/memory-roadmap.md): the bandwidth figures of coming memory generations.
- [Inference-specialised chips](../06-hardware-landscape/inference-specialised-chips.md): chips that lift the bandwidth ceiling with on-chip memory.

## Sources

- kipply (2022), [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)
- zeux.io (2024), [LLM inference speed of light](https://zeux.io/2024/03/15/llm-inference-sol/)
- Austin et al. (2025), [How to Scale Your Model: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)
- NVIDIA, [LLM inference benchmarking: metrics](https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html) (read December 2026)
- Artificial Analysis, [Language Model API Performance Benchmarking Methodology](https://artificialanalysis.ai/methodology/performance-benchmarking) (read December 2026)
