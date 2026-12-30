# On-device inference

## In one sentence

On-device inference runs the model on the user's own phone or laptop instead of in a datacentre, which removes the network and the per-token bill but confines the model to a few gigabytes of shared memory, a few tens of gigabytes per second of memory bandwidth, and a power budget of a few watts.

## Why it matters

- **Privacy.** The prompt never leaves the device.
- **Latency and availability.** No network round trip, and it works offline.
- **Cost.** The user's hardware and battery pay for the tokens, not the provider (see [Inference economics](inference-economics.md)).
- **It is already widespread.** Google says Gemini Nano runs on over 140 million Android devices ([Android Developers Blog, 2026](https://android-developers.googleblog.com/2026/07/android-on-device-inference.html)).
- **It is where the hardware limits bite hardest.** Every idea in the inference-optimisation track (quantisation, memory-bound decoding, KV cache size) decides whether a model runs at all, not merely how cheaply.

## What changes on a device

| | Datacentre GPU (H100) | Flagship phone | Laptop |
|---|---|---|---|
| Memory for the model | 80 GB, dedicated | 8 to 16 GB, shared with everything | 16 to 128 GB, shared |
| Memory bandwidth | 3,350 GB/s | About 60 GB/s | About 90 GB/s (two DDR5 channels) to 614 GB/s (M5 Max) |
| Power | Hundreds of watts, liquid or forced-air cooling | A few watts, no fan | Tens of watts |
| Users at once | Dozens to hundreds, batched | One | One |
| Limit on long runs | None by design | Heat | Heat and battery |

The phone bandwidth figure is from measurements by [Cai et al. (2026)](https://arxiv.org/html/2607.05475). The laptop figures are from [CPU inference](../01-compute-fundamentals/cpu-inference.md) and [Other accelerators](../01-compute-fundamentals/other-accelerators.md).

Two consequences follow at once:

- **No batching.** A datacentre spreads each read of the weights across many users. A device has one user, so it always runs at the least efficient point of the curve described in [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md).
- **Model size is capped by memory, and speed by bandwidth.** Both push towards small, heavily quantised models.

## Constraint 1: memory

A phone's memory is shared between the operating system, every open app, and the model. The model cannot have most of it.

What has to fit:

- **Weights.** Parameters times bits per weight. At 16 bits, a 3-billion-parameter model is 6 GB. At 4 bits it is 1.5 GB.
- **KV cache.** Grows with context length (see [KV caching](../02-inference-optimisation/kv-caching.md)).
- **Runtime overhead.** Buffers, the tokeniser, the engine itself.

Measured and reported figures:

- A survey of phones concludes that for most devices a 4-bit 7-billion-parameter model is the upper limit, and that it typically needs at least 4 GB of RAM ([Xiao et al., 2024](https://arxiv.org/html/2410.03613)).
- Meta's ExecuTorch examples report resident memory of 1,921 MiB for a 4-bit Llama 3.2 1B and 3,726 MiB for the 3B, on a OnePlus 12. The unquantised 3B needed 7,419 MiB and was only tested on that 16 GB phone ([ExecuTorch Llama README](https://android.googlesource.com/platform/external/executorch/+/refs/heads/main/examples/models/llama/README.md)).
- Apple's on-device model of about 3 billion parameters uses a mix of 2-bit and 4-bit weights, averaging 3.7 bits per weight ([Apple, 2024](https://machinelearning.apple.com/research/introducing-apple-foundation-models)).

This is why [quantisation](../02-inference-optimisation/quantisation.md) is not optional here. [Laskaridis et al. (2024)](https://arxiv.org/pdf/2403.12844) put it plainly: quantisation makes execution viable, at a non-negligible accuracy cost.

### Tricks to shrink the footprint

| Trick | What it does | Example |
|---|---|---|
| Low-bit weights with recovery training | 2 to 4 bits per weight, with adapters or quantisation-aware training to recover quality | Apple; Llama 3.2 SpinQuant and QAT+LoRA |
| Keep some parameters off the accelerator | Per-layer embeddings are held and computed on the CPU, so only the core weights occupy accelerator memory | Gemma 3n |
| Memory-map the embedding table | The table is read from the file as a lookup, not held in working memory | Phi Silica |
| Nested models | One set of weights contains a smaller working model inside it | Gemma 3n's MatFormer |
| Short context | Caps the KV cache | Phi Silica shipped with 2,000 tokens |
| Small adapters for each task | One base model serves many features; each adapter is tens of megabytes | Apple |

Google reports that [Gemma 3n](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/) (2025) has 5 and 8 billion raw parameters in its two sizes but runs in as little as 2 GB and 3 GB, comparable to conventional 2- and 4-billion-parameter models.

The adapter approach is the device version of [multi-tenant serving](multi-tenant-serving.md): the "tenants" are features of the operating system, such as summarising mail or proofreading.

## Constraint 2: memory bandwidth

Generating a token means reading every weight once. With one user, speed is at most:

$$\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{model size in bytes}}$$

At about 60 GB/s, a 2 GB model cannot exceed about 30 tokens per second, whatever the processor. Studies confirm the picture: on-device decoding is memory-bound ([Xiao et al.](https://arxiv.org/html/2410.03613); Cai et al.).

![Diagram: three models on four devices, with the share of usable memory each one fills and its fastest possible speed. Llama 3.2 1B, 3B and 3.1 8B: on a phone with 8 GB, 21% and 77 tokens per second, 57% and 30, and 127%, which does not fit. On a phone with 16 GB, 10% and 77, 28% and 30, 63% and 12. On a laptop with 16 GB, 10% and 119, 28% and 46, 63% and 18. On a unified-memory laptop with 128 GB, 1% and 810, 4% and 313, 8% and 125.](../../visuals/diagrams/hardware-engineering/05-serving-systems/fit-and-speed.svg)

Diagram: whether a 4-bit model fits (blue) and how fast it could run (yellow). The two phones differ in memory but not in bandwidth, so more memory lets the 8B model in without making any model faster. The figures come from the worked example below, which assumes that half the memory is usable. The percentages are my arithmetic. Speeds are ceilings, and real ones are lower. Source: [on_device_inference_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/on_device_inference_diagrams.py).

Reported speeds, all developer- or author-measured on different setups, so not directly comparable:

| Model | Device and engine | Decode speed | Source |
|---|---|---|---|
| Apple on-device model, about 3B | iPhone 15 Pro | 30 tokens/s | Apple |
| Llama 3.2 1B, 4-bit | OnePlus 12, ExecuTorch on CPU | 50.2 tokens/s | ExecuTorch |
| Llama 3.2 3B, 4-bit | OnePlus 12, ExecuTorch on CPU | 19.7 tokens/s | ExecuTorch |
| Llama 3 8B, 4-bit | Galaxy S24, ExecuTorch on CPU | About 11 tokens/s | ExecuTorch |
| Phi Silica | Copilot+ PC, NPU | Up to 20 tokens/s | Microsoft |
| Llama 3.1 8B | MacBook Pro M3 Max, in a browser | 41.1 tokens/s (57.7 native) | WebLLM |

The pattern is the one the bound predicts: each step up in model size divides speed by roughly the same factor.

Laptops with [unified memory](../01-compute-fundamentals/other-accelerators.md) change the picture. A machine with over 100 GB of memory at several hundred GB/s can hold and run models that no phone and few single consumer graphics cards can.

## Constraint 3: power and heat

A phone has no fan. Sustained work heats it until the operating system slows the processor down.

[Tummalapalli et al. (2026)](https://arxiv.org/html/2603.23640v1) ran a 1.5-billion-parameter model repeatedly on four platforms:

- **iPhone 16 Pro.** Peaked at 40.35 tokens per second, fell to 25.31 once the phone reported a "Warm" state, and settled at 22.56 in a "Hot" state from the eighth run onward: 44% below peak.
- **Galaxy S24 Ultra.** The thermal governor cut GPU frequency to 231 MHz, from 629 to 680 MHz before.
- **A laptop RTX 4050.** Sustained 131.7 tokens per second at 34.1 W.
- **A Raspberry Pi with a small NPU module.** 6.9 tokens per second at under 2 W, with almost no variation.

![Diagram: a line of tokens per second over 20 runs on an iPhone 16 Pro. It starts at a peak of about 40, falls to 33 by the third run and 23 by the fourth, then stays between about 21 and 24. The phone is normal for two runs, warm from the third and hot from the eighth. The average when hot is 22.56, 44% below the peak. A Raspberry Pi with an NPU stays flat at 6.9.](../../visuals/diagrams/hardware-engineering/05-serving-systems/sustained-speed.svg)

Diagram: 20 runs, one straight after another. The phone ends up 44% slower than its peak (yellow), and nearly all of that is lost by the fourth run, before it reports being hot. The Raspberry Pi is much slower but hardly changes. I read the phone's points off figure 4 of the paper, so each is approximate. The Pi is drawn at its average. Source: [on_device_inference_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/on_device_inference_diagrams.py).

The authors conclude that on phones, thermal management, not peak compute, is the binding constraint. They note that the results are for one model and prompt type.

So a single benchmark run overstates what a phone can sustain. Laskaridis et al. reach a similar verdict from energy and thermal measurements: continuous execution of LLMs on phones remains out of reach.

Short, occasional requests are fine. Long agent loops or continuous transcription-and-summarise workloads are where this bites.

## CPU, GPU or NPU

A modern phone or laptop chip contains all three (see [Other accelerators](../01-compute-fundamentals/other-accelerators.md) for what an NPU is).

Cai et al. measured all three backends on recent flagship phones and found a "phase split":

| Phase | Limited by | Best backend in their tests |
|---|---|---|
| Prefill (reading the prompt) | Arithmetic | NPU: over 1,400 tokens per second |
| Decode (generating) | Memory bandwidth | CPU: about 70 tokens per second, GPU close behind, NPU last |

![Diagram: two bar charts in tokens per second. Reading the prompt: CPU 386, GPU 862, NPU 1,748. Writing the answer: CPU 70, GPU 61, NPU 24. Below them, the arithmetic limits are under 0.4, 2.53 and 16.15 trillion operations per second, and the memory bandwidths are 57 to 60 GB/s for the CPU and GPU and 39.7 for the NPU.](../../visuals/diagrams/hardware-engineering/05-serving-systems/phase-split.svg)

Diagram: the NPU (yellow) is the fastest of the three at reading a prompt and the slowest at writing the answer. The two charts have different scales. All bars are Llama 3.2 1B on one phone, a Xiaomi 15, with the fastest app for each processor, from table 4 of [Cai et al.](https://arxiv.org/html/2607.05475). They leave out apps that also quantise activations. The bottom row shows what limits each phase. Source: [on_device_inference_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/on_device_inference_diagrams.py).

Why the NPU loses at decoding in their measurements:

- **Slower memory access.** Once data spills out of the NPU's local memory, its bandwidth to main memory was 39.7 GB/s, against 57 to 60 GB/s for the CPU and GPU.
- **Static shapes.** NPU software stacks compile a fixed-size graph. The context window must be allocated in full up front, even though the real context grows one token at a time.
- **Framework maturity.** Differences between frameworks reached 10 times on NPUs.

Their suggestion is to pick the backend for each phase: NPU for prefill, CPU or GPU for decode.

Microsoft's [Phi Silica](https://blogs.windows.com/windowsexperience/2024/12/06/phi-silica-small-but-mighty-on-device-slm/) (2024) shows what working around static shapes looks like. The prompt is processed in fixed chunks of 64 tokens with a sliding window, because the NPU stack requires fixed tensor shapes. Microsoft reports a time to first token of 230 ms for short prompts, and that generating on the NPU used 56% less power than on the CPU.

That last point is the real case for NPUs: energy, not speed. Cai et al. also find that quantising activations as well as weights more than doubles NPU throughput and halves energy, but raises perplexity by 4.7% to 20.7%.

Practical points for CPU execution, from Xiao et al.:

- Set the thread count to the number of fast cores. Adding the slow efficiency cores usually does not help.
- GPUs help prefill more than decode.
- Special Arm instructions for small-integer dot products gave up to a 6 times speed-up.

An NPU's headline rating in "TOPS" (trillions of operations per second) describes arithmetic speed. Tummalapalli et al. make the point that this matters for prefill, while sustained decoding depends on memory bandwidth.

## How the model reaches the app

| Route | How it works | Example |
|---|---|---|
| Operating-system model | One model is shipped and updated by the system and shared by all apps through an API | Gemini Nano in Android's AICore; Apple's on-device model; Phi Silica in Windows |
| App-bundled model | The app ships its own weights and runtime | ExecuTorch, llama.cpp |
| Browser | A web page downloads weights and runs them with WebGPU | WebLLM |
| Local server | A background program serves models to other programs on the same machine | Ollama |

### The system-model route

A shared system model solves the memory problem that would arise if every app loaded its own multi-gigabyte model.

[Android's documentation](https://developer.android.com/ai/gemini-nano) (read December 2026) describes the design:

- Gemini Nano runs inside a system service called AICore, which manages model distribution and updates.
- AICore has no direct internet access and is isolated from most other packages.
- It is built to isolate each request and not to keep a record of inputs or outputs after processing.
- Apps do not pay the storage or memory cost of the model.

The cost is control: the app gets whichever model the device has, with its token limits, and only on supported hardware.

### The browser route

[WebLLM](https://arxiv.org/pdf/2412.15803) (Ruan et al., 2024) compiles model kernels to WebGPU and runs the engine in a background worker so the page stays responsive. The authors report up to about 80% of native speed on the same laptop. Nothing is installed, and the same code runs on any device with a WebGPU browser.

### The local-server route

On laptops and desktops, tools such as Ollama keep a model in memory for a while after use and unload it when idle: five minutes by default ([Ollama FAQ](https://docs.ollama.com/faq)). This is the single-machine version of the model swapping described in [Multi-tenant serving](multi-tenant-serving.md).

## Local, remote, or both

A device model is far smaller than a frontier model, and less capable on hard tasks. The usual answer is a hybrid:

- **Simple, private, or latency-critical tasks** stay on the device: summarising a notification, proofreading, classifying.
- **Hard tasks** go to a server model.

Apple's 2024 description covers both an on-device model and a larger server model. Deciding which request goes where is a form of [model routing](../02-inference-optimisation/model-routing-and-cascades.md).

## A worked example

The code estimates, for three open models and four illustrative devices, whether the model fits in memory, the ceiling on decode speed set by memory bandwidth, and the energy for one reply. Device figures and the phone's power draw are assumptions, labelled as such.

```python
# Will it fit, how fast could it go, and what does it do to the battery?
# Back-of-envelope bounds for local inference. Device figures are illustrative assumptions.
GIB = 2**30
BITS_PER_WEIGHT = 4.89                 # a common 4-bit GGUF recipe (Q4_K_M)
CONTEXT = 4096                         # tokens of KV cache to budget for
APP_SHARE = 0.5                        # assumed share of RAM one app may use

MODELS = {                             # parameters, layers, KV heads, head dimension
    "Llama 3.2 1B": (1.24e9, 16, 8, 64),
    "Llama 3.2 3B": (3.21e9, 28, 8, 128),
    "Llama 3.1 8B": (8.03e9, 32, 8, 128),
}
DEVICES = {                            # RAM in GiB, memory bandwidth in GB/s
    "phone, 8 GB": (8, 58),
    "phone, 16 GB": (16, 58),
    "laptop, 16 GB": (16, 90),
    "laptop, 128 GB unified": (128, 614),
}

def footprint(params, layers, kv_heads, head_dim):
    weights = params * BITS_PER_WEIGHT / 8
    kv = CONTEXT * 2 * 2 * layers * kv_heads * head_dim      # keys and values, 2 bytes each
    return weights, kv

print("1. Memory needed (GiB)")
for name, spec in MODELS.items():
    w, kv = footprint(*spec)
    print(f"  {name:<14} weights {w / GIB:5.2f} + KV cache {kv / GIB:4.2f} = {(w + kv) / GIB:5.2f}")

print("\n2. Does it fit, and the ceiling on tokens per second")
print(f"  {'device':<24}" + "".join(f"{n:>16}" for n in MODELS))
for dev, (ram, bandwidth) in DEVICES.items():
    cells = []
    for spec in MODELS.values():
        w, kv = footprint(*spec)
        fits = (w + kv) / GIB <= ram * APP_SHARE
        cells.append(f"{bandwidth * 1e9 / w:.0f} tok/s" if fits else "does not fit")
    print(f"  {dev:<24}" + "".join(f"{c:>16}" for c in cells))

print("\n3. Energy for a 500-token reply")
CASES = {                              # tokens per second, watts, battery in watt-hours
    "phone (assumed)": (20, 5, 15),
    "laptop GPU (measured)": (131.7, 34.1, 70),
}
for name, (tps, watts, battery) in CASES.items():
    joules = 500 / tps * watts
    share = joules / 3600 / battery
    hours = battery / watts
    print(f"  {name:<22} {tps / watts:4.1f} tok/J  {joules:5.0f} J  {share:6.2%} of battery  "
          f"flat after {hours:3.1f} h of non-stop generation")
```

Output:

```text
1. Memory needed (GiB)
  Llama 3.2 1B   weights  0.71 + KV cache 0.12 =  0.83
  Llama 3.2 3B   weights  1.83 + KV cache 0.44 =  2.26
  Llama 3.1 8B   weights  4.57 + KV cache 0.50 =  5.07

2. Does it fit, and the ceiling on tokens per second
  device                      Llama 3.2 1B    Llama 3.2 3B    Llama 3.1 8B
  phone, 8 GB                     77 tok/s        30 tok/s    does not fit
  phone, 16 GB                    77 tok/s        30 tok/s        12 tok/s
  laptop, 16 GB                  119 tok/s        46 tok/s        18 tok/s
  laptop, 128 GB unified         810 tok/s       313 tok/s       125 tok/s

3. Energy for a 500-token reply
  phone (assumed)         4.0 tok/J    125 J   0.23% of battery  flat after 3.0 h of non-stop generation
  laptop GPU (measured)   3.9 tok/J    129 J   0.05% of battery  flat after 2.1 h of non-stop generation
```

Walking through it:

1. **`footprint` sizes the two big items.** Weights are parameters times 4.89 bits. The KV cache is keys and values at 2 bytes each, for every layer and head, for 4,096 tokens.
2. **Table 1.** The 8B model needs 5.07 GiB. The KV cache is small beside the weights for small contexts, but it is half a gigabyte on a device where every gigabyte counts.
3. **`APP_SHARE` is the crude part.** It assumes one app may use half the device's memory. Real limits depend on the operating system and what else is running.
4. **Table 2, fit.** The 8B model does not fit on the 8 GB phone under that assumption. It fits on a 16 GB phone, which matches the ExecuTorch note that 8B needs 4-bit weights to fit even on some high-end phones.
5. **Table 2, speed.** Bandwidth divided by weight bytes. On the phone: 77, 30 and 12 tokens per second for the three models.
6. **Compare with measurements.** ExecuTorch reports 50.2, 19.7 and about 11 on a OnePlus 12. The first two are about two-thirds of the ceiling. The comparison is rough: the bandwidth figure was measured on newer phones, and the quantisation formats differ.
7. **The laptop rows.** Two-channel DDR5 gives a modest gain. Unified memory at 614 GB/s lifts the ceiling for the 8B model to 125 tokens per second, which is why such machines are popular for local models.
8. **Table 3, energy.** The laptop row uses the measured 131.7 tokens per second at 34.1 W from Tummalapalli et al. The phone row is an assumption of 20 tokens per second at 5 W. Battery sizes of 15 and 70 watt-hours are also assumptions.
9. **One reply is cheap.** About 125 joules, a fraction of a percent of the battery.
10. **Continuous generation is not.** At these power draws the battery is flat in two to three hours, and the phone would have throttled long before.
11. **What is left out.** Prefill, thermal throttling, the screen, and everything else the device is doing.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| On-device over server | Privacy, offline use, no per-token bill, no network latency | Much smaller model; battery and heat; uneven hardware across users |
| Fewer bits per weight | Fits in memory; faster decode | Accuracy loss, larger for small models |
| System-provided model | No download, shared memory, updated for you | No choice of model; limited to supported devices |
| App-bundled model | Full control over model and version | Gigabytes of download and memory for each app |
| NPU | Low power; fast prefill | Fixed shapes, weaker decode, immature tooling |
| CPU | Works everywhere; good decode speed | Higher power; competes with the rest of the system |
| Browser | Nothing to install; portable | Slower than native; large download on each device |
| Short context | Small KV cache | Long documents must be chunked |

## Common confusions

**"A phone with a fast NPU will generate text quickly."** NPUs speed up reading the prompt. Generation is limited by memory bandwidth, and in published measurements CPUs often decode faster.

**"If the model file is 2 GB and the phone has 8 GB, it fits."** The phone's memory is shared with the system and other apps, and the KV cache and runtime need space too.

**"Benchmark speed is what users get."** The first run is the fastest. Phones slow down as they heat, by over 40% in one study.

**"On-device means free."** There is no bill, but the user pays in battery, heat, storage, and a smaller model.

**"On-device models are just small server models."** They are designed for the constraint: mixed low-bit weights, parameters parked on the CPU, nested sub-models, and swappable adapters.

**"TOPS tells you how fast an LLM will run."** It measures arithmetic throughput, which governs prefill. Decode depends on how fast weights can be read from memory.

**"Local inference is more energy-efficient."** Not necessarily. A device serves one user per read of the weights, where a datacentre GPU serves many. The advantage of local inference is privacy and availability, not efficiency.

## Related concepts

- [Quantisation](../02-inference-optimisation/quantisation.md): the technique that makes any of this possible.
- [CPU inference](../01-compute-fundamentals/cpu-inference.md): memory channels, threads and vector instructions.
- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): NPUs and unified memory.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): the bandwidth bound used in the worked example.
- [KV caching](../02-inference-optimisation/kv-caching.md): the memory that grows with context.
- [Model file formats and loading](model-file-formats-and-loading.md): GGUF and memory mapping.
- [Serving engines compared](serving-engines-compared.md): llama.cpp and other local engines.
- [Multi-tenant serving](multi-tenant-serving.md): adapters and model swapping at datacentre scale.
- [Fine-tuning and PEFT](../../theory/03-training/fine-tuning-and-peft.md): the adapters used for per-feature behaviour.
- [Model routing and cascades](../02-inference-optimisation/model-routing-and-cascades.md): deciding between the device and the server.
- [Inference economics](inference-economics.md): the cost that on-device inference moves to the user.

## Sources

- Apple (2024), [Introducing Apple's On-Device and Server Foundation Models](https://machinelearning.apple.com/research/introducing-apple-foundation-models)
- Sanseviero and Ballantyne, Google (2025), [Introducing Gemma 3n: The developer guide](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/)
- Android Developers, [Gemini Nano](https://developer.android.com/ai/gemini-nano) (read December 2026)
- Chang, Android Developers Blog (2026), [Build intelligent Android apps: On-device inference](https://android-developers.googleblog.com/2026/07/android-on-device-inference.html)
- Pradeep, Microsoft (2024), [Phi Silica, small but mighty on-device SLM](https://blogs.windows.com/windowsexperience/2024/12/06/phi-silica-small-but-mighty-on-device-slm/)
- Meta, [ExecuTorch Llama example README](https://android.googlesource.com/platform/external/executorch/+/refs/heads/main/examples/models/llama/README.md) (read December 2026)
- Ruan et al. (2024), [WebLLM: A High-Performance In-Browser LLM Inference Engine](https://arxiv.org/pdf/2412.15803)
- Laskaridis et al. (2024), [MELTing point: Mobile Evaluation of Language Transformers](https://arxiv.org/pdf/2403.12844)
- Xiao et al. (2024), [Understanding Large Language Models in Your Pockets: Performance Study on COTS Mobile Devices](https://arxiv.org/html/2410.03613)
- Tummalapalli et al. (2026), [LLM Inference at the Edge: Mobile, NPU, and GPU Performance Efficiency Trade-offs Under Sustained Load](https://arxiv.org/html/2603.23640v1)
- Cai et al. (2026), [Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference](https://arxiv.org/html/2607.05475)
- Ollama, [FAQ](https://docs.ollama.com/faq) (read December 2026)
