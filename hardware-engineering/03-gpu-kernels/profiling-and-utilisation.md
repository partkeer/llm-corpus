# Profiling and utilisation

## In one sentence

Profiling means measuring where time actually goes instead of guessing, and for GPUs it comes in three levels: a single number that says how much of the chip's arithmetic capacity a job uses (model FLOPs utilisation), a timeline that shows which operations and gaps make up a step, and a per-kernel report that shows why one kernel is slow.

## Why it matters

- The most widely watched number, "GPU utilisation", does not mean what it appears to mean. A chip can show 100% while doing a few per cent of the work it could.
- Large training runs commonly use well under half of their hardware's arithmetic capacity. Finding the reason is worth more than buying more chips.
- Every optimisation in this corpus is a claim about a bottleneck. Profiling is how the claim is checked for a particular model on a particular machine.
- Without measurement, effort goes into the wrong place. Speeding up a kernel that takes 5% of the time gains at most 5%.

## Three questions, three levels

| Question | Tool | Unit of answer |
|---|---|---|
| How much of the chip's capacity am I using? | Model FLOPs utilisation, tensor-core counters | One percentage per job |
| Where does a step's time go? | PyTorch profiler, Nsight Systems | A timeline or table of operations |
| Why is this kernel slow? | Nsight Compute | Hardware counters for one kernel |

The order matters. Start with the single number to learn whether there is a problem. Use the timeline to find which part. Open the kernel report only for a kernel that has earned it.

## The number everyone watches

The `nvidia-smi` tool prints a "GPU-Util" percentage. Many dashboards plot it.

[NVIDIA's documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html) defines it as: "Percent of time over the past sample period during which one or more kernels was executing on the GPU." The sample period is between one-sixth of a second and one second.

So it is a busy flag averaged over time. It says nothing about how much of the chip the running kernel uses.

| Situation | Reported | Reality |
|---|---|---|
| One small kernel running continuously on one SM | 100% | An H100 has 132 SMs; nearly all are idle |
| A memory copy running the whole time | 100% | No arithmetic at all |
| Well-tuned kernels, but waiting on data 60% of the time | 40% | Correctly shows the stall |

What it is good for:

- **A low or sawtooth reading is informative.** It means the GPU is waiting, usually for data or for the CPU.
- **A high reading is not.** It only says that something was always running.

![Diagram: three panels, each showing one second across and the 132 SMs of an H100 upwards. One tiny kernel is a thin line along the bottom: reported 100%, real 1%. Big kernels that stall are four tall bars with gaps: reported 40%, real 36%; those that run steadily fill nine tenths of the panel: reported 100%, real 90%](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/busy-is-not-used.svg)

Diagram: the reported figure (yellow) only measures how long something was running. The real figure is the blue share of the panel. That is why the first and third jobs both read 100%. The jobs are the made-up ones from the code later in this note. Share of peak is drawn as if it were share of SMs, and when the stalls happen is invented. Source: [profiling_and_utilisation_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/profiling_and_utilisation_diagrams.py).

A [Systalyze blog post](https://www.systalyze.com/blog/your-gpu-dashboard-is-lying-to-you) (2026) notes that the same number is what cloud dashboards and experiment trackers display, and claims real throughput can be as low as 1% of capacity while it reads 100%. That post promotes the company's own tool, but the definition it quotes matches NVIDIA's.

The "memory utilisation" figure beside it has the same character: it is the share of time memory was being read or written, not how full the memory is.

## Model FLOPs utilisation

### Definition

The [PaLM paper](https://arxiv.org/pdf/2204.02311) (Chowdhery et al., 2022) introduced **model FLOPs utilisation (MFU)**: observed throughput in tokens per second, divided by the throughput the system would reach if it ran at its peak arithmetic rate.

$$\text{MFU} = \frac{\text{tokens per second} \times \text{operations the model needs per token}}{\text{number of chips} \times \text{peak operations per second per chip}}$$

- The numerator needs only a stopwatch and the model's size.
- The denominator comes from the chip's data sheet.
- Nothing about the implementation enters, so runs on different systems can be compared.

For operations per token, the usual rule is 2 per parameter for a forward pass and 6 per parameter for a training step (forward plus backward). See [Scaling laws](../../theory/03-training/scaling-laws.md) and [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md).

### MFU against HFU

The paper contrasts MFU with the older **hardware FLOPs utilisation (HFU)**: operations the hardware actually executed, over peak.

| | Counts | Problem |
|---|---|---|
| HFU | Everything the chip did | Rises when work is wasted. Recomputing activations to save memory adds operations without adding progress |
| MFU | Only the operations the model requires | None of that kind: wasted work lowers it |

[Activation checkpointing](../04-training-systems/activation-checkpointing-and-gradient-accumulation.md) is the standard example. It raises HFU and lowers MFU. PaLM reported 46.2% MFU and 57.8% HFU for the same run.

### What values are normal

Training, from the PaLM paper's comparison table:

| Model | Chips | MFU |
|---|---|---|
| GPT-3 (175B) | V100 | 21.3% |
| Gopher (280B) | 4,096 TPU v3 | 32.5% |
| Megatron-Turing NLG (530B) | 2,240 A100 | 30.2% |
| PaLM (540B) | 6,144 TPU v4 | 46.2% |

More recent fleet-wide figures from an [NVIDIA blog post](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) (2026), using a closely related measure described below:

- General LLM training jobs averaged 17.2%.
- The best-tuned runs reached 30 to 40%.
- Other job types averaged between 5.8% and 11.4%.

So a careful training run sits at 30 to 50%, and a typical one much lower. Nobody reaches 100%: data loading, communication between chips, normalisation layers, optimiser updates and checkpointing all take time without doing matrix arithmetic.

Inference is different, and the difference is not a fault:

- **Prefill** is compute-bound and can score high. [Pope et al. (2022)](https://arxiv.org/pdf/2211.05102) report 76% MFU for large-batch prompt processing on PaLM 540B.
- **Decode** is memory-bound. At batch size 1 the chip spends its time reading weights, and MFU is a fraction of one per cent. This is expected from the [roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md).
- For decode, the meaningful comparison is with the memory-bandwidth limit, not the arithmetic peak.

### Measuring it from the chip

MFU needs a formula for operations per token, which is awkward for unusual models and mixed precisions. NVIDIA's post describes **tensor FLOP utilisation (TFU)**, read from counters on the chip instead.

- It multiplies how active the tensor-core pipeline was by the ratio of the current clock speed to a reference maximum.
- It needs no knowledge of the model, so a whole fleet can be measured the same way.
- Across 174 jobs, the post reports a correlation of 0.98 with MFU reported by the applications, agreeing within one percentage point on average.
- It counts all tensor-core work, useful or not. So MFU should come out at or below it.

These are NVIDIA's own measurements of its own metric.

### SM occupancy as a middle ground

Some sites report the share of SMs that are active, which at least distinguishes one busy SM from all of them. [Mila's cluster guide](https://docs.mila.quebec/userguides/compute_utilization_guidelines/profiling/) (read December 2026) gives rough bands for it:

| SM occupancy | Their assessment |
|---|---|
| Below 5% | Critical waste |
| About 15% | Poor: the GPU is mostly waiting |
| About 30% | Good |
| 50% or more | Well optimised |

This "occupancy" is a fleet-monitoring number. It is not the per-kernel occupancy (warps resident per SM) from the [CUDA execution model](cuda-execution-model.md) note.

## Finding where the time goes

A single number says there is a gap. A timeline says where.

### The asynchronous trap

One fact must be understood before timing anything on a GPU. The [PyTorch documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html) states: "By default, GPU operations are asynchronous." A call that uses the GPU places work in a queue and returns at once.

Consequences:

- Timing a line of Python with a wall clock measures the time to queue the work, not to do it.
- The waiting then shows up at whichever later line first needs a result on the CPU, such as printing a loss or copying a tensor back.
- That innocent line is then blamed for everything before it.

The remedies:

- Use a profiler that records GPU-side times.
- Or call `torch.cuda.synchronize()` before reading the clock, which waits for the queue to empty.
- For debugging only, the environment variable `CUDA_LAUNCH_BLOCKING=1` makes every call wait. It slows the program and changes what is being measured.

### PyTorch profiler

The built-in profiler records each operation and the kernels it launches. From the [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html):

| Feature | What it gives |
|---|---|
| `activities` | Choose CPU-side operators, GPU kernels, or both |
| `record_function("name")` | Label a region of your own code so it appears in the report |
| `key_averages().table(...)` | A table of operations, sortable by time |
| Self time against total time | Self time excludes time spent in operations called from inside; total includes it |
| `profile_memory=True` | Memory allocated and freed per operation |
| `export_chrome_trace(...)` | A timeline file for a trace viewer |
| `schedule` | Skip some steps, warm up, record a few, repeat |

How to read the table:

- **Sort by self time.** Total time counts children twice over: a model's top-level call contains everything.
- **Skip the first steps.** They include one-off costs such as memory allocation and compilation. The recipe notes that the first use of GPU profiling can add overhead of its own.
- **Record a few steps, not a whole run.** The recipe warns that long recordings are slow and produce very large files, which is what `schedule` is for.
- **Look for things that are not model arithmetic.** Copies between CPU and GPU, data loading, Python overhead and sampling on the CPU are the usual surprises.

### Nsight Systems

NVIDIA's system-wide tool shows the same picture below the framework. From the [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html):

- A timeline with a row per CPU thread, the CUDA calls it makes, and the kernels running on each GPU.
- Regions can be labelled from code with NVTX annotations. The timeline shows when CPU threads were inside each region and projects it onto the GPU rows, showing the GPU work that region launched.
- Collection can be limited to a marked part of the program to keep the data small.

Its use is finding gaps: stretches where the GPU rows are empty while a CPU thread is busy. That pattern means the GPU is waiting for the CPU.

### What the timeline usually shows

| Pattern | Likely cause | Where to read more |
|---|---|---|
| Regular gaps between steps | Data loading cannot keep up | [Data loading and storage](../04-training-systems/data-loading-and-storage.md) |
| Many tiny kernels, each with launch overhead | Unfused small operations | [Graph compilation and operator fusion](../02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Long waits in communication calls | Gradient or activation exchange between chips | [Collective communication](../04-training-systems/collective-communication.md) |
| Copies between CPU and GPU inside the step | A tensor created on the wrong device, or a value read back too often | This note |
| A CPU-side stage between GPU stages | Sampling, tokenising or grammar masking on the CPU | [Cost of constrained decoding](../02-inference-optimisation/cost-of-constrained-decoding.md) |
| Periodic long pauses | Checkpoint writes | [Checkpointing and fault tolerance](../04-training-systems/checkpointing-and-fault-tolerance.md) |

![Diagram: six short timelines, each with a CPU lane and a GPU lane. Data loading leaves gaps between steps, unfused operations leave many slivers, communication leaves waits at the end of each step, and copies interrupt a step on both lanes. Sampling leaves a CPU block after each token's kernels, and checkpoint writes leave a long pause after many steps](../../visuals/diagrams/hardware-engineering/03-gpu-kernels/timeline-patterns.svg)

Diagram: look for what the GPU waits for (yellow) and where it falls: between steps, inside one, or after many. With tiny kernels, the launches themselves are the wait. All timings are made up, and each timeline has its own scale. Real traces are messier, with many more rows and often several of these patterns at once. Source: [profiling_and_utilisation_diagrams.py](../../visuals/src/hardware-engineering/03-gpu-kernels/profiling_and_utilisation_diagrams.py).

A case study from a [Trainy blog post](https://www.trainy.ai/blog/gpu-utilization-misleading-metric) (2025) shows the sequence:

1. Tuning data loading and mixed precision brought a training job to 100% reported utilisation.
2. Its MFU was then calculated: 20%.
3. Profiling showed time going on small unfused operations.
4. Fused kernels and a better parallelism layout raised MFU to 38% and made training 4 times faster.

This is one company's account of one customer, but the order of steps is the general method.

## Asking why one kernel is slow

When the timeline shows one kernel dominating, Nsight Compute examines that kernel alone. From its [profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/):

**How it measures.**

- It reads hardware counters while the kernel runs.
- The chip can only collect a limited number of counters at once. So the tool **replays** the kernel several times, saving the memory the kernel can touch and restoring what it wrote before each pass.
- More metrics mean more passes and more overhead. Metrics are grouped into sections and sets, from a quick basic set to a full one.
- This makes it a tool for one kernel in isolation, not for a whole training run.

**What it reports.**

| Section | Tells you | Related note |
|---|---|---|
| Speed of light | Achieved share of the theoretical maximum for compute and for memory | [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Roofline charts | Where the kernel sits against the compute and memory limits, per precision | Same |
| Memory workload analysis | Sectors per request, cache hit rates, shared-memory bank conflicts | [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md) |
| Occupancy | Warps resident per SM and what limits them | [CUDA execution model](cuda-execution-model.md) |
| Warp state sampling | Why sampled warps were stalled: waiting on memory, at a barrier, and so on | Same |

The tool attaches advice to some findings. For example, for warps stalled at a barrier it suggests dividing work into more uniform blocks.

Most LLM practitioners rarely need this level. It matters to people writing kernels, and to anyone verifying that a library kernel behaves as advertised on a new chip.

## A working order

1. **Compute MFU** from tokens per second. If it is in the normal range for the workload, stop.
2. **Check the busy flag.** If reported utilisation is low or oscillating, the GPU is being starved. Fix data loading or CPU work first.
3. **Record a short profile** after warm-up. Sort by self time.
4. **Group the entries**: model arithmetic, attention, copies, CPU work, communication.
5. **Fix the largest non-arithmetic group.** Then measure again, because the bottleneck moves.
6. **Only then examine individual kernels.**

## The three levels in code

A toy calculation with invented but realistic numbers. It needs no GPU.

```python
# Three ways to describe how busy a GPU is, on made-up but realistic numbers.

def smi_utilisation(busy_ms, window_ms=1000):
    """nvidia-smi style: share of the window in which ANY kernel was running."""
    return busy_ms / window_ms

def mfu(tokens_per_s, flops_per_token, peak_flops):
    """Model FLOPs utilisation: useful arithmetic done / arithmetic the chip could do."""
    return tokens_per_s * flops_per_token / peak_flops

PEAK = 990e12                   # H100, 16-bit, operations per second
N = 8.03e9                      # parameters (Llama 3.1 8B)

print("1. The busy flag hides how much of the chip is used")
for label, busy_ms, share_of_chip in [("one tiny kernel all second", 1000, 0.01),
                                      ("big kernels, data stalls", 400, 0.90),
                                      ("big kernels, no stalls", 1000, 0.90)]:
    print(f"   {label:<28} reported {smi_utilisation(busy_ms):>4.0%}   "
          f"real share of peak {smi_utilisation(busy_ms) * share_of_chip:>4.0%}")

print("\n2. MFU for training: 6 operations per parameter per token")
for tok_s in [4_000, 8_000]:
    print(f"   {tok_s:>6,} tokens/s  ->  MFU {mfu(tok_s, 6 * N, PEAK):.0%}")

print("\n3. MFU for inference: 2 operations per parameter per token")
for label, tok_s in [("prefill, long prompt", 30_000), ("decode, batch 1", 150), ("decode, batch 64", 6_000)]:
    print(f"   {label:<22} {tok_s:>7,} tokens/s  ->  MFU {mfu(tok_s, 2 * N, PEAK):6.2%}")

print("\n4. A profile is a list of (name, self time): sort it, then add it up")
profile = {"aten::linear (matmul)": 41.0, "attention kernel": 22.0, "aten::copy_ (CPU to GPU)": 14.0,
           "layer norm, residual adds": 9.0, "sampling on CPU": 8.0, "python overhead": 6.0}
total = sum(profile.values())
running = 0.0
for name, ms in sorted(profile.items(), key=lambda kv: -kv[1]):
    running += ms
    print(f"   {name:<28} {ms:>5.1f} ms  {ms / total:>4.0%}  cumulative {running / total:>4.0%}")
matmul_share = (41.0 + 22.0) / total
print(f"   Matrix multiplication and attention take {matmul_share:.0%} of the time; the other {1 - matmul_share:.0%} does no model arithmetic.")
```

Output:

```text
1. The busy flag hides how much of the chip is used
   one tiny kernel all second   reported 100%   real share of peak   1%
   big kernels, data stalls     reported  40%   real share of peak  36%
   big kernels, no stalls       reported 100%   real share of peak  90%

2. MFU for training: 6 operations per parameter per token
    4,000 tokens/s  ->  MFU 19%
    8,000 tokens/s  ->  MFU 39%

3. MFU for inference: 2 operations per parameter per token
   prefill, long prompt    30,000 tokens/s  ->  MFU 48.67%
   decode, batch 1            150 tokens/s  ->  MFU  0.24%
   decode, batch 64         6,000 tokens/s  ->  MFU  9.73%

4. A profile is a list of (name, self time): sort it, then add it up
   aten::linear (matmul)         41.0 ms   41%  cumulative  41%
   attention kernel              22.0 ms   22%  cumulative  63%
   aten::copy_ (CPU to GPU)      14.0 ms   14%  cumulative  77%
   layer norm, residual adds      9.0 ms    9%  cumulative  86%
   sampling on CPU                8.0 ms    8%  cumulative  94%
   python overhead                6.0 ms    6%  cumulative 100%
   Matrix multiplication and attention take 63% of the time; the other 37% does no model arithmetic.
```

Walking through it:

1. **`smi_utilisation`** is the busy-flag definition: time any kernel was running, over the window.
2. **`mfu`** is the PaLM definition for one chip: tokens per second times operations per token, over peak.
3. **Part 1** shows three jobs. The first reads 100% while using 1% of the chip. The second reads 40% and really is stalled. Only the third is healthy.
4. **Part 2** uses 6 operations per parameter for training. On one H100, an 8-billion-parameter model would need about 8,000 tokens per second to reach 39%.
5. **Part 3** uses 2 operations per parameter. Prefill scores 49%. Decode at batch 1 scores 0.24%, and at batch 64 about 10%. The speeds are close to the memory-limited figures in [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md), so the low MFU reflects the workload, not a fault.
6. **Part 4** sorts a made-up profile by self time. The last line gives the point: 37% of the step does no model arithmetic, so even perfect matrix kernels cannot lift MFU past what the remaining 63% achieves.

## Trade-offs

| Tool or metric | Strength | Weakness |
|---|---|---|
| `nvidia-smi` utilisation | Always available, no setup | Only a busy flag; a high value proves little |
| MFU | Comparable across systems, tied to useful work | Needs an operation count per token; low by nature for decode |
| HFU | Easy to read from counters | Rewards wasted work |
| TFU | No model knowledge needed, works fleet-wide | NVIDIA only; counts padding and recomputation as work |
| PyTorch profiler | Speaks in model-level operations | Adds overhead; large traces |
| Nsight Systems | Whole-system timeline, including CPU threads | More to learn; framework names need annotations |
| Nsight Compute | Explains a single kernel in hardware terms | Replays kernels; unsuitable for whole runs |

## Common confusions

- **"100% GPU utilisation means the GPU is fully used."** It means a kernel was always running.
- **"Memory utilisation in `nvidia-smi` is how full the memory is."** It is the share of time memory was being accessed. Memory in use is a separate figure.
- **"Low MFU in decode means a badly written server."** Decode is limited by memory traffic. Compare it with the bandwidth limit.
- **"MFU and HFU are the same."** HFU counts wasted work as work.
- **"The slow line in my Python script is the slow operation."** With asynchronous execution, it is often just the first line that had to wait.
- **"Profile the first step."** It includes one-off start-up costs.
- **"A profiler shows the true speed."** Profiling adds overhead. Use it to find proportions, and a plain run to measure speed.
- **"Occupancy means the same thing everywhere."** Fleet dashboards mean active SMs. Kernel reports mean warps resident per SM.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): the limits a kernel is measured against.
- [Inference arithmetic](../02-inference-optimisation/inference-arithmetic.md): expected speeds to compare measurements with.
- [CUDA execution model](cuda-execution-model.md): kernels, warps and occupancy.
- [Shared memory, bank conflicts and coalescing](shared-memory-bank-conflicts-and-coalescing.md): the memory metrics explained.
- [Attention kernels in practice](attention-kernels-in-practice.md): kernels whose published speeds are percentages of peak.
- [Graph compilation and operator fusion](../02-inference-optimisation/graph-compilation-and-operator-fusion.md): the cure for many small kernels.
- [Training memory accounting](../04-training-systems/training-memory-accounting.md): profiling memory instead of time.
- [Scaling laws](../../theory/03-training/scaling-laws.md): operations per token.

## Sources

- Chowdhery et al. (2022), [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/pdf/2204.02311): definition of MFU and HFU
- Pope et al. (2022), [Efficiently Scaling Transformer Inference](https://arxiv.org/pdf/2211.05102)
- Pedersen et al. (2026), [Measure GPU Compute Efficiency at Scale with NVIDIA Tensor Flop Utilization](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/) (NVIDIA blog)
- NVIDIA, [nvidia-smi documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html) (read December 2026)
- NVIDIA, [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) (read December 2026)
- NVIDIA, [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) (read December 2026)
- PyTorch, [Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) and [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) (read December 2026)
- Baviskar (2025), [GPU Utilization is a Misleading Metric](https://www.trainy.ai/blog/gpu-utilization-misleading-metric) (Trainy blog)
- Systalyze (2026), [Your GPU dashboard is lying to you](https://www.systalyze.com/blog/your-gpu-dashboard-is-lying-to-you) (vendor blog)
- Mila, [Could My Job Run Faster? How to Identify GPU Waste](https://docs.mila.quebec/userguides/compute_utilization_guidelines/profiling/) (read December 2026)
