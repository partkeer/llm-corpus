# Checkpointing and fault tolerance

## In one sentence

A training checkpoint is a saved copy of everything needed to resume a run, and fault tolerance is the practice of saving often enough, cheaply enough and restarting fast enough that hardware failures cost only a small fraction of the total training time.

## Why it matters

- A large training job fails many times. On thousands of GPUs, something breaks every few hours.
- Without checkpoints, each failure would throw away days or weeks of work.
- Checkpoints are not free. Writing them pauses or slows training and loads the storage system, so how often to save is a real optimisation problem.

A note on names: this is a different thing from [activation checkpointing](activation-checkpointing-and-gradient-accumulation.md), which is about memory within one training step.

## The problem: failures grow with job size

One server fails rarely. But a job that needs every one of its servers fails whenever any one of them does.

[Kokolis et al. (2024)](https://arxiv.org/pdf/2410.21680), studying two Meta research clusters with 24,000 GPUs, model this as:

$$\text{MTTF} = \frac{1}{N_\text{nodes} \times r_f}$$

- MTTF is the mean time to failure of the job.
- $N_\text{nodes}$ is the number of servers the job uses.
- $r_f$ is the failure rate per server per day. They measured 6.50 failures per 1,000 node-days on one cluster and 2.34 on the other.

So doubling the job size halves the time between failures.

Their figures:

| Job size | Mean time to failure | Kind of figure |
|---|---|---|
| 8 GPUs | 47.7 days | Observed |
| 1,024 GPUs | 7.9 hours | Observed |
| 16,384 GPUs | 1.8 hours | Projected |
| 131,072 GPUs | 14 minutes | Projected |

![Diagram: Mean time to failure against the number of GPUs in a job, both on log scales. Two observed points, 47.7 days at 8 GPUs and 7.9 hours at 1,024, lie below a falling straight line from the formula. Two projected points, 1.8 hours at 16,384 GPUs and 14 minutes at 131,072, lie on it](../../visuals/diagrams/hardware-engineering/04-training-systems/failure-time-against-size.svg)

Diagram: the four figures in the table (yellow), from weeks between failures down to minutes. Solid points are observed and hollow ones projected. The blue line is my calculation from the formula at 6.50 failures per 1,000 node-days, with 8 GPUs per server. The projections lie on it. The observed jobs failed about three to four times as often as it says, so read it as a trend. Source: [checkpointing_and_fault_tolerance_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/checkpointing_and_fault_tolerance_diagrams.py).

Real runs agree:

- [Llama 3 405B](https://arxiv.org/pdf/2407.21783) had 466 interruptions in a 54-day window: 47 planned and 419 unexpected. About 78% of the unexpected ones were attributed to hardware, with GPU problems the largest share.
- A [504-GPU operational report](https://arxiv.org/html/2605.09370) measured a mean time between failures of 56.2 hours over 55 days.

Failure is the normal condition, not an accident.

## What a checkpoint must contain

Resuming means continuing as if nothing happened. So the checkpoint must hold everything that carries over from one step to the next.

| Item | Why it is needed |
|---|---|
| Model weights | The thing being trained |
| Optimiser state | Adam's running averages. Without them the first steps after a restart behave differently |
| Step or epoch counter | Sets the position in the learning-rate schedule |
| Data position | So that no data is repeated or skipped |
| Random-number state and other small state | For exact reproducibility |

The [PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) shows the minimum: a dictionary with the model's `state_dict`, the optimiser's `state_dict`, the epoch and the latest loss. It stresses that saving the model alone is not enough to resume.

The data position is easy to forget. [CheckFreq](https://www.usenix.org/system/files/fast21-mohan.pdf) notes that resuming without it can repeat or omit data items. [Data loading and storage](data-loading-and-storage.md) shows a loader whose position is just the step number.

### How big is it?

A worked estimate (my arithmetic). Full-precision weights plus Adam's two moments come to 12 bytes per parameter:

- 7 billion parameters: about 84 GB.
- 405 billion parameters: about 4.9 TB.

With sharded training, each GPU writes only its own share. Llama 3 reports between 1 MB and 4 GB of model state per GPU. The 504-GPU report measured about 1.3 TB per checkpoint across the cluster.

For sizes per parameter in training, see [Training memory accounting](training-memory-accounting.md).

## How often to save

Two costs pull in opposite directions:

- **Save too rarely**, and each failure destroys a lot of work. On average, half an interval is lost.
- **Save too often**, and time is wasted writing checkpoints.

### The Young/Daly rule

The classic answer comes from supercomputing. With $\delta$ the time to write a checkpoint and $M$ the mean time between failures, the best interval between checkpoints is approximately:

$$\tau = \sqrt{2\,\delta\,M}$$

This is Young's formula. [Daly (2006)](https://graal.ens-lyon.fr/~lmarchal/scheduling/articles/daly_checkpoint.pdf) refined it for the case where failures are frequent. A simple version of his rule is $\tau = \sqrt{2\delta M} - \delta$ when $\delta < M/2$, and $\tau = M$ otherwise.

The square root has a useful consequence. If failures become four times as frequent, checkpoint twice as often, not four times.

![Animation: two hours of a job saved every 3, 15 and 60 minutes with one failure, beside the curve of average time lost](../../visuals/gifs/hardware-engineering/04-training-systems/young-daly-interval.gif)

Animation: a job that fails about every 108 minutes and takes 1 minute to save, the 16,384-GPU row of the calculator below. Left: two hours of the job with a save every 3, 15 and 60 minutes, and one failure at minute 86. Work is blue, saving is violet, and the work since the last save turns red when the failure hits. The totals are 29 + 2, 7 + 6 and 1 + 25 minutes. Right: the average time lost against the interval. The time spent saving falls, the work lost to failures rises, and their sum is lowest at $\sqrt{2 \times 1 \times 108} \approx 14.7$ minutes, where 13.6% is lost. At 3 minutes it is 35% and at 60 minutes 29%. Source: [checkpointing_and_fault_tolerance.py](../../visuals/src/hardware-engineering/04-training-systems/checkpointing_and_fault_tolerance.py).

### A calculator

```python
import math

def young(delta, M):                       # first-order rule
    return math.sqrt(2 * delta * M)

def daly(delta, M):                        # higher-order rule
    if delta >= 2 * M: return M
    x = delta / (2 * M)
    return math.sqrt(2 * delta * M) * (1 + math.sqrt(x) / 3 + x / 9) - delta

# Daly's own examples: checkpoint write time 5 minutes
for M in (24 * 60, 6 * 60, 15):            # mean time between interruptions, in minutes
    print(M, round(young(5, M), 1), round(daly(5, M), 1))

# How the mean time between failures shrinks with job size: MTTF = 1 / (nodes * rate)
rate = 6.5 / 1000                          # failures per node-day
for gpus in (1024, 16384, 131072):
    nodes = gpus / 8                       # 8 GPUs per server
    print(gpus, round(24 / (nodes * rate), 2), "hours")

# Rough cost of a checkpoint interval tau: time spent writing + expected rework after a failure
overhead = lambda tau, delta, M: delta / tau + (tau / 2) / M
M = 1.8 * 60                               # a 16,384-GPU job, in minutes
for delta in (5, 1, 10 / 60):              # checkpoint write time: 5 min, 1 min, 10 s
    tau = young(delta, M)
    print(f"write {delta:5.2f} min -> interval {tau:5.1f} min, overhead {overhead(tau, delta, M):.1%}")
```

Output:

```
1440 120.0 116.7
360 60.0 56.7
15 12.2 9.1
1024 28.85 hours
16384 1.8 hours
131072 0.23 hours
write  5.00 min -> interval  32.9 min, overhead 30.4%
write  1.00 min -> interval  14.7 min, overhead 13.6%
write  0.17 min -> interval   6.0 min, overhead 5.6%
```

Walking through it:

1. **`young` and `daly`** are the two formulas. `daly` is the paper's higher-order version, with correction terms that matter when $\delta$ is not small compared with $M$.
2. **First loop.** With a 5-minute write, the Daly column gives 117, 57 and 9.1 minutes. These match the worked examples in Daly's paper. The two rules agree when failures are rare and diverge when $M$ is only 15 minutes.
3. **Second loop.** The failure model, at 8 GPUs per server and the higher of the two measured rates. It reproduces the paper's projections of 1.8 hours and about 14 minutes (0.23 hours).
4. **Third loop.** A rough overhead: the fraction of time spent writing ($\delta/\tau$) plus the expected fraction lost to rework ($\tau/2$ per failure, one failure every $M$). This simple model is my own and ignores restart time.

One caution on the second loop. The formula gives 28.85 hours for 1,024 GPUs, while the paper observed 7.9 hours for jobs of that size. Treat the formula as showing the trend, not as a precise prediction.

The third loop carries the main lesson. At 16,384 GPUs, a 5-minute checkpoint write costs about 30% of the run even at the best interval. A 10-second write costs under 6%. Kokolis et al. reach the same conclusion: keeping a run of roughly 12,000 GPUs above 90% useful time would need either a much lower failure rate or checkpoint writes on the order of 10 seconds.

So at scale, the priority is to make checkpoints cheap.

### What happens in practice

The 504-GPU report is a useful reality check. Its checkpoints took 18 to 32 seconds to write. The Young/Daly optimum was about 45 minutes, but the run saved every 2.23 hours. Each of its 23 abnormal terminations lost 0.98 hours of training on average.

## Making checkpoints cheap

### Asynchronous checkpoints

Writing to storage is slow. Copying memory is fast. So split the work, as [CheckFreq](https://www.usenix.org/system/files/fast21-mohan.pdf) does:

1. **Snapshot.** Copy the model state in memory. Training must not update weights until this finishes, or the copy would mix two different steps.
2. **Persist.** Write the snapshot to storage in the background while training continues.
3. **One at a time.** Never start a new checkpoint while one is still being written.

![Diagram: Two timelines, each with two checkpoints. In the blocking one, the GPU waits for as long as each write takes. In the asynchronous one, the GPU stops only for a short snapshot and then trains while storage writes the checkpoint. The second snapshot starts when the first write has finished](../../visuals/diagrams/hardware-engineering/04-training-systems/async-checkpoint.svg)

Diagram: two checkpoints of the same size, saved both ways. The writes take equally long. With a snapshot (yellow), training stops only for the copy in memory. The dashed line is the rule of one at a time: the second snapshot may not start before the first write has finished. The lengths are made up, and a real run trains for much longer between saves. Source: [checkpointing_and_fault_tolerance_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/checkpointing_and_fault_tolerance_diagrams.py).

CheckFreq also writes each checkpoint to a new file and keeps two on disk, one complete and one in flight, so a crash during a write cannot corrupt the only good copy. It reports overhead within 3.5% while checkpointing far more often than once per epoch.

PyTorch offers this as `dcp.async_save` in its [Distributed Checkpoint recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html):

- State is first copied to CPU memory, then written in the background.
- The cost is CPU memory: roughly the checkpoint size per rank, times the number of ranks.
- The recipe recommends allowing only one outstanding save at a time.

### Sharded, parallel writes

When the model is sharded across GPUs, each rank can write its own shard at once, with no need to gather the model in one place. This is why Llama 3's per-GPU checkpoint sizes are small.

The catch is the storage system. Llama 3 describes its checkpoint writes as highly bursty, briefly saturating the storage network. Its stated goals were to minimise GPU pause time and to checkpoint more often.

### Smaller checkpoints

[Check-N-Run](https://arxiv.org/pdf/2010.08679) saves only what has changed since the last full checkpoint, and stores it at lower precision. It reports 6–17 times less write bandwidth and 2.5–8 times less storage.

A caveat: that system is for recommendation models, where only a fraction of the huge embedding tables changes between checkpoints. In an LLM nearly every weight changes at every step, so the incremental part transfers poorly.

## Restart cost

Saving is half the story. After a failure the job must:

1. Detect the failure and stop every process.
2. Obtain replacement hardware.
3. Reload the checkpoint.
4. Redo the work since the last checkpoint.

Steps 1–3 are pure loss. Kokolis et al. use 5 to 20 minutes as a representative restart overhead. The 504-GPU report measured a mean of 33 minutes just to load on restart.

The measure that sums this up is the fraction of elapsed time spent on useful training. Llama 3 reports more than 90% despite its 466 interruptions, with only three needing significant manual intervention. Automation matters as much as checkpoint speed.

## File formats and safety

- `torch.save` uses Python's pickle format. The [`torch.load` documentation](https://docs.pytorch.org/docs/2.12/generated/torch.load.html) warns never to load data from an untrusted source. Its `weights_only=True` option restricts loading to tensors and simple types, and the [PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) uses it.
- [safetensors](https://huggingface.co/docs/safetensors/index) is a format designed as a safe alternative to pickle. It holds only tensors and can load them without copying.

## Failures that do not crash

The hardest failures are the quiet ones.

- **Silent data corruption.** [Dixit et al. (2021)](https://arxiv.org/pdf/2102.11245) document processors that return wrong answers with no error logged. In one case a specific core computed $1.1^{53}$ as 0. Testing found hundreds of affected CPUs among hundreds of thousands of machines.
- **Bad nodes.** Kokolis et al. looked for "lemon" nodes, servers that fail again and again. Detecting 40 of them cut the failure rate of large jobs (512 GPUs or more) from 14% to 4%.

A checkpoint cannot help if it faithfully saves corrupted weights. Defences include health checks on servers, monitoring the loss for sudden jumps, and keeping several older checkpoints so the run can go back further than the latest one.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Checkpoint more often | Less work lost per failure | More time writing, more load on storage |
| Asynchronous save | Training barely pauses | Extra CPU memory for the snapshot |
| Sharded parallel write | Fast, nothing to gather | Bursty load on storage |
| Keep many checkpoints | Can go back past a bad one | Storage space |
| Incremental or compressed | Smaller writes | Limited benefit when all weights change |

## Common confusions

- **"A checkpoint is just the weights."** That is enough for inference. Resuming training also needs the optimiser state, the step counter and the data position.
- **"Checkpoint as often as possible."** Each write has a cost. The optimum grows with the square root of the write time and of the time between failures.
- **"Failures are rare events."** At thousands of GPUs they arrive every few hours, and the design must assume them.
- **"Activation checkpointing and checkpointing are related."** They share only a word. One recomputes activations in memory. The other saves the run to disk.
- **"If it did not crash, the result is correct."** Silent data corruption produces wrong numbers without any error.

## Related concepts

- [Training memory accounting](training-memory-accounting.md): the model states that a checkpoint saves.
- [Data loading and storage](data-loading-and-storage.md): resumable data position, and the storage system.
- [Data parallelism and FSDP](data-parallelism-and-fsdp.md): why checkpoints are sharded per rank.
- [Collective communication](collective-communication.md): a failed rank often surfaces as a timeout in a collective.
- [Optimisers and schedules](../../theory/03-training/optimisers-and-schedules.md): the optimiser state and schedule position.
- [Initialisation and stability](../../theory/03-training/initialisation-and-stability.md): loss spikes that are not hardware faults.
- [Model file formats and loading](../05-serving-systems/model-file-formats-and-loading.md): the format checkpoints become when served.

## Sources

- Kokolis et al. (2024), [Revisiting Reliability in Large-Scale Machine Learning Research Clusters](https://arxiv.org/pdf/2410.21680)
- Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783)
- Daly (2006), [A higher order estimate of the optimum checkpoint interval for restart dumps](https://graal.ens-lyon.fr/~lmarchal/scheduling/articles/daly_checkpoint.pdf)
- Mohan et al. (2021), [CheckFreq: Frequent, Fine-Grained DNN Checkpointing](https://www.usenix.org/system/files/fast21-mohan.pdf)
- Eisenman et al. (2020), [Check-N-Run: a Checkpointing System for Training Deep Learning Recommendation Models](https://arxiv.org/pdf/2010.08679)
- PyTorch tutorials, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
- PyTorch documentation, [torch.load](https://docs.pytorch.org/docs/2.12/generated/torch.load.html)
- PyTorch tutorials, [Asynchronous Saving with Distributed Checkpoint (DCP)](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
- Hugging Face, [Safetensors](https://huggingface.co/docs/safetensors/index)
- Dixit et al. (2021), [Silent Data Corruptions at Scale](https://arxiv.org/pdf/2102.11245)
- [From Detection to Recovery: Operational Analysis on LLM Pre-training with 504 GPUs](https://arxiv.org/html/2605.09370) (2026)
