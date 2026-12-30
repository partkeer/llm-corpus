# Data loading and storage

## In one sentence

Data loading is the part of the training system that turns files on disk into batches of token IDs on the GPU, fast enough that the GPU never waits and in an order that can be reproduced exactly after a crash.

## Why it matters

- A GPU that is waiting for data is expensive and idle. The loader must always be ahead of it.
- With many GPUs, each one must receive different data. A careless loader silently feeds duplicates.
- A run lasting weeks will be interrupted. The loader must be able to resume from exactly where it stopped.

## The problem it solves

By the time training starts, the text has been collected, cleaned and tokenised. That is the subject of [Pretraining data pipeline](../../theory/03-training/pretraining-data-pipeline.md) and [Tokenisation](../../theory/01-foundations/tokenisation.md).

What remains is an engineering question. Trillions of token IDs sit in storage. Each training step needs a fresh batch of them. How should they be stored and read?

The answer for text turns out to be simpler than for images or audio, and the reasons are worth understanding.

## Step 1: store tokens, not text

Tokenising takes CPU time, and its result never changes. So it is done once, offline, and the token IDs are saved.

The simplest format is a flat array of integers:

- [nanoGPT](https://github.com/karpathy/nanoGPT) writes `train.bin` and `val.bin`, each a single sequence of GPT-2 token IDs stored as raw 16-bit unsigned integers.
- The [Dive into Deep Learning data-path chapter](https://d2l.smola.org/chapter_lm-pretraining/data-path.html) does the same, switching to 32-bit integers when the vocabulary exceeds 65,536 entries. That is the largest count a 16-bit integer can label.

So each token costs 2 or 4 bytes on disk. A worked estimate (my arithmetic): a trillion tokens is 2 TB at 16 bits or 4 TB at 32 bits.

Documents are laid end to end, each closed by an end-of-sequence token. The D2L chapter adds two small companion files per shard: an index of where each document starts, and a manifest of SHA-256 hashes to detect corrupted files.

## Step 2: split into shards

One enormous file is awkward to copy, check and read in parallel. So the data is cut into **shards**: many files of manageable size.

Shards allow:

- Different workers or GPUs to read different files at once.
- Shuffling at file level, by visiting shards in random order.
- Re-downloading one damaged file without touching the rest.

## Step 3: read by memory mapping

**Memory mapping** asks the operating system to treat a file as if it were an array in memory. Nothing is read until a slice is touched. Then only the needed pages are fetched, and the operating system caches them.

![Diagram: two processes each see all 42 pages of one file as a row of outlines. Three pages are filled in both rows, and arrows lead from them to the same three pages in the page cache in main memory. One arrow shows those pages being read from the file on disk. The rest of the file is not read.](../../visuals/diagrams/hardware-engineering/05-serving-systems/memory-mapping.svg)

Diagram: what happens when a program touches one slice. Only the pages that hold the slice (yellow) are read from disk. A second process that needs the same slice, such as another data-loading worker, uses the copy that is already in memory. The file here is a small one of 42 pages. A token file is far larger, but works the same way. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

The benefits:

- A dataset far larger than RAM can be indexed like an ordinary array.
- There is no parsing step. The bytes on disk are already the integers needed.

[Hugging Face Datasets](https://huggingface.co/docs/datasets/about_arrow) relies on the same idea with the Arrow format. Its documentation shows the full English Wikipedia loaded with about 50 MB of extra RAM, because the data is memory-mapped from disk and not loaded.

## Step 4: cut into windows (packing)

The model trains on fixed-length sequences of $T$ tokens. Documents vary in length. There are two ways to reconcile them.

| Approach | How | Drawback |
|---|---|---|
| Padding | One document per sequence, filled out with dummy tokens | Compute is wasted on padding |
| Packing | Concatenate all documents and cut the stream into windows of $T$ | Windows can cut a document, or hold several |

Packing wins on throughput. The D2L chapter measured 38% padding at $T = 1{,}024$ and 78% at $T = 4{,}096$ on its data. Packing gave about 1.6 times the useful throughput at the shorter length and more than 4 times at the longer one. These are measurements from one set-up, a single consumer GPU and a small model.

![Diagram: eight documents of different lengths. Padded, each takes a row of its own and 38% of the space is blank. Packed end to end, the same documents fill five rows with nothing blank, and four of them are cut at the end of a row and continue on the next. Two bars show the measured padding: 38% in rows of 1,024 tokens and 78% in rows of 4,096.](../../visuals/diagrams/hardware-engineering/04-training-systems/padding-against-packing.svg)

Diagram: the GPU computes every cell of a row, so the blanks (yellow) cost as much as text. Packing removes them. The price is that some documents are cut (arrows) and that several share a row. The eight documents are made up, with lengths chosen to leave 38% blank, as in the first bar. The two blues only tell neighbours apart. The bars show the D2L measurements to scale. Source: [data_loading_and_storage_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/data_loading_and_storage_diagrams.py).

Each window reads $T + 1$ tokens, so that the targets are the inputs shifted by one. See [Language modelling objective](../../theory/01-foundations/language-modelling-objective.md).

## Step 5: shuffle, shard across GPUs, and stay resumable

Three requirements meet here:

- **Shuffle**: consecutive batches should not all come from the same source.
- **Distribute**: each GPU must get a different part of each batch.
- **Resume**: after a crash, training must continue with the batches it would have seen.

The D2L chapter states the goal in one line: the batch at step $t$ should be a function of the files, the seed and $t$, and of nothing else.

Its recipe:

1. Number the windows from 0.
2. Draw a random ordering (a permutation) of the window numbers, from a generator seeded by the pair (seed, epoch).
3. Step $t$ takes entries $tG$ to $(t+1)G - 1$ of that ordering, where $G$ is the global batch size.
4. Rank $r$ of `world` ranks takes every `world`-th entry of that slice, starting at position $r$.

Nothing about the past needs to be stored except the step number. That number is the whole "cursor".

![Diagram: 3,906 numbered windows are shuffled with a fixed seed and cut into steps of eight. The eight windows of step 7 are dealt out in turn to two ranks, four each. A run that crashes in step 7 restarts at step 7 and gets the same eight windows.](../../visuals/diagrams/hardware-engineering/04-training-systems/step-to-batch.svg)

Diagram: the recipe with the numbers of the code below: 3,906 windows, a global batch of $G = 8$ and two ranks. The seed fixes the shuffled order, and the step number picks the slice (yellow). A run that crashes and asks for step 7 again therefore gets exactly the windows it missed. The window numbers are the ones the code draws in epoch 0. Source: [data_loading_and_storage_diagrams.py](../../visuals/src/hardware-engineering/04-training-systems/data_loading_and_storage_diagrams.py).

### A runnable sketch

```python
import numpy as np, os, tempfile

# 1. Tokenise once, offline, and store token IDs as raw 16-bit integers
path = os.path.join(tempfile.mkdtemp(), "train.bin")
tokens = np.random.default_rng(0).integers(0, 50_000, size=1_000_000).astype(np.uint16)
tokens.tofile(path)
print(os.path.getsize(path))                         # 2000000 bytes: 2 per token

# 2. Memory-map the file: nothing is read until a slice is touched
data = np.memmap(path, dtype=np.uint16, mode="r")
T = 256                                              # window (context) length
n_windows = (len(data) - 1) // T

# 3. A shuffle that depends only on (seed, epoch), so it can be rebuilt after a crash
def batch(step, global_batch, rank, world, seed=1234, epoch=0):
    perm = np.random.default_rng([seed, epoch]).permutation(n_windows)
    mine = perm[step * global_batch:(step + 1) * global_batch][rank::world]
    x = np.stack([data[i * T:i * T + T] for i in mine]).astype(np.int64)
    y = np.stack([data[i * T + 1:i * T + T + 1] for i in mine]).astype(np.int64)
    return mine, x, y                                # y is x shifted by one token

ids0, x, y = batch(step=7, global_batch=8, rank=0, world=2)
ids1, _, _ = batch(step=7, global_batch=8, rank=1, world=2)
again, _, _ = batch(step=7, global_batch=8, rank=0, world=2)

print(x.shape, bool((x[:, 1:] == y[:, :-1]).all()))  # (4, 256) True
print(set(ids0) & set(ids1), bool((ids0 == again).all()))   # set() True
```

Output:

```
2000000
(4, 256) True
set() True
```

Walking through it:

1. **Block 1** stands in for the offline tokenisation job. One million fake token IDs are written as raw 16-bit integers. The file is exactly 2,000,000 bytes.
2. **Block 2** memory-maps the file. `data` behaves like an array, but no bytes have been read yet.
3. **`batch`, line 1** rebuilds the same permutation every time, because the generator's seed depends only on `(seed, epoch)`.
4. **`batch`, line 2** takes this step's slice of the permutation, then every `world`-th entry starting at `rank`.
5. **`batch`, lines 3–4** read the windows. Only now does the operating system fetch pages from disk. `y` starts one token later than `x`.
6. **The checks.** Each of two ranks gets 4 windows of 256 tokens. The targets are the inputs shifted by one. The two ranks share no windows (the empty set). Asking for step 7 again returns the same windows.

The last check is the resumability property. A restarted job that knows it had finished step 6 can ask for step 7 and carry on as if nothing had happened.

The D2L chapter shows what goes wrong otherwise. In its test, restarting with a fresh shuffle after a crash repeated 177 of the next 640 windows. The stateless cursor repeated none.

A real loader would not rebuild the permutation on every call, and would handle document boundaries. The logic is the same.

## PyTorch's DataLoader

PyTorch wraps this machinery in `DataLoader`. Key points from its [documentation](https://docs.pytorch.org/docs/2.16/data.html):

| Setting | What it does |
|---|---|
| Map-style dataset | Supports "give me item $i$". A sampler chooses the order |
| Iterable-style dataset | Yields a stream. Suited to data where random reads are expensive, such as remote storage |
| `num_workers` | Number of background processes preparing batches. The default, 0, loads in the main process |
| `prefetch_factor` | Batches each worker prepares in advance. Defaults to 2 when workers are used |
| `pin_memory=True` | Puts batches in page-locked memory, from which copies to the GPU are much faster |

Two traps the documentation warns about:

- **Duplicates.** With an iterable dataset, every worker gets its own copy of the dataset object. Unless each copy is told to read a different part, using `get_worker_info()`, every worker yields the same data.
- **Memory growth.** Large Python objects, such as a list of filenames, can end up duplicated in every worker. NumPy or Arrow arrays avoid this.

Pinned memory also permits `non_blocking=True` copies, which overlap the transfer with computation ([PyTorch CUDA notes](https://docs.pytorch.org/docs/stable/notes/cuda.html)). The same notes warn against overusing it when RAM is short.

## Streaming from remote storage

Datasets are often too large to copy to every machine. Streaming reads shards over the network as training proceeds.

- [Hugging Face streaming](https://huggingface.co/docs/datasets/stream) yields examples without downloading the dataset first. Its shuffle is approximate: shard order is shuffled, and examples are drawn at random from a buffer (1,000 by default) that is refilled as it empties.
- [WebDataset](https://github.com/webdataset/webdataset) stores samples in tar files so that reading is purely sequential. Its documentation claims this is 3 to 10 times faster than random access on local drives. It shuffles the same way: shards first, then a buffer.
- [MosaicML Streaming](https://docs.mosaicml.com/projects/streaming/en/stable/) is designed for multi-node training from cloud storage. It advertises the same sample order regardless of the number of GPUs or workers, and resumption in the middle of an epoch.

A buffer shuffle is weaker than a full permutation. Two samples that are far apart in the files can never end up next to each other. Resuming also costs something: the Hugging Face documentation notes that the contents of the shuffle buffer are lost on resume.

## Is data loading a bottleneck for LLMs?

Usually not, and this separates text from other fields.

[Mohan et al. (2020)](https://arxiv.org/pdf/2007.06775) name the problem a **data stall**: time the GPU spends waiting for data. A stall occurs when the GPU can consume data faster than storage can fetch it or the CPU can prepare it.

Their findings:

- Vision and audio models spent 10–70% of each epoch blocked on I/O in their tests, and up to 65% on preprocessing such as image decoding.
- The two language models tested showed no data stalls, because the text was preprocessed once before training and reused.
- They caution that this could change as GPUs get faster.

The numbers explain why. A token is 2 to 4 bytes and needs no decoding. The D2L chapter measured its loader at 1.7 ms per batch against a 379 ms training step: 0.4% of the step. A worked estimate (my arithmetic): a cluster consuming 10 million tokens per second reads 20 to 40 MB of token data per second, which a single solid-state drive can supply.

Where storage does get stressed in LLM training is elsewhere:

- **Checkpoints.** [Llama 3](https://arxiv.org/pdf/2407.21783) trained against a 240-petabyte storage system rated for 2 TB/s sustained throughput, and its stated storage challenge was bursty checkpoint writes. See [Checkpointing and fault tolerance](checkpointing-and-fault-tolerance.md).
- **Multimodal data.** Images, audio and video bring back decoding costs and large files.
- **Start-up.** Loading weights and opening many shards across thousands of processes.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Flat token files + memory map | Simplest and fastest; exact resumption | Data must be copied locally or to a shared file system |
| Streaming shards | No local copy; scales to any size | Approximate shuffle; resumption is harder |
| Packing | No compute wasted on padding | Documents are cut at window boundaries |
| More loader workers | More preparation throughput | More CPU and RAM; duplication traps |

## Common confusions

- **"The tokeniser runs during training."** For pretraining it runs once, beforehand. Training reads integers.
- **"Data loading is the usual bottleneck."** That is true of vision and audio. For pre-tokenised text it is typically a fraction of a per cent of the step.
- **"Shuffling a stream is the same as shuffling the dataset."** A buffer shuffle only mixes nearby samples.
- **"More workers always helps."** Past the point where the loader keeps ahead of the GPU, extra workers only add memory and risk.
- **"Resuming from a checkpoint restores the data position automatically."** Only if the loader's position is saved, or can be recomputed from the step number.

## Related concepts

- [Pretraining data pipeline](../../theory/03-training/pretraining-data-pipeline.md): how the text was collected and filtered.
- [Tokenisation](../../theory/01-foundations/tokenisation.md): how text became token IDs.
- [Language modelling objective](../../theory/01-foundations/language-modelling-objective.md): why targets are inputs shifted by one.
- [Data parallelism and FSDP](data-parallelism-and-fsdp.md): why each rank needs a different slice.
- [Checkpointing and fault tolerance](checkpointing-and-fault-tolerance.md): saving the loader's position, and the heavy storage load.

## Sources

- Dive into Deep Learning, [The Pretraining Data Path](https://d2l.smola.org/chapter_lm-pretraining/data-path.html)
- Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT)
- PyTorch documentation, [torch.utils.data](https://docs.pytorch.org/docs/2.16/data.html)
- PyTorch documentation, [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- Hugging Face, [Datasets and Arrow](https://huggingface.co/docs/datasets/about_arrow)
- Hugging Face, [Stream](https://huggingface.co/docs/datasets/stream)
- [WebDataset](https://github.com/webdataset/webdataset)
- MosaicML, [Streaming](https://docs.mosaicml.com/projects/streaming/en/stable/)
- Mohan et al. (2020), [Analyzing and Mitigating Data Stalls in DNN Training](https://arxiv.org/pdf/2007.06775)
- Meta (2024), [The Llama 3 Herd of Models](https://arxiv.org/pdf/2407.21783)
