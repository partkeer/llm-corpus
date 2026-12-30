# Model file formats and loading

## In one sentence

A model file is a long list of numbers plus a small index saying which numbers belong to which layer, and how that file is laid out decides whether a model starts in one second or one minute, whether opening it can run malicious code, and how much memory loading wastes.

## Why it matters

- **Start-up time is user-visible.** A service that scales from zero, or adds a copy during a traffic spike, makes someone wait while tens of gigabytes move from storage to the GPU.
- **Safety.** The oldest common format can run arbitrary code when a file is opened. Downloading a model should not be the same as running a stranger's program.
- **Memory.** A careless loader briefly holds two copies of the weights. For a 130 GB model that is the difference between fitting on a machine and not.
- **Portability.** One format bundles everything into a single file for laptops and phones. Another keeps weights separate from configuration for servers. Knowing which is which avoids conversion mistakes.

## What has to be stored

A trained model is three things:

| Part | What it is | Size for an 8B model |
|---|---|---|
| Weights | Named arrays of numbers (tensors) | About 16 GB at 16-bit |
| Configuration | Layer count, widths, attention settings | A few kilobytes |
| Tokeniser and chat template | Vocabulary, merge rules, prompt format | A few megabytes |

The weights dominate by a factor of thousands. So the format question is really: **how are a few hundred large arrays packed into bytes, and how does a program find each one?**

Every format answers with the same two pieces:

- An **index** (often called a header): for each tensor, its name, number type, shape, and where its bytes start and end.
- A **data region**: the raw numbers.

The differences are in how the index is written, what else is allowed in the file, and whether the data region can be used exactly as it sits on disk.

## Pickle: the format to move away from

PyTorch's original `torch.save` uses Python's **pickle** mechanism. Pickle does not store data as such. It stores a small program that, when run, rebuilds the Python objects.

- That makes it flexible: any Python object can be saved.
- It also makes it dangerous: the stored program can do anything, including running shell commands.

The [PyTorch serialisation notes](https://docs.pytorch.org/docs/stable/notes/serialization.html) (read December 2026) describe the current position:

- `torch.save` writes an uncompressed ZIP64 archive containing the pickled structure and the tensor data.
- Since version 2.6, `torch.load` defaults to `weights_only=True`, which restricts the unpickler to the functions needed to rebuild tensors.
- The notes say this "narrows the surface of remote code execution attacks" but does not guard against denial-of-service, and memory corruption "might still be possible".
- An `mmap` argument allows tensor storage to be loaded lazily.

So pickle files are safer than they were, but safety relies on an allow-list inside a general-purpose mechanism. The newer formats remove the mechanism altogether.

## safetensors: an index and a buffer

[safetensors](https://github.com/safetensors/safetensors/blob/main/README.md) (Hugging Face) is the default for server-side models. Its whole layout is:

| Bytes | Content |
|---|---|
| First 8 | A number $N$: the header length, as an unsigned 64-bit little-endian integer |
| Next $N$ | The header: a JSON text mapping each tensor name to its type, shape and byte range |
| The rest | One flat buffer holding every tensor's bytes |

A header entry looks like this:

```text
"layer0.attn.weight": {"dtype": "F16", "shape": [64, 64], "data_offsets": [128000, 136192]}
```

What this design buys, in the README's own terms:

- **Safe.** The file holds only JSON and numbers. Nothing in it is executed. The header is capped at 100 MB so that a hostile file cannot make a parser consume unbounded memory.
- **Zero-copy.** The bytes on disk are already in the layout the program wants, so reading need not use more memory than the file's size.
- **Lazy loading.** A program can read the header, then fetch only the tensors it needs.
- **Layout control.** Because the index is in one place at the front, finding one tensor does not require scanning the file.

The README is candid that "no format is really zero-copy in ML": the bytes still have to travel from disk to memory, and on a GPU "a copy is always required" because the GPU has no disk cache of its own.

Its example of lazy loading paying off: loading BLOOM onto 8 GPUs went "from 10mn with regular PyTorch weights down to 45s", because each GPU's process could pick out its own tensors instead of every process reading everything.

What safetensors deliberately leaves out:

- No model configuration, tokeniser, or chat template. Those live in separate JSON files beside it.
- No compression and no quantisation scheme of its own. It stores whatever number types it is given.

Large models are split across several files. The fastsafetensors experiments described below, for example, used files of 5 to 10 GB each.

## GGUF: everything in one file

[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) is the format of llama.cpp and the tools built on it (see [Serving engines compared](serving-engines-compared.md)). Its specification lists three goals:

- **Single-file deployment**: no external files needed for additional information.
- **Extensible**: new information can be added without breaking old readers.
- **`mmap` compatibility**: the file can be memory-mapped for fast loading.

The layout:

| Section | Content |
|---|---|
| Magic | The four bytes `GGUF` |
| Version | A format version number |
| Counts | Number of tensors, number of metadata entries |
| Metadata | Key-value pairs: architecture, context length, tokeniser, and more |
| Tensor index | For each tensor: name, shape, type, and offset into the data region |
| Padding | Zero bytes up to the next multiple of the alignment |
| Tensor data | The weights, each tensor starting on an aligned offset |

Three details are worth knowing.

**Metadata replaces side files.** Keys such as `general.architecture` (required) tell the loader which model family this is. The same key-value section carries the hyperparameters and tokeniser that a safetensors model keeps in separate JSON files. One download, one file, nothing to mismatch.

**Alignment.** The `general.alignment` key sets a global alignment that must be a multiple of 8, and every tensor's offset must be a multiple of it. Aligned data can be used in place by vectorised CPU code without first being copied to an aligned address (see [CPU inference](../01-compute-fundamentals/cpu-inference.md)).

**Quantised types are first-class.** The tensor type list includes block formats such as `Q4_0` and `Q5_0` alongside plain 16- and 32-bit floats. A GGUF file is usually already quantised; see the table of types in [Quantisation](../02-inference-optimisation/quantisation.md).

The specification also defines a file naming convention, so a name such as `Hermes-2-Pro-Llama-3-8B-v1.0-F16.gguf` can be read as base name, size, version and encoding. Split files carry a suffix such as `00003-of-00009`.

### Side by side

| | Pickle (`.pt`, `.bin`) | safetensors | GGUF |
|---|---|---|---|
| Index | Pickled Python structure | JSON at the front | Binary key-value and tensor table at the front |
| Can run code on load | Yes, unless restricted | No | No |
| Holds config and tokeniser | Can hold anything | No, separate files | Yes |
| Typical contents | Any Python object | Unquantised or framework-quantised weights | Quantised weights |
| Memory-mappable | Optional | Yes | Yes, by design |
| Typical user | Older checkpoints, training state | vLLM, TGI, Transformers | llama.cpp and tools built on it |

![Diagram: three files drawn as strips of bytes, read from the left. Pickle starts with a program and can run code. safetensors starts with the header length and a JSON header. GGUF starts with magic, version, counts, metadata, tensor index and padding. All three end with the same tensor data. An arrow joins one safetensors header entry to its bytes.](../../visuals/diagrams/hardware-engineering/05-serving-systems/file-layouts.svg)

Diagram: compare what comes before the weights (blue). Only pickle starts with something that is run. One entry of the safetensors header is followed to its bytes (yellow), counted from the start of the tensor data. Widths are not to scale, except the yellow slice within the tensor data. A PyTorch pickle file wraps all this in a ZIP archive, which is left out. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

Some engines add a further step: they compile the weights and the computation graph together into an engine-specific artefact (see [Graph compilation and operator fusion](../02-inference-optimisation/graph-compilation-and-operator-fusion.md)). That artefact is tied to one engine version and one kind of hardware, so it is a build product, not a distribution format.

## Memory mapping

**Memory mapping** (`mmap`) asks the operating system to make a file appear as a region of memory. Nothing is read at that moment. When the program first touches a part of the region, the operating system reads that part from disk into its **page cache** and makes it visible.

![Diagram: two processes each see all 42 pages of one file as a row of outlines. Three pages are filled in both rows, and arrows lead from them to the same three pages in the page cache in main memory. One arrow shows those pages being read from the file on disk. The rest of the file is not read.](../../visuals/diagrams/hardware-engineering/05-serving-systems/memory-mapping.svg)

Diagram: the file is the toy from the worked example at the end, cut into pages of 4 KB. Both processes need one tensor, 4.8% of the bytes, which lies in pages 31 to 33 (yellow, my arithmetic). Those pages are read once and kept once, and both processes use that copy. Left out: the small header, which is also read, and any pages read ahead. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

Why that suits model files:

- **Start is near-instant.** Mapping a 16 GB file does not read it. Reading happens as layers are first used.
- **No second copy.** The program uses the page cache directly instead of copying the file into its own memory.
- **Sharing.** Two processes mapping the same file share the same physical memory.
- **Warm restarts.** If the process exits and restarts, the pages are usually still cached, so the second start is fast.
- **Graceful pressure.** If memory runs short, the system can drop pages and re-read them later, since the file on disk is the backup.

The catch is that this only works if the bytes on disk are exactly what the program wants in memory. That is why both formats above store plain little-endian arrays at known, aligned offsets. The history of how llama.cpp reached this design is in [Swizzling](../03-gpu-kernels/swizzling.md), which covers the general idea of converting stored data into usable form.

### Where mapping stops helping

**On a GPU.** GPU memory is separate from host memory. Mapped pages must still be copied across. Mapping avoids one copy (file to process memory), not the transfer.

**First touch is slow.** Each first access to a page stalls while the disk is read. For a CPU model this shows up as a slow first response.

**Read-ahead is generic.** The fastsafetensors paper notes that with on-demand loading through `mmap`, "file prefetching relies on generic heuristics in Linux, which makes it challenging to achieve optimal performance with high-performance storage such as NVMe".

**Eviction looks like a hang.** Under memory pressure, pages get dropped and re-read, and token speed collapses without any error message.

## Cold start: where the seconds go

A **cold start** is the time from "start a new copy of the model" to "ready for the first request". It has more stages than moving bytes.

![Diagram: a timeline for starting Llama 3.2 3B in vLLM, with one row per step. Fetching the file is drawn as an untimed box. Then come framework bootstrap at 7.89 seconds, tokeniser at 0.29, model loading with 0.92 for the weights, torch.compile at 8.53, KV cache profiling at 1.52 and CUDA graph capture at 1.00. The model is ready at 20.32 seconds.](../../visuals/diagrams/hardware-engineering/05-serving-systems/cold-start-stages.svg)

Diagram: vLLM starting Llama 3.2 3B on one H100. The weights (yellow) take less than a twentieth of the 20.32 seconds. The times are in Figure 2 and section 2.2 of ["Breaking the Ice"](https://arxiv.org/html/2606.07362), and the sums per step are mine. The files were already in main memory and the compiled code was cached, so a first start takes longer. Stage 3 below explains each step. Source: [model_file_formats_and_loading_diagrams.py](../../visuals/src/hardware-engineering/05-serving-systems/model_file_formats_and_loading_diagrams.py).

### Stage 1: get the file to the machine

The [ServerlessLLM paper](https://arxiv.org/html/2401.14351v1) (Fu et al., 2024) gives the scale: downloading a 130 GB checkpoint such as LLaMA-2-70B from object storage "takes at least 26 seconds with a fast commodity network (5GB/s)". On an ordinary link it takes many minutes.

The usual answer is to keep copies near the GPUs: on local NVMe drives, or in host memory.

### Stage 2: storage to GPU memory

Even from a local drive, the same paper measured "loading OPT-30B into 4 GPUs takes 34 seconds using PyTorch, and LLaMA-2-70b into 8 GPUs takes 84 seconds."

The [fastsafetensors paper](https://arxiv.org/pdf/2505.23072) (Yoshimura et al., IBM, 2025) explains why the standard loader is slower than the hardware allows:

1. **Tensors are created one at a time.** Each is mapped into host memory, turned into a tensor object, then copied to the GPU. In a Python server that happens sequentially.
2. **Splitting happens on the CPU.** For multi-GPU serving, tensors are sliced in host memory and then copied in many small pieces.
3. **The page cache fills with the whole model.** The cache footprint matched the file sizes (328 GB for Bloom), with high operating-system CPU load to manage it.

The result: four NVMe drives capable of 28 GB/s in total were used at no more than 5 GB/s.

Their fix is to stop treating the file as a set of objects during transfer:

- Copy large contiguous blocks, each containing many tensors, straight to GPU memory.
- Only then create tensor objects that point into the block (using DLPack, a standard for sharing array memory between libraries).
- Optionally use GPUDirect Storage, which moves data from drive to GPU without passing through host memory.

They report loading 4.8 to 7.5 times faster than the standard safetensors loader on models from 7B to 176B parameters. They also found that GPUDirect Storage made things worse when drives and GPUs sat on different NUMA nodes.

Other loaders take the same direction:

| Loader | Idea | Reported result |
|---|---|---|
| [ServerlessLLM](https://arxiv.org/html/2401.14351v1) | A loading-optimised format read sequentially in chunks, plus a tensor index | 3.6 to 8.2 times faster than safetensors and PyTorch loaders |
| [Run:ai Model Streamer](https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer/) | Many threads read in parallel while others copy to the GPU; reads safetensors unchanged | 15 GB Llama 3 8B in 7.53 s from a fast cloud SSD, against 47 s for the default loader on the same drive |
| CoreWeave Tensorizer | Streams tensor by tensor from HTTP or object storage | Compared in the same NVIDIA post |

These figures are reported by each tool's developers, on their own hardware. The NVIDIA post's numbers come from 2025 software versions.

### Stage 3: everything that is not weights

Weights are often not the largest part. ["Breaking the Ice"](https://arxiv.org/html/2606.07362) (2026) breaks vLLM's start-up into six steps and finds the process "predominantly CPU-bound":

| Step | What happens |
|---|---|
| Framework bootstrap | Detect hardware, import Python libraries, read model info |
| Tokeniser initialisation | Load vocabulary; time grows with tokeniser file size |
| Model loading | Build the layer structure, then load weights |
| `torch.compile` | Compile the model's Python into optimised kernels |
| KV cache profiling | Work out how much memory is left for the cache |
| CUDA graph capture | Record the kernel sequence for replay |

For Llama 3.2 3B the total was 20.32 seconds. Weight loading was about 0.5 to 1 second for small models and nearly 5 seconds for a 16B model, with the files already in the operating system's cache.

So for small and mid-sized models on a warm machine, importing libraries and compiling take longer than loading weights. The NVIDIA post shows the same thing from the other side: a faster loader cut vLLM's total readiness time from about 66 to 35 seconds on one drive type, roughly half, not the six-fold improvement seen in loading alone.

### Reducing cold starts

| Technique | What it removes |
|---|---|
| Keep weights on local NVMe or in host memory | The download |
| Parallel or direct-to-GPU loaders | Most of the storage-to-GPU time |
| Cache compiled graphs between runs | Recompilation |
| Keep a warm pool of loaded replicas | The whole cold start, at the cost of idle GPUs |
| Schedule new copies where the weights already are | The download, through placement |
| Smaller files through quantisation | Bytes at every stage |

ServerlessLLM combines several of these: a scheduler that prefers servers already holding the checkpoint, and live migration of running requests so that a well-placed server can be freed. It reports 10 to 200 times lower latency than KServe and Ray Serve on a serverless workload. That comparison is against systems that download the model on each cold start.

The decision of when to start a new copy, and how many to keep warm, belongs to [Scheduling and service levels](scheduling-and-service-levels.md).

## A worked example

The code below is a toy. It writes a file in the safetensors layout by hand, reads one tensor back through a memory map, and then does the arithmetic for moving real model sizes at assumed speeds.

```python
# Toy example: write a safetensors-style file by hand, then read one tensor back lazily.
# The layout follows the published format; the "model" is three tiny arrays.
import json, mmap, os, struct, tempfile
import numpy as np

rng = np.random.default_rng(0)
tensors = {
    "embed.weight": rng.standard_normal((1000, 64)).astype(np.float16),
    "layer0.attn.weight": rng.standard_normal((64, 64)).astype(np.float16),
    "layer0.mlp.weight": rng.standard_normal((256, 64)).astype(np.float16),
}

# --- Write: 8-byte header length, JSON header, then one flat byte buffer ---
header, offset = {}, 0
for name, t in tensors.items():
    header[name] = {"dtype": "F16", "shape": list(t.shape),
                    "data_offsets": [offset, offset + t.nbytes]}
    offset += t.nbytes
header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
header_bytes += b" " * (-len(header_bytes) % 8)          # pad so the data starts 8-byte aligned

path = os.path.join(tempfile.mkdtemp(), "toy.safetensors")
with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))         # unsigned 64-bit, little-endian
    f.write(header_bytes)
    for t in tensors.values():
        f.write(t.tobytes())

# --- Read: parse only the header, then map the file and view one tensor ---
with open(path, "rb") as f:
    (n,) = struct.unpack("<Q", f.read(8))
    meta = json.loads(f.read(n))
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

data_start = 8 + n
file_size = os.path.getsize(path)
print(f"file size          : {file_size:,} bytes")
print(f"header             : {n} bytes of JSON ({100 * (8 + n) / file_size:.2f}% of the file)")
for name, info in meta.items():
    b, e = info["data_offsets"]
    print(f"  {name:<20} shape {str(info['shape']):<11} bytes {b:>6,} to {e:>7,}")

want = "layer0.attn.weight"
b, e = meta[want]["data_offsets"]
view = np.frombuffer(mm, dtype=np.float16, count=(e - b) // 2,
                     offset=data_start + b).reshape(meta[want]["shape"])
print(f"loaded '{want}' by touching {e - b:,} of {file_size:,} bytes "
      f"({100 * (e - b) / file_size:.1f}%)")
print("view owns its data :", view.flags["OWNDATA"], "(False means no copy was made)")
print("matches original   :", bool(np.array_equal(view, tensors[want])))

# --- Cold-start arithmetic: time to move the bytes at different speeds ---
print()
print(f"{'model':<26}{'size':>8}  " + "".join(f"{s:>12}" for s in
      ["1 Gbit/s", "SATA SSD", "NVMe SSD", "4x NVMe", "from RAM"]))
speeds_gb_s = [0.125, 0.5, 5.0, 28.0, 20.0]               # GB per second, assumed
for label, gb in [("8B at 16-bit", 16.1), ("8B at 4-bit", 4.9),
                  ("70B at 16-bit", 130.0), ("176B at 16-bit", 328.0)]:
    row = "".join(f"{gb / s:>10.1f} s" for s in speeds_gb_s)
    print(f"{label:<26}{gb:>5.1f} GB  {row}")
```

Output:

```text
file size          : 169,216 bytes
header             : 248 bytes of JSON (0.15% of the file)
  embed.weight         shape [1000, 64]  bytes      0 to 128,000
  layer0.attn.weight   shape [64, 64]    bytes 128,000 to 136,192
  layer0.mlp.weight    shape [256, 64]   bytes 136,192 to 168,960
loaded 'layer0.attn.weight' by touching 8,192 of 169,216 bytes (4.8%)
view owns its data : False (False means no copy was made)
matches original   : True

model                         size      1 Gbit/s    SATA SSD    NVMe SSD     4x NVMe    from RAM
8B at 16-bit               16.1 GB       128.8 s      32.2 s       3.2 s       0.6 s       0.8 s
8B at 4-bit                 4.9 GB        39.2 s       9.8 s       1.0 s       0.2 s       0.2 s
70B at 16-bit             130.0 GB      1040.0 s     260.0 s      26.0 s       4.6 s       6.5 s
176B at 16-bit            328.0 GB      2624.0 s     656.0 s      65.6 s      11.7 s      16.4 s
```

Walking through it:

1. **Three small arrays stand in for a model.** They are 16-bit floats, as most server-side weights are.
2. **The header is built first.** For each tensor it records the type, shape, and a start and end offset into the data buffer. Offsets simply accumulate.
3. **The header is padded with spaces.** The format permits trailing spaces, and padding to a multiple of 8 bytes keeps the data region aligned.
4. **Writing is three steps.** `struct.pack("<Q", ...)` writes the header length as an unsigned 64-bit little-endian integer, then the JSON, then each tensor's raw bytes.
5. **Reading parses only the header.** Eight bytes give $N$; the next $N$ bytes give the index. The header is 248 bytes, 0.15% of this file. In a real model it is a far smaller share.
6. **The file is mapped, not read.** `mmap.mmap` returns immediately. No tensor data has been touched yet.
7. **One tensor is viewed in place.** `np.frombuffer` builds an array over the mapped bytes at the right offset. `OWNDATA` is `False`, which confirms no copy was made, and the values match the original.
8. **Only 4.8% of the file was needed.** This is lazy loading: a process that needs one layer does not pay for the rest.
9. **The table shows why location matters more than format.** A 130 GB model takes 26 seconds at 5 GB/s, matching the ServerlessLLM figure, but over 17 minutes on a 1 Gbit/s link (my arithmetic). The 328 GB row uses the Bloom-176B size from the fastsafetensors paper. The speeds are assumptions, and real loaders reach only part of a drive's rated speed, as described above.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Pickle | Stores anything, including optimiser and training state | Unsafe unless restricted; no clean lazy loading |
| safetensors | Safe, simple, lazy, memory-mappable | Config and tokeniser are separate files that must match |
| GGUF | One self-describing file, quantised, built for `mmap` | Tied to the llama.cpp family; converting back loses precision if quantised |
| Memory mapping | Instant start, shared pages, no second copy | Slow first touch; silent slowdown under memory pressure; still needs a copy to reach a GPU |
| Direct-to-GPU loading | Uses the drive's full speed, little host memory | More complex; sensitive to machine topology |
| Warm pool | No cold start | Pays for idle GPUs |
| Scale to zero | Pays only for use | Every first request waits for a cold start |

## Common confusions

**"safetensors is faster because it is a better compression."** It does no compression. It is fast because the bytes need no conversion and the index is in one place.

**"Zero-copy means loading is free."** It means no extra copy in host memory. The bytes still travel from disk, and for GPU inference they are still copied to the GPU.

**"A GGUF file is a quantised model."** Usually, but not necessarily. GGUF is a container. It can hold 16-bit or 32-bit floats; the encoding is recorded per tensor.

**"Memory mapping loads the model into RAM."** It reserves address space. Memory is used only as pages are touched, and the operating system may give it back.

**"Cold start is mostly weight loading."** For very large models from remote storage, yes. For small models on a warm machine, library imports and compilation take longer.

**"`weights_only=True` makes pickle files safe."** It narrows the risk. The PyTorch notes list remaining limits, and a format with no executable content is the more robust answer.

## Related concepts

- [Swizzling](../03-gpu-kernels/swizzling.md): the general idea of making stored data usable in place, and the llama.cpp `mmap` story.
- [Quantisation](../02-inference-optimisation/quantisation.md): what the encodings inside a GGUF file mean.
- [CPU inference](../01-compute-fundamentals/cpu-inference.md): where memory-mapped weights are used directly.
- [Memory technology](../01-compute-fundamentals/memory-technology.md): the storage and memory tiers the bytes pass through.
- [Checkpointing and fault tolerance](../04-training-systems/checkpointing-and-fault-tolerance.md): the training-side view of saving and restoring.
- [Data loading and storage](../04-training-systems/data-loading-and-storage.md): memory mapping applied to training data.
- [Serving engines compared](serving-engines-compared.md): which engine reads which format.
- [Scheduling and service levels](scheduling-and-service-levels.md): autoscaling, where cold-start time sets how early to scale.
- [Multi-tenant serving](multi-tenant-serving.md): model swapping, which is repeated loading.
- [On-device inference](on-device-inference.md): single-file models on phones and laptops.

## Sources

- Hugging Face, [safetensors README and format description](https://github.com/safetensors/safetensors/blob/main/README.md) (read December 2026)
- ggml-org, [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) (read December 2026)
- PyTorch, [Serialization semantics](https://docs.pytorch.org/docs/stable/notes/serialization.html) (read December 2026)
- Yoshimura et al. (2025), [Speeding up Model Loading with fastsafetensors](https://arxiv.org/pdf/2505.23072)
- Fu et al. (2024), [ServerlessLLM: Locality-Enhanced Serverless Inference for Large Language Models](https://arxiv.org/html/2401.14351v1)
- Anonymous (2026), [Breaking the Ice: Analyzing Cold Start Latency in vLLM](https://arxiv.org/html/2606.07362)
- NVIDIA (2025), [Reducing Cold Start Latency for LLM Inference with NVIDIA Run:ai Model Streamer](https://developer.nvidia.com/blog/reducing-cold-start-latency-for-llm-inference-with-nvidia-runai-model-streamer/)
