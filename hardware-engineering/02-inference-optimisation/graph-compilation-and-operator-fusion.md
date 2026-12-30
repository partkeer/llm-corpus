# Graph compilation and operator fusion

## In one sentence

A graph compiler takes a model written as ordinary step-by-step code, sees the whole computation at once, and rewrites it into fewer, larger GPU kernels, mainly by fusing neighbouring operations so that intermediate results never travel to memory and back.

## Why it matters

- Model code is written for readability, one small operation at a time. Run literally, each operation is a separate trip through memory.
- In small-batch decoding the steps are so short that the gaps between kernels become a visible part of the latency.
- Compilers let one model definition run well on many chips, without hand-written kernels for each.
- Serving engines depend on it. vLLM enables `torch.compile` by default.

## Eager execution and its cost

PyTorch normally runs in **eager** mode: each line executes immediately, as its own kernel.

Take a GELU-style activation, written out:

```text
y = h * (torch.tanh(h + c * h**3) + 1)
```

Run eagerly, this is about seven kernels. Each one reads a whole tensor from GPU memory, does one cheap thing to every number, and writes a whole tensor back.

Three costs follow.

| Cost | Why |
|---|---|
| Memory traffic | These operations are memory-bound. Seven kernels means seven round trips for one result |
| Launch overhead | Every kernel has a fixed start-up cost, independent of its size |
| Lost context | Each operation is chosen and tuned alone, with no knowledge of its neighbours |

See [the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md) for why the first matters.

## What a compiler does

Four stages, in every system.

1. **Capture.** Obtain the whole computation as a graph: nodes are operations, edges are tensors.
2. **Optimise the graph.** Rewrite it into an equivalent, cheaper graph.
3. **Lower.** Turn each node of the new graph into machine code, by generating a kernel or picking one from a library.
4. **Run.** Execute the result, and reuse it for later calls.

### Graph-level optimisations

| Pass | What it does |
|---|---|
| Constant folding | Computes anything that depends only on constants once, at compile time |
| Dead-code elimination | Removes results nothing uses |
| Common subexpression elimination | Computes a repeated expression once |
| Operator fusion | Merges neighbouring operations into one kernel |
| Layout and memory planning | Chooses data layouts and reuses buffers |
| Kernel selection | Picks the fastest implementation for each operation on the target chip |

## Fusion in detail

Fusion is the pass that matters most for transformers.

### Elementwise chains

A run of operations that each act on one number at a time can become a single loop: read the input once, do all the arithmetic in registers, write the output once. The seven kernels above become one.

![Animation: a chain of three elementwise operations run as three kernels with six trips to memory, then as one fused kernel with two](../../visuals/gifs/hardware-engineering/02-inference-optimisation/operator-fusion-trips.gif)

Animation: a shorter chain than the seven-kernel activation, $y = \tanh(c \times h + 1)$. Run eagerly, each of the three operations reads a whole tensor from GPU memory and writes one back: six trips, and two temporaries stored in memory. Fused, the tensor is read once, all three operations happen in registers, and the result is written once: two trips and no temporaries. Source: [graph_compilation_and_operator_fusion.py](../../visuals/src/hardware-engineering/02-inference-optimisation/graph_compilation_and_operator_fusion.py).

### Prologues and epilogues

The large kernels, matrix multiply and attention, usually come from tuned libraries, and compilers leave them alone. But small operations around them can be folded in:

- A **prologue** transforms tiles of the input as the kernel loads them, for example normalising queries and keys inside the attention kernel.
- An **epilogue** transforms the result before it is written, for example adding the residual.

This description follows [Wang et al. (2026)](https://arxiv.org/html/2612.21258v1), who note that even after compilation the memory-bound operations between the big kernels take a large share of run time.

### In a serving engine

vLLM adds its own fusion passes on top of the compiler. Its developers report up to 8% more throughput from fusing an activation with quantisation, and up to 15% from fusing a cross-GPU reduction with the normalisation that follows it ([Govedič et al., 2025](https://developers.redhat.com/articles/2025/09/03/vllm-torchcompile-efficient-llm-inference-pytorch)).

## Launch overhead and CUDA graphs

A decode step for one sequence is dozens of very short kernels. The fixed cost of starting each begins to count.

- A 2026 study measures about 80 kernel boundaries in one decode step, with start-up gaps totalling 50 to 100 microseconds ([Qiang et al., 2026](https://arxiv.org/html/2611.00495v1)).
- That is small beside a multi-millisecond step, and significant for small fast models.

Two remedies:

- **Fewer kernels**, by fusion.
- **CUDA graphs.** Record a fixed sequence of kernel launches once, then replay the whole sequence with one call. The Red Hat article notes the conditions: only GPU operations, and inputs at fixed memory addresses.

![Diagram: The same stretch of work on three time lines. As separate kernels there are 13 waits for a launch, one before every kernel. After fusion each run of small kernels has become one, and 8 waits are left. Replayed as a CUDA graph, the original 13 kernels follow one another after a single launch, with only a thin gap between them.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/launch-gaps.svg)

Diagram: the two remedies, applied to the same made-up stretch of 13 kernels. The dark blocks are small operations such as additions. Yellow is time the GPU spends waiting for the CPU to launch a kernel, drawn far too long. Fusion removes some of the waits, and a recorded graph all but one. The thin gaps stay, because the GPU itself needs about a microsecond to start a kernel. The study above measured those: [its step already ran as a CUDA graph](https://arxiv.org/html/2611.00495v1). Source: [graph_compilation_and_operator_fusion_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/graph_compilation_and_operator_fusion_diagrams.py).

vLLM combines both. It compiles the model in pieces, split at the attention operation, and records a CUDA graph for each piece between attention calls ([vLLM documentation](https://docs.vllm.ai/en/stable/design/torch_compile/), read December 2026).

## Capture: the hard part in Python

The compiler must first obtain the graph from a program written in a general-purpose language.

| Method | How | Limitation |
|---|---|---|
| Tracing | Run the function once with placeholder inputs and record what happens | Records one path. Branches on data values are lost or forbidden |
| Bytecode capture | Intercept Python as it runs and extract the tensor operations | Complex; falls back when it meets code it cannot handle |
| Export | Save the model to a fixed graph format beforehand | The exported graph must cover everything needed |

### Guards and recompilation

A captured graph is valid only under the conditions it was captured with, such as tensor shapes and types. PyTorch's compiler records these conditions as **guards** and checks them on each call. If a guard fails, it captures and compiles again.

### Graph breaks

When PyTorch's capture meets something it cannot put in a graph, it ends the graph there, runs that code in ordinary Python, and starts a new graph after it. The model still works. It is split into smaller compiled pieces with less to optimise in each.

![Diagram: six operations form one compiled graph. With a print line after the second of them, there are two compiled graphs with ordinary Python between them.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/graph-break.svg)

Diagram: the same six operations, compiled in one piece and in two. The compiler cannot capture the call to `print` (yellow), so it runs in ordinary Python between two smaller graphs. The add before it and the gelu after it can no longer be fused, because no compiled graph holds both. The operations are made up; printing is one of the [common causes PyTorch lists](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_troubleshooting.html). Source: [graph_compilation_and_operator_fusion_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/graph_compilation_and_operator_fusion_diagrams.py).

### Changing shapes

Text has variable length, and a compiler that specialises on exact shapes would recompile constantly. Each system has an answer:

- vLLM arranges for the only varying size to be the number of tokens in the pass, compiles before serving any request, and never compiles during serving.
- MLX offers a `shapeless` option so that new shapes do not trigger recompilation, with the warning that code depending on a shape may then misbehave.
- JAX specialises a compiled function on the shapes it was traced with, and forbids Python branches on the values of traced inputs.

## The systems

| System | Capture | Lowering | Notes |
|---|---|---|---|
| `torch.compile` | Bytecode capture (TorchDynamo) | TorchInductor generates Triton code for GPUs and C++ for CPUs | Falls back to Python where needed |
| XLA | Graphs from JAX, TensorFlow or PyTorch in the StableHLO format | Generates native code through LLVM, or matches patterns to library calls | The compiler behind JAX and Google's TPUs |
| TensorRT | An exported model | Selects the fastest kernel per layer on the exact target GPU | Output is an "engine" file |
| ONNX Runtime | An exported ONNX model | Kernels from the chosen execution provider | Named optimisation levels |
| MLX | `mx.compile` around a function | Generated code for Apple silicon | Explicit and opt-in |
| TVM | An imported model | Generated code tuned by a learned cost model | Aimed at portability across hardware |

Some specifics from the documentation, all read December 2026 unless dated:

- **`torch.compile`.** Its authors reported geometric-mean speed-ups of 2.27 times for inference and 1.41 times for training across more than 180 models on an A100 ([PyTorch, 2024](https://pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/)). Mechanics are in the [Dynamo overview](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamo_overview.html).
- **XLA.** Runs target-independent passes, including common subexpression elimination and fusion, then hands over to a backend for target-specific ones ([XLA architecture](https://openxla.org/xla/architecture)).
- **TensorRT.** The builder times candidate kernels on the target GPU and keeps the fastest. An engine is by default only guaranteed to work with the same operating system, CPU architecture, GPU model and TensorRT version it was built with ([NVIDIA](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html)).
- **ONNX Runtime.** "Basic" covers constant folding and removal of redundant nodes. "Extended" adds fusions specific to transformers, including GELU, layer normalisation and attention. The optimised graph can be saved so that start-up skips the work ([ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)).
- **MLX.** The first call is slow because it compiles. Later calls reuse the result. The documentation's example is a GELU that runs five times faster compiled ([MLX](https://ml-explore.github.io/mlx/build/html/usage/compile.html)).
- **TVM.** An early and influential design that separated graph-level from operator-level optimisation ([Chen et al., 2018](https://arxiv.org/abs/1802.04799)).

## How much it helps LLM inference

Less than the headline figures for general models suggest, for a simple reason: an LLM's time is dominated by a few large kernels that are already hand-tuned.

- Matrix multiplies and attention come from libraries. A compiler does not improve them.
- The gains come from everything between them: normalisation, activations, residual additions, position encodings, sampling.
- So the benefit is largest where those pieces are a large share: small models, small batches, and CPU or laptop inference.

Compilation also serves as the vehicle for other optimisations, as in vLLM, where it provides the place to insert custom passes and to manage CUDA graphs.

## A toy compiler

```python
# A toy graph compiler. Each node is (name, operation, inputs).
# The graph is a linear layer, a GELU-style activation written out step by step, and a second layer.
N_BYTES = 64 * 4096 * 2                          # one activation tensor: 64 tokens x 4,096 values x 2 bytes

graph = [
    ("x",     "input",    []),
    ("w",     "weight",   []),
    ("two",   "const",    []),
    ("eps",   "const",    []),
    ("one",   "const",    []),
    ("scale", "mul",      ["two", "eps"]),       # depends only on constants
    ("h",     "matmul",   ["x", "w"]),
    ("h2",    "mul",      ["h", "h"]),
    ("h3",    "mul",      ["h2", "h"]),
    ("s",     "mul",      ["h3", "scale"]),
    ("t",     "add",      ["h", "s"]),
    ("u",     "tanh",     ["t"]),
    ("v",     "add",      ["u", "one"]),
    ("y",     "mul",      ["h", "v"]),
    ("dbg",   "tanh",     ["h2"]),               # computed but never used
    ("out",   "matmul",   ["y", "w"]),
]
OUTPUT = "out"
ELEMENTWISE = {"mul", "add", "tanh"}
LEAVES = {"input", "weight", "const"}

def cost(g, label):
    kernels = [n for n in g if n[1] not in LEAVES]
    writes = len(kernels)                        # every kernel writes one full tensor to memory
    reads = sum(sum(1 for i in n[2] if op_of[i] not in ("const", "weight")) for n in kernels)
    print(f"{label:<26} kernels {len(kernels):>2}   activation reads {reads:>2}   writes {writes:>2}   "
          f"MB moved {(reads + writes) * N_BYTES / 1e6:>5.1f}")

op_of = {n[0]: n[1] for n in graph}
cost(graph, "as written")

# Pass 1: dead-code elimination. Keep only nodes the output depends on.
needed, stack = set(), [OUTPUT]
by_name = {n[0]: n for n in graph}
while stack:
    name = stack.pop()
    if name not in needed:
        needed.add(name)
        stack.extend(by_name[name][2])
graph = [n for n in graph if n[0] in needed]
cost(graph, "after dead-code removal")

# Pass 2: constant folding. A node whose inputs are all constants becomes a constant.
graph = [(n[0], "const", []) if n[1] in ELEMENTWISE and all(op_of[i] == "const" for i in n[2]) else n
         for n in graph]
op_of = {n[0]: n[1] for n in graph}
cost(graph, "after constant folding")

# Pass 3: fusion. Merge each run of elementwise nodes into one kernel that reads the
# tensors coming from outside the run and writes only the run's final result.
fused, run = [], []
def flush():
    if run:
        inside = {n[0] for n in run}
        outside = sorted({i for n in run for i in n[2] if i not in inside})
        fused.append((run[-1][0], "fused[" + "+".join(n[1] for n in run) + "]", outside))
        run.clear()
for n in graph:
    if n[1] in ELEMENTWISE:
        run.append(n)
    elif n[1] in LEAVES:
        fused.append(n)                          # constants and inputs do not interrupt a run
    else:
        flush()
        fused.append(n)
flush()
op_of = {n[0]: n[1] for n in fused}
cost(fused, "after fusion")
print()
for n in fused:
    if n[1] not in LEAVES:
        print(f"  {n[0]:<4} = {n[1]}({', '.join(n[2])})")
```

Output:

```text
as written                 kernels 11   activation reads 15   writes 11   MB moved  13.6
after dead-code removal    kernels 10   activation reads 14   writes 10   MB moved  12.6
after constant folding     kernels  9   activation reads 13   writes  9   MB moved  11.5
after fusion               kernels  3   activation reads  3   writes  3   MB moved   3.1

  h    = matmul(x, w)
  y    = fused[mul+mul+mul+add+tanh+add+mul](h, one, scale)
  out  = matmul(y, w)
```

Walking through it:

1. `graph` lists the computation in order: a matrix multiply, the activation spelled out as seven small steps, and a second matrix multiply. There is also a debugging value that nothing uses, and a constant computed from two other constants.
2. `cost` counts kernels, and how many times a full activation tensor is read or written. Each tensor here is about half a megabyte.
3. As written: 11 kernels, moving 13.6 MB.
4. **Dead-code elimination** walks backwards from the output and keeps only what it depends on. The debugging value goes.
5. **Constant folding** turns `scale`, which depends only on constants, into a constant itself.
6. **Fusion** gathers the run of elementwise steps into one kernel. It records which tensors the run needs from outside: just `h` and two constants.
7. After fusion: 3 kernels, moving 3.1 MB. The work is the same. The trips to memory have fallen by more than three quarters.
8. The final listing is the compiled program: multiply, one fused activation, multiply.

A real compiler works on a far richer graph and must also generate the fused kernel's code. The passes are the same in outline.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Compiling at all | Fewer kernels, less memory traffic | Compile time at start-up; harder debugging |
| Specialising on exact shapes | Best kernels for each shape | Recompilation when shapes change |
| Ahead-of-time engines | Fast start, maximum tuning | Tied to one chip and software version |
| Just-in-time compilation | Flexible; adapts to what is run | First call is slow |
| Aggressive fusion | Fewer passes through memory | Large fused kernels are harder to tune and reuse |
| CUDA graphs | Near-zero launch overhead | Fixed sequence; static memory addresses |

## Common confusions

- **"Compiling a model changes its results."** The rewrites preserve the computation, up to small floating-point differences from reordering.
- **"A compiler makes the matrix multiplies faster."** Those come from tuned libraries. It speeds up what lies between them.
- **"`torch.compile` is one compiler."** It is a capture stage plus interchangeable backends.
- **"A graph break is an error."** The model runs correctly, in smaller compiled pieces.
- **"Fusion and FlashAttention are different ideas."** FlashAttention is a hand-written fusion of the whole attention computation. See [FlashAttention](flash-attention.md).
- **"An engine built on one GPU runs on another."** By default it is tied to the GPU model and software version.
- **"Compilation speeds up every model by 2 times."** The published averages are over many model types. LLM decoding gains less.

## Related concepts

- [GPU architecture and the roofline model](../01-compute-fundamentals/gpu-architecture-and-roofline.md): why small operations are memory-bound.
- [FlashAttention](flash-attention.md): fusion by hand, for attention.
- [Inference arithmetic](inference-arithmetic.md): the ceiling these optimisations approach.
- [Kernel languages](../03-gpu-kernels/kernel-languages.md): Triton and the languages compilers generate.
- [CUDA execution model](../03-gpu-kernels/cuda-execution-model.md): what launching a kernel involves.
- [Serving engines compared](../05-serving-systems/serving-engines-compared.md): which engines compile, and how.
- [Other accelerators](../01-compute-fundamentals/other-accelerators.md): chips that rely on compilers for portability.
- [Normalisation and residuals](../../theory/02-architecture/normalisation-and-residuals.md): the small operations that get fused.

## Sources

- Ansel et al. (2024), [PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation](https://pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/)
- PyTorch, [Dynamo overview](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamo_overview.html) (read December 2026)
- vLLM, [torch.compile integration](https://docs.vllm.ai/en/stable/design/torch_compile/) (read December 2026)
- Govedič et al., Red Hat (2025), [vLLM with torch.compile: Efficient LLM inference on PyTorch](https://developers.redhat.com/articles/2025/09/03/vllm-torchcompile-efficient-llm-inference-pytorch)
- OpenXLA, [XLA architecture](https://openxla.org/xla/architecture) (read December 2026)
- NVIDIA, [How TensorRT Works](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html) (read December 2026)
- ONNX Runtime, [Graph Optimizations in ONNX Runtime](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) (read December 2026)
- MLX, [Compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html) (read December 2026)
- JAX, [Just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html) (read December 2026)
- Chen et al. (2018), [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://arxiv.org/abs/1802.04799)
- Qiang et al. (2026), [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1)
- Wang et al. (2026), [KernelFuser: Automating Kernel Fusion with LLM Agents](https://arxiv.org/html/2612.21258v1)
