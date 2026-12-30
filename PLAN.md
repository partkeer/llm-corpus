# LLM Knowledge Corpus: Plan

Last updated: 29 December 2026

This file is the roadmap for the corpus. It lists every concept the corpus intends to cover, where it lives, and whether it has been written yet.

## Goal

Build a detailed understanding of large language models (LLMs) from two angles:

- **Theory**: what the model computes and why (tokens, attention, training, decoding, behaviour).
- **Hardware engineering**: how that computation runs fast on real machines (GPUs, memory, caching, kernels, serving).

## Principles

- One concept per file, explained in plain language first and in maths second.
- Every claim that comes from a paper or documentation page links to it.
- Numbers are worked through step by step, so they can be checked by hand.
- Each file ends with links to related concepts, so the corpus can be read as a graph, not only as a list.

## Folder structure

```
README.md                         How to use the corpus
PLAN.md                           This roadmap
GLOSSARY.md                       Short definitions of recurring terms
theory/
  01-foundations/                 Text to tokens, the prediction objective
  02-architecture/                The transformer and its parts
  03-training/                    How models are trained and adapted
  04-generation/                  Turning probabilities into text
  05-capabilities/                In-context learning, RAG, tools, agents
  06-interpretability/            Looking inside the model
  07-evaluation/                  Measuring quality
  08-safety/                      Robustness and misuse
hardware-engineering/
  01-compute-fundamentals/        GPUs, memory, number formats, rooflines
  02-inference-optimisation/      Caching, batching, quantisation, fast attention
  03-gpu-kernels/                 Low-level GPU programming ideas
  04-training-systems/            Parallelism and memory at training time
  05-serving-systems/             Engines, scheduling, deployment
  06-hardware-landscape/          Chips, memory and networking generations
visuals/
  PLAN-hardware.md                Hardware-engineering animations (H1 to H34), and the notes they belong to
  PLAN-theory.md                  Theory animations (T1 to T38), and the notes they belong to
  PLAN-diagrams.md                Diagrams for both tracks (DT1 to DT106, DH1 to DH102), and the notes they belong to
  common/                         Shared colours, style and drawing helpers
  src/                            Source for the animations (Manim) and diagrams (Matplotlib), mirroring the folders above
  gifs/                           Rendered looping GIFs, mirroring the folders above
  diagrams/                       Drawn diagrams as SVG files, mirroring the folders above
```

Folders are created when their first file is written.

## Concept file template

Each concept file follows the same shape:

1. **In one sentence**: the idea with no jargon.
2. **Why it matters**: the problem it solves.
3. **How it works**: numbered steps, with a small worked example.
4. **Variants and trade-offs**: usually a table.
5. **Common confusions**: things that are easy to get wrong.
6. **Related concepts**: links to other files.
7. **Sources**: papers and documentation with URLs.

## Status key

- **Done**: written and sourced.
- **Partial**: introduced inside another file; a dedicated file is still planned.
- **Planned**: not yet written.

---

## Theory track

### 01 Foundations

| Concept | What it covers | Status |
|---|---|---|
| [Tokenisation](theory/01-foundations/tokenisation.md) | Words vs characters vs subwords, BPE, WordPiece, Unigram, SentencePiece, byte-level BPE | Done |
| [Language modelling objective](theory/01-foundations/language-modelling-objective.md) | Next-token prediction, cross-entropy loss, perplexity, teacher forcing | Done |
| [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) | Token embedding table, output projection, weight tying, softmax bottleneck, the "logit lens" view | Done |
| [Probability essentials](theory/01-foundations/probability-essentials.md) | Softmax, log-probabilities, entropy, cross-entropy, KL divergence, likelihood, calibration | Done |
| [Before transformers](theory/01-foundations/before-transformers.md) | n-grams, RNNs and LSTMs, seq2seq with attention, why recurrence was replaced | Done |

### 02 Architecture

| Concept | What it covers | Status |
|---|---|---|
| [Transformer overview](theory/02-architecture/transformer-overview.md) | End-to-end data flow, tensor shapes, parameter and FLOP counting | Done |
| [Self-attention](theory/02-architecture/self-attention.md) | Queries, keys, values, causal mask, multi-head, GQA and MQA | Done |
| [Positional encoding](theory/02-architecture/positional-encoding.md) | Sinusoidal, learned, RoPE, ALiBi | Done |
| [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md) | Residual stream, LayerNorm, RMSNorm, pre-norm vs post-norm | Done |
| [Feed-forward layers and activations](theory/02-architecture/feed-forward-and-activations.md) | MLP block, ReLU, GELU, SwiGLU | Done |
| [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) | BERT vs GPT vs T5, masked vs causal objectives, cross-attention | Done |
| [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md) | Sliding window, sparse and linear attention, multi-head latent attention | Done |
| [Mixture of experts (MoE)](theory/02-architecture/mixture-of-experts.md) | Routers, top-k experts, load balancing, active vs total parameters | Done |
| [Context window behaviour](theory/02-architecture/context-window-behaviour.md) | Limits, "lost in the middle", length extrapolation | Done |
| [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md) | State-space models (Mamba), linear attention, hybrids, diffusion language models | Done |
| [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) | Vision encoders, projectors, audio tokens, native multimodal models | Done |
| [Model anatomy case studies](theory/02-architecture/model-anatomy-case-studies.md) | GPT-2, Llama 3, Qwen, DeepSeek, Gemma: what each changed and why; counting parameters from a config | Done |

### 03 Training

| Concept | What it covers | Status |
|---|---|---|
| [Pretraining data pipeline](theory/03-training/pretraining-data-pipeline.md) | Crawling, filtering, deduplication, data mixing | Done |
| [Backpropagation through a transformer](theory/03-training/backpropagation.md) | Gradients, computational graph, where memory goes | Done |
| [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) | Adam, AdamW, warm-up, cosine decay, gradient clipping, weight decay | Done |
| [Initialisation and stability](theory/03-training/initialisation-and-stability.md) | Weight init, loss spikes, divergence, normalisation interactions | Done |
| [Scaling laws](theory/03-training/scaling-laws.md) | Kaplan and Chinchilla laws, compute-optimal training | Done |
| [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md) | Full fine-tuning, LoRA, QLoRA, adapters, prefix tuning | Done |
| [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md) | Special tokens, system prompts, supervised fine-tuning data | Done |
| [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) | RLHF, DPO, reward models | Done |
| [Reinforcement learning for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md) | Verifiable rewards, policy-gradient methods used on LLMs | Done |
| [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md) | Teacher-student training, soft targets, self-generated data | Done |
| [Catastrophic forgetting and continual learning](theory/03-training/catastrophic-forgetting.md) | Why fine-tuning erodes skills, mitigation | Done |
| [Embedding-model training](theory/03-training/embedding-model-training.md) | Contrastive objectives, hard negatives, Matryoshka embeddings | Done |

### 04 Generation

| Concept | What it covers | Status |
|---|---|---|
| [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) | Greedy, beam search, temperature, top-k, top-p, min-p | Done |
| [The autoregressive generation loop](theory/04-generation/autoregressive-generation-loop.md) | Prompt, logits, sample, append; stop conditions | Done |
| [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) | Grammars, JSON schema, logit masking | Done |
| [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) | Chain of thought, self-consistency, thinking tokens, search | Done |
| [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md) | What probabilities mean, calibration, confidence estimation, semantic entropy | Done |

### 05 Capabilities

| Concept | What it covers | Status |
|---|---|---|
| [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) | Few-shot learning, prompt structure, why it works | Done |
| [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) | Chunking, embeddings, vector search, reranking, grounding | Done |
| [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) | Tool schemas, agent loops, Model Context Protocol | Done |
| [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md) | Clearing, compaction, sub-agents, caching interaction, long-term memory | Done |
| [Hallucination](theory/05-capabilities/hallucination.md) | Causes, internal mechanism, measurement, detection, mitigation | Done |
| [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md) | Agent loop, tools, edit formats, repository context, verification, benchmarks | Done |

### 06 Interpretability

| Concept | What it covers | Status |
|---|---|---|
| [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) | The transformer as reads and writes to a shared stream, QK and OV circuits, direct logit attribution | Done |
| [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) | Features vs neurons, dictionary learning, transcoders | Done |
| [Attention head roles](theory/06-interpretability/attention-head-roles.md) | Induction heads, copy heads, name movers, and how far the labels can be trusted | Done |
| [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) | Linear probes, activation patching, steering vectors | Done |
| [Attribution graphs](theory/06-interpretability/attribution-graphs.md) | Tracing a single answer through the model | Done |

### 07 Evaluation

| Concept | What it covers | Status |
|---|---|---|
| [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) | Perplexity, bits per byte, prediction as compression | Done |
| [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) | Contamination, saturation, error bars, benchmark design | Done |
| [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) | Arenas, LLM-as-judge, rubric design, validating a judge | Done |
| [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) | Faithfulness, task success, reliability, cost and latency | Done |

### 08 Safety

| Concept | What it covers | Status |
|---|---|---|
| [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) | Attack types, defences, agent-specific risks, adaptive attacks | Done |
| [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) | Training-data extraction, membership inference, differential privacy, unlearning | Done |
| [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) | Sycophancy, specification gaming, deception, refusal behaviour | Done |
| [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) | Statistical watermarks, detection limits, post-hoc detectors, content credentials | Done |

---

## Hardware engineering track

### 01 Compute fundamentals

| Concept | What it covers | Status |
|---|---|---|
| [GPU architecture and the roofline model](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) | SMs, tensor cores, memory hierarchy, compute-bound vs memory-bound | Done |
| [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) | Bit layouts of fp32, fp16, bf16, fp8, fp4 and int8; range vs precision; block scaling | Done |
| [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) | GEMM, tensor cores, BLAS libraries, why matmul dominates | Done |
| [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) | HBM, GDDR, SRAM, CXL, high-bandwidth flash | Done |
| [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) | TPUs, wafer-scale and SRAM-based chips, Apple Silicon, NPUs | Done |
| [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) | PCIe, NVLink, InfiniBand, RDMA over Ethernet, GPUDirect, copper vs optics | Done |
| [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) | SIMD (AVX-512, NEON), cache blocking, threading | Done |
| [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) | Power density, cooling, cost per token | Done |

### 02 Inference optimisation

| Concept | What it covers | Status |
|---|---|---|
| [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md) | What is cached, memory cost, prefill vs decode, prompt caching | Done |
| [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) | Static, dynamic and continuous batching; paged KV memory | Done |
| [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md) | Tiled exact attention, online softmax, versions 1 to 3 | Done |
| [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) | Affine quantisation, PTQ vs QAT, GPTQ, AWQ, LLM.int8, NF4, GGUF types | Done |
| [Inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md) | FLOPs and bytes per token, time to first token, tokens per second | Done |
| [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) | Block hashing, eviction, API pricing, cache-friendly prompt design | Done |
| [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) | Quantised caches, token eviction, latent attention, offload to CPU, SSD and remote stores | Done |
| [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) | Draft-and-verify, acceptance rule, where drafts come from, multi-token prediction | Done |
| [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) | Unstructured vs structured pruning, when sparsity pays off | Done |
| [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) | torch.compile, TensorRT, XLA, MLX | Done |
| [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) | Small-model-first, early exit, layer skipping | Done |
| [Cost of constrained decoding](hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) | Grammar masks, token-level automata | Done |

### 03 GPU kernels

| Concept | What it covers | Status |
|---|---|---|
| [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) | Shared-memory swizzle, threadblock swizzle, pointer swizzling | Done |
| [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) | Threads, warps, blocks, grids, divergence, coalescing, occupancy | Done |
| [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) | Threadblock, warp and thread tiles; register reuse | Done |
| [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) | Access patterns that waste or use bandwidth well | Done |
| [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) | MMA, WGMMA, ldmatrix, fragment layouts | Done |
| [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) | cp.async, TMA, software pipelining, warp specialisation, barriers | Done |
| [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) | Triton, CUTLASS and CuTe, CuTe DSL, CUDA Tile, TVM | Done |
| [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) | FlashAttention internals, FlashInfer, paged-KV kernels | Done |
| [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) | Nsight, PyTorch profiler, model FLOPs utilisation | Done |

### 04 Training systems

| Concept | What it covers | Status |
|---|---|---|
| [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md) | Weights, gradients, optimiser state, activations, the caching allocator | Done |
| [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) | Autocast, loss scaling, bf16, FP8 training | Done |
| [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) | Trading compute for memory | Done |
| [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) | DDP, ZeRO stages, fully sharded data parallel | Done |
| [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) | Sharding a single model across devices | Done |
| [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) | All-reduce, all-gather, all-to-all, ring algorithm, NCCL | Done |
| [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md) | Tokenised shards, memory mapping, streaming, throughput limits | Done |
| [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) | Failure rates, checkpoint interval, asynchronous checkpoints, restart cost | Done |

### 05 Serving systems

| Concept | What it covers | Status |
|---|---|---|
| [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) | vLLM, TGI, TensorRT-LLM, SGLang, llama.cpp, MLX; TTFT, TPOT, goodput | Done |
| [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) | safetensors, GGUF, memory mapping, cold start | Done |
| [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) | Queues, priorities, time-to-first-token targets, autoscaling | Done |
| [Multi-GPU inference](hardware-engineering/05-serving-systems/multi-gpu-inference.md) | Tensor parallel serving, communication cost | Done |
| [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) | Separate fleets, KV transfer, hardware matching, when it hurts | Done |
| [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) | LoRA multiplexing, model swapping | Done |
| [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) | Cost per million tokens, utilisation, batch vs interactive | Done |
| [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) | Phones, laptops, memory limits, NPUs | Done |

### 06 Hardware landscape

These files will be dated, because they go stale quickly.

| Concept | What it covers | Status |
|---|---|---|
| [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) | Ampere, Hopper, Blackwell and later; what each added | Done |
| [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) | HBM generations and alternatives | Done |
| [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) | SRAM-heavy and wafer-scale designs, trade-offs | Done |
| [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) | Scale-up vs scale-out fabrics, fat trees, ECMP, rack-scale systems (as of December 2026) | Done |

---

## Suggested reading order

For a first pass through what is already written.

How the model works:

1. [Tokenisation](theory/01-foundations/tokenisation.md)
2. [Probability essentials](theory/01-foundations/probability-essentials.md)
3. [Language modelling objective](theory/01-foundations/language-modelling-objective.md)
4. [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md)
5. [Before transformers](theory/01-foundations/before-transformers.md)
6. [Transformer overview](theory/02-architecture/transformer-overview.md)
7. [Self-attention](theory/02-architecture/self-attention.md)
8. [Positional encoding](theory/02-architecture/positional-encoding.md)
9. [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md)
10. [Feed-forward layers and activations](theory/02-architecture/feed-forward-and-activations.md)
11. [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md)
12. [Mixture of experts (MoE)](theory/02-architecture/mixture-of-experts.md)
13. [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md)
14. [Context window behaviour](theory/02-architecture/context-window-behaviour.md)
15. [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md)
16. [Multimodal architectures](theory/02-architecture/multimodal-architectures.md)
17. [Model anatomy case studies](theory/02-architecture/model-anatomy-case-studies.md)
18. [Decoding and sampling](theory/04-generation/decoding-and-sampling.md)
19. [The autoregressive generation loop](theory/04-generation/autoregressive-generation-loop.md)
20. [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md)

How it is trained:

21. [Pretraining data pipeline](theory/03-training/pretraining-data-pipeline.md)
22. [Backpropagation through a transformer](theory/03-training/backpropagation.md)
23. [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md)
24. [Initialisation and stability](theory/03-training/initialisation-and-stability.md)
25. [Scaling laws](theory/03-training/scaling-laws.md)

How it is adapted after pretraining:

26. [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md)
27. [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md)
28. [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md)
29. [Reinforcement learning for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md)
30. [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md)
31. [Catastrophic forgetting and continual learning](theory/03-training/catastrophic-forgetting.md)
32. [Embedding-model training](theory/03-training/embedding-model-training.md)

How it runs on hardware:

33. [GPU architecture and the roofline model](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md)
34. [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md)
35. [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md)
36. [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md)
37. [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md)
38. [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md)
39. [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md)
40. [Inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md)
41. [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md)
42. [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md)
43. [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md)
44. [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md)
45. [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md)
46. [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md)
47. [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md)
48. [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md)
49. [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md)
50. [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md)
51. [Cost of constrained decoding](hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md)
52. [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md)
53. [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md)
54. [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md)
55. [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md)
56. [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md)
57. [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md)
58. [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md)
59. [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md)
60. [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md)

How training runs on hardware:

61. [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md)
62. [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md)
63. [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md)
64. [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md)
65. [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md)
66. [Collective communication](hardware-engineering/04-training-systems/collective-communication.md)
67. [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md)
68. [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md)

How it scales out and is served:

69. [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md)
70. [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md)
71. [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md)
72. [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md)
73. [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md)
74. [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md)
75. [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md)
76. [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md)
77. [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md)
78. [Multi-GPU inference](hardware-engineering/05-serving-systems/multi-gpu-inference.md)
79. [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md)
80. [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md)
81. [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md)

How models are used:

82. [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md)
83. [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md)
84. [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md)
85. [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md)
86. [Hallucination](theory/05-capabilities/hallucination.md)
87. [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md)
88. [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md)
89. [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md)

Looking inside models:

90. [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md)
91. [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md)
92. [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md)
93. [Attention head roles](theory/06-interpretability/attention-head-roles.md)
94. [Attribution graphs](theory/06-interpretability/attribution-graphs.md)

Measuring models:

95. [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md)
96. [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md)
97. [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md)
98. [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md)

Safety and misuse:

99. [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md)
100. [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md)
101. [Alignment failure modes](theory/08-safety/alignment-failure-modes.md)
102. [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md)

## Next batches

| Batch | Theme | Concepts |
|---|---|---|
| 1 | Core model and core inference (done) | Tokenisation, architecture, decoding, GPU roofline, KV caching, batching, FlashAttention, quantisation, swizzling |
| 2 | Training (done) | Language modelling objective and the twelve theory training notes |
| 3 | Training systems (done) | The eight hardware training-systems notes, from memory accounting to checkpointing and fault tolerance |
| 3b | Finish the core model (done) | Embeddings and unembedding, probability essentials, encoder vs decoder models, mixture of experts |
| 4 | Faster inference (done) | Speculative decoding, prompt and prefix caching, KV cache compression and tiering, number formats |
| 5 | Kernels in depth (done) | CUDA execution model, tiling for matmul, tensor core instructions, asynchronous data movement, Triton and CuTe |
| 6 | Scale-out (done) | Interconnects, cluster networking, disaggregated serving, serving engines compared |
| 7 | Using models (done) | In-context learning, RAG, tool use, structured output, reasoning models |
| 8 | Understanding models (done) | The five interpretability notes, the four evaluation notes, and the four safety notes (jailbreaks and prompt injection, memorisation and privacy, alignment failure modes, watermarking and provenance) |
| 9 | History and architecture variants (done) | Before transformers, long-context attention variants, context window behaviour, alternative sequence models, multimodal architectures, model anatomy case studies |
| 10 | Generation and capabilities (done) | Autoregressive generation loop, logprobs and calibration, context engineering and memory, hallucination, code generation and coding agents |
| 11 | Compute fundamentals (done) | Matrix multiplication on accelerators, memory technology, CPU inference, other accelerators, power and datacentre constraints |
| 12 | Inference optimisation (done) | Inference arithmetic, pruning and sparsity, graph compilation and operator fusion, model routing and cascades, cost of constrained decoding |
| 13 | GPU kernels (done) | Shared memory, bank conflicts and coalescing; attention kernels in practice; profiling and utilisation |
| 14 | Serving systems (done) | Model file formats and loading, scheduling and service levels, multi-GPU inference, multi-tenant serving, inference economics, on-device inference |
| 15 | Hardware landscape (done) | NVIDIA GPU generations, memory roadmap, inference-specialised chips |

## Animations

Selected notes carry a short looping animation made with Manim. The list of animations, their target notes and their status is kept in [visuals/PLAN-hardware.md](visuals/PLAN-hardware.md) for the hardware-engineering track and in [visuals/PLAN-theory.md](visuals/PLAN-theory.md) for the theory track. The build instructions are in [visuals/README.md](visuals/README.md).

| Track | Planned | Done |
|---|---|---|
| Hardware engineering | 34 animations across 30 notes, in three tiers (H1 to H34) | 34: all three tiers. Tier 1 has seven in six inference-optimisation notes: [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md), [batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) (two), [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md), [quantisation](hardware-engineering/02-inference-optimisation/quantisation.md), [speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md), [prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md). Three in three GPU-kernel notes: [bank conflicts](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md), [swizzling](hardware-engineering/03-gpu-kernels/swizzling.md), [tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md). One in a compute-fundamentals note: [the roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md). One in a training-systems note: [ring all-reduce](hardware-engineering/04-training-systems/collective-communication.md). Tier 2 has twelve: [asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md), [number formats](hardware-engineering/01-compute-fundamentals/number-formats.md), [operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md), [the CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md), [coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) (a second animation in that note), [FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md), [pipeline parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md), [activation checkpointing](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md), [disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md), [scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md), [cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md), [inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md). Tier 3 has ten: [matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md), [memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md), [mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md), [pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md), [tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md), [threadblock swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) (a second animation in that note), [multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md), [checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md), [tensor parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) (a second animation in that note), [interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Theory | 38 animations across 36 notes, in three tiers (T1 to T38) | 38: all three tiers (batches A to G). Tier 1: [Tokenisation](theory/01-foundations/tokenisation.md), [language modelling objective](theory/01-foundations/language-modelling-objective.md), [transformer overview](theory/02-architecture/transformer-overview.md), [self-attention](theory/02-architecture/self-attention.md) (the pilot), [positional encoding](theory/02-architecture/positional-encoding.md), [backpropagation](theory/03-training/backpropagation.md), [fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md), [autoregressive generation loop](theory/04-generation/autoregressive-generation-loop.md), [decoding and sampling](theory/04-generation/decoding-and-sampling.md), [structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md), [residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md), [superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md). Tier 2: [embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md), [before transformers](theory/01-foundations/before-transformers.md), [normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md), [encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md), [mixture of experts](theory/02-architecture/mixture-of-experts.md), [context window behaviour](theory/02-architecture/context-window-behaviour.md), [initialisation and stability](theory/03-training/initialisation-and-stability.md), [optimisers and schedules](theory/03-training/optimisers-and-schedules.md), [embedding model training](theory/03-training/embedding-model-training.md), [decoding and sampling](theory/04-generation/decoding-and-sampling.md) (a second animation), [retrieval-augmented generation](theory/05-capabilities/retrieval-augmented-generation.md), [tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md), [probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md), [watermarking and provenance](theory/08-safety/watermarking-and-provenance.md). Tier 3: [positional encoding](theory/02-architecture/positional-encoding.md) (a second animation), [feed-forward layers and activations](theory/02-architecture/feed-forward-and-activations.md), [long-context attention variants](theory/02-architecture/long-context-attention-variants.md), [multimodal architectures](theory/02-architecture/multimodal-architectures.md), [alternative sequence models](theory/02-architecture/alternative-sequence-models.md), [scaling laws](theory/03-training/scaling-laws.md), [reinforcement learning for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md), [catastrophic forgetting](theory/03-training/catastrophic-forgetting.md), [reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md), [context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md), [attribution graphs](theory/06-interpretability/attribution-graphs.md), [jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |

## Diagrams

Almost every note also carries at least one still, labelled picture. All 208 are done. [visuals/PLAN-diagrams.md](visuals/PLAN-diagrams.md) lists each one with the section it belongs to, and gives the drawing rules and where the numbers come from. A further 28 places reuse a diagram from another note.

| Track | Planned | Done |
|---|---|---|
| Hardware engineering | 102 diagrams across 47 notes, in three tiers (DH1 to DH102) | 102: all three tiers |
| Theory | 106 diagrams across 51 notes, in three tiers (DT1 to DT106) | 106: all three tiers |

## Core references

These broad resources shaped the plan and are worth reading alongside the corpus.

- [Stanford CS336: Language Modeling from Scratch](http://cs336.stanford.edu/). A course that builds the tokeniser, transformer, kernels, parallelism, data and evaluation by hand.
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/). A systems view of LLMs on accelerators: rooflines, transformer maths, training parallelism and inference.
- [Large Transformer Model Inference Optimization (Lilian Weng)](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/). An overview of methods for making inference cheaper.
- [A Survey of LLM Inference Systems](https://arxiv.org/html/2506.21901). Covers request processing, kernels, batching, scheduling and memory management.
- [I/O for LLM inference: a survey of storage and memory bottlenecks](https://link.springer.com/article/10.1007/s10462-026-11651-1). Organises inference optimisations by the level of the memory hierarchy they target.
- [The LLM course (Maxime Labonne)](https://github.com/mlabonne/llm-course). A roadmap split into fundamentals, building models and building applications.
