# LLM Knowledge Corpus

A structured set of notes for understanding large language models in depth, from the maths of the architecture to the hardware tricks that make them fast.

## Where to start

- [PLAN.md](PLAN.md) lists every concept, its status and a suggested reading order.
- [GLOSSARY.md](GLOSSARY.md) gives one-line definitions of recurring terms.

See [styles](styles/heading-colours.css) to customise heading colours in VSCode (for easier reading).
## Layout

| Folder | Contents |
|---|---|
| [theory/](theory/) | What the model computes: tokens, architecture, training, generation, behaviour, interpretability, evaluation, safety |
| [hardware-engineering/](hardware-engineering/) | How it runs: GPUs, memory, caching, batching, quantisation, kernels, training systems, networking, serving |
| [visuals/](visuals/) | The looping animations and still diagrams embedded in the notes, with the code that makes them. Three plans list where each one goes: [hardware-engineering animations](visuals/PLAN-hardware.md), [theory animations](visuals/PLAN-theory.md) and [diagrams](visuals/PLAN-diagrams.md) |

Each track is split into numbered subfolders that follow a natural learning order.

## Conventions

- One concept per file.
- Each file starts with a one-sentence summary and ends with related concepts and sources.
- Maths is written in LaTeX between dollar signs, which renders in most Markdown viewers.
- Code snippets are short, runnable NumPy or plain Python examples that have been executed to check their output.
- Sources are linked inline next to the claim they support.
- Almost every note has at least one labelled diagram, and most also have a short looping animation. The caption starts with "Animation:" or "Diagram:" and links to the code that made it, in [visuals/](visuals/).

## What is written so far

Theory:

- [Tokenisation](theory/01-foundations/tokenisation.md)
- [Probability essentials](theory/01-foundations/probability-essentials.md)
- [Language modelling objective](theory/01-foundations/language-modelling-objective.md)
- [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md)
- [Before transformers](theory/01-foundations/before-transformers.md)
- [Transformer overview](theory/02-architecture/transformer-overview.md)
- [Self-attention](theory/02-architecture/self-attention.md)
- [Positional encoding](theory/02-architecture/positional-encoding.md)
- [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md)
- [Feed-forward layers and activations](theory/02-architecture/feed-forward-and-activations.md)
- [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md)
- [Mixture of experts (MoE)](theory/02-architecture/mixture-of-experts.md)
- [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md)
- [Context window behaviour](theory/02-architecture/context-window-behaviour.md)
- [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md)
- [Multimodal architectures](theory/02-architecture/multimodal-architectures.md)
- [Model anatomy case studies](theory/02-architecture/model-anatomy-case-studies.md)
- [Decoding and sampling](theory/04-generation/decoding-and-sampling.md)
- [The autoregressive generation loop](theory/04-generation/autoregressive-generation-loop.md)
- [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md)

Theory, training:

- [Pretraining data pipeline](theory/03-training/pretraining-data-pipeline.md)
- [Backpropagation through a transformer](theory/03-training/backpropagation.md)
- [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md)
- [Initialisation and stability](theory/03-training/initialisation-and-stability.md)
- [Scaling laws](theory/03-training/scaling-laws.md)
- [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md)
- [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md)
- [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md)
- [Reinforcement learning for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md)
- [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md)
- [Catastrophic forgetting and continual learning](theory/03-training/catastrophic-forgetting.md)
- [Embedding-model training](theory/03-training/embedding-model-training.md)

Theory, using models:

- [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md)
- [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md)
- [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md)
- [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md)
- [Hallucination](theory/05-capabilities/hallucination.md)
- [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md)
- [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md)
- [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md)

Theory, interpretability:

- [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md)
- [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md)
- [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md)
- [Attention head roles](theory/06-interpretability/attention-head-roles.md)
- [Attribution graphs](theory/06-interpretability/attribution-graphs.md)

Theory, evaluation:

- [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md)
- [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md)
- [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md)
- [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md)

Theory, safety:

- [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md)
- [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md)
- [Alignment failure modes](theory/08-safety/alignment-failure-modes.md)
- [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md)

Hardware engineering:

- [GPU architecture and the roofline model](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md)
- [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md)
- [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md)
- [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md)
- [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md)
- [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md)
- [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md)
- [Inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md)
- [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md)
- [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md)
- [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md)
- [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md)
- [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md)
- [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md)
- [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md)
- [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md)
- [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md)
- [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md)
- [Cost of constrained decoding](hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md)
- [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md)
- [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md)
- [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md)
- [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md)
- [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md)
- [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md)
- [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md)
- [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md)
- [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md)

Hardware engineering, training systems:

- [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md)
- [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md)
- [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md)
- [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md)
- [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md)
- [Collective communication](hardware-engineering/04-training-systems/collective-communication.md)
- [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md)
- [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md)

Hardware engineering, scale-out and serving:

- [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md)
- [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md)
- [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md)
- [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md)
- [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md)
- [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md)
- [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md)
- [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md)
- [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md)
- [Multi-GPU inference](hardware-engineering/05-serving-systems/multi-gpu-inference.md)
- [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md)
- [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md)
- [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md)
