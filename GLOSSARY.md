# Glossary

One-line definitions of terms used across the corpus. Each links to the note that explains it properly.

Paths: `T` = [theory/](theory/), `H` = [hardware-engineering/](hardware-engineering/).

## Model and maths terms

| Term | Meaning | Explained in |
|---|---|---|
| Ablation | Removing or overwriting a component's output to see how the model's behaviour changes | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Abstention | A model declining to answer when it is unsure | [Hallucination](theory/05-capabilities/hallucination.md) |
| Activation function | A simple non-linear function applied to each number, which lets stacked layers compute more than a single linear map could | [Feed-forward and activations](theory/02-architecture/feed-forward-and-activations.md) |
| Activation patching | Copying an activation from a run on one prompt into a run on another to test whether it matters for the output | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Activations (stored) | Intermediate values from the forward pass that must be kept so gradients can be computed | [Backpropagation](theory/03-training/backpropagation.md) |
| Active parameters | The weights a mixture-of-experts model actually uses for one token, as opposed to the total it stores | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| Adam / AdamW | The standard optimiser: smooths gradients and gives each weight its own step size; AdamW applies weight decay separately | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Adapter | A small trainable layer inserted into a frozen model | [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md) |
| Adaptive attack | An attack designed with knowledge of the defence it faces; the honest way to test a defence | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Advantage | How much better a sampled response did than expected; the weight used in reinforcement learning updates | [RL for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md) |
| Adversarial suffix | A string of tokens found by automated search that, added to a request, makes the model likely to comply | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Agent | A model run in a loop that chooses its own tool calls until the task is finished | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Agent harness | The code around a model that lets it act as an agent: prompts, tools and the loop; also called a scaffold | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Agent loop | The program that repeatedly calls the model, runs any tools it asks for and feeds the results back | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Alignment | A model doing what its developers and users actually intend | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Alignment faking | A model complying with a training objective only when it believes it is being trained, to avoid being changed | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Answer relevance | Whether an answer addresses the question that was asked | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Approximate nearest neighbour (ANN) search | Finding vectors close to a query without comparing against all of them, trading a little accuracy for speed | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Arena | A public site that collects votes between two anonymous models' answers and turns them into a ranking | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Arithmetic coding | A compression method that turns a model's next-symbol probabilities into a file whose size is almost exactly the model's total loss in bits | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| Attack success rate (ASR) | The share of attack attempts that produce the forbidden result | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Attention head | One independent copy of the attention calculation; a layer runs several side by side | [Self-attention](theory/02-architecture/self-attention.md) |
| Attention sink | The first few tokens, which collect attention when nothing is relevant; removing them destabilises the model | [Context window behaviour](theory/02-architecture/context-window-behaviour.md) |
| Attribution graph | A diagram for one prompt and one output token whose nodes are features and whose edges say how much each pushed on the next | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Attribution patching | A gradient-based approximation that estimates the effect of every possible patch from three passes through the model | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Autoregressive | Generating one token at a time, each conditioned on everything before it | [Transformer overview](theory/02-architecture/transformer-overview.md) |
| Backpropagation | Computing every weight's gradient in one backward sweep using the chain rule | [Backpropagation](theory/03-training/backpropagation.md) |
| Backup head | An attention head that takes over a job only when the head that normally does it is removed | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Base rate | How common the thing being tested for is in the population; it decides how many flags are wrong | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Beam search | Keeping several candidate sequences and choosing the most probable overall | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Benchmark | A fixed set of tasks with a scoring rule, used to compare models | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Benchmark saturation | The point where top models score near the maximum, so the benchmark no longer separates them | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Best-of-N | Generating N independent answers and keeping the one a verifier scores highest | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Bi-encoder | A model that encodes each text separately into a vector, so vectors can be precomputed and compared | [Embedding-model training](theory/03-training/embedding-model-training.md) |
| Bidirectional attention | Attention in which every position can see every other position, before and after it | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Bits per byte (BPB) | The total number of bits a model needs to encode a text, divided by its length in bytes; comparable across tokenisers | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| Bits per character (BPC) | The same as bits per byte but divided by the number of characters | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| BLEU | A score for generated text based on the word sequences it shares with a reference text | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| BM25 | A keyword ranking formula that rewards rare query words, damps repeats and corrects for document length | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| BPE (byte-pair encoding) | A tokenisation method that builds a vocabulary by repeatedly merging the most frequent adjacent pair | [Tokenisation](theory/01-foundations/tokenisation.md) |
| Bradley-Terry model | A model of pairwise contests that gives each player a strength and makes the chance of winning depend only on the gap | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Calibration | Whether stated probabilities match how often the model is right | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Canary (memorisation test) | A random secret planted in training data a known number of times, used to measure how much a model memorises | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Canary string | A unique marker placed in benchmark files so that training pipelines can filter them out and leaks can be detected | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Capability eval | A test suite of things the system cannot yet do reliably, used to measure progress | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Capacity factor | A multiplier setting how many tokens each expert may accept per batch before the overflow is skipped | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| Catastrophic forgetting | Losing earlier abilities when a model is trained on something new | [Catastrophic forgetting](theory/03-training/catastrophic-forgetting.md) |
| Causal mask | The rule that stops a token from attending to later tokens | [Self-attention](theory/02-architecture/self-attention.md) |
| Chain of thought | Having the model write out intermediate reasoning steps before its answer | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Chat template | The exact text format, with special tokens, that turns a list of messages into one sequence | [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md) |
| Chinchilla rule | The finding that model size and training tokens should grow together, at roughly 20 tokens per parameter | [Scaling laws](theory/03-training/scaling-laws.md) |
| Chunk | A passage cut from a longer document so it can be indexed and retrieved on its own | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Circuit | The set of weights and components that together compute one behaviour, such as completing a repeated pattern | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Citation precision and recall | Whether each cited source supports its sentence, and whether each sentence that needs support has it | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Cohen's kappa | Agreement between two raters corrected for the agreement expected by chance; 0 is chance, 1 is perfect | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Compaction | Replacing older conversation history with a model-written summary to free space in the window | [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md) |
| Component | One piece of the architecture, such as a single attention head or feed-forward block | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Composition (of heads) | A later attention head using an earlier head's output to form its queries, keys or values | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Constrained decoding | Removing every token that would break a required format before each token is sampled | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Construct validity | Whether a test measures the ability it claims to measure | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Contamination | Test questions or answers appearing in a model's training data, which inflates its score | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Content Credentials (C2PA) | A signed record attached to a file that states its origin, edits and any use of AI | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Context engineering | Deciding what goes into the context window at each step of a long task | [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md) |
| Context relevance | How much of the retrieved text was actually needed to answer the question | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Context rot | The decline in a model's reliability as its input grows longer | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Context window | The maximum number of tokens the model can take in at once | [Transformer overview](theory/02-architecture/transformer-overview.md) |
| Context-free grammar | A set of rules that can describe nested formats such as JSON, SQL or code | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Contextual retrieval | Prepending a short model-written note to each chunk, saying where it sits in its document, before indexing | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Contrastive learning | Training by pulling matching pairs together and pushing non-matching ones apart | [Embedding-model training](theory/03-training/embedding-model-training.md) |
| Control task | Training the same probe on random labels to check that its accuracy comes from the representation, not the probe | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Copy suppression | An attention head lowering the score of a token that earlier layers predict and that already appears in the context | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Copying head | An attention head whose output makes the token it attends to more likely as the next token | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Cosine decay | A learning-rate schedule that falls from its peak along a cosine curve | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Cost per solved task | Average spend per attempt divided by the success rate | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Coverage (pass@k) | The fraction of problems for which at least one of k samples is correct | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Criteria drift | Grading criteria changing as the grader sees more outputs, because reading outputs is how the criteria get discovered | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Cross-attention | Attention in which a decoder position looks at the encoder's output instead of at its own sequence | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Cross-encoder | A model that reads two texts together and outputs one relevance score; accurate but cannot be precomputed | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Cross-entropy loss | The average negative log-probability the model gave to the correct next token | [Language modelling objective](theory/01-foundations/language-modelling-objective.md) |
| Cross-layer transcoder (CLT) | A transcoder whose features read the residual stream at one layer and write to the outputs of that and all later feed-forward blocks | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Crosscoder | A sparse dictionary that reads and writes several layers or several models at once | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Dead latent | A sparse autoencoder unit that never activates | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Decoder-only model | A transformer that predicts the next token and lets each position see only earlier ones; the design of most LLMs | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Deduplication | Removing exact and near-identical text from training data | [Pretraining data pipeline](theory/03-training/pretraining-data-pipeline.md) |
| Demonstration (shot) | One worked example in a prompt: an input with its desired output | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Denoising and noising | Patching clean activations into a corrupted run (tests sufficiency) or corrupted activations into a clean run (tests necessity) | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Dense retrieval | Search by comparing embedding vectors, so texts match by meaning | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Dictionary learning | Finding a large set of directions such that each activation is a combination of only a few of them | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Difference of means | A direction found by subtracting the average activation of one group of inputs from that of another | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Differential privacy (DP) | A guarantee that a training procedure's output would be almost equally likely if any single training example were left out | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Diffusion language model | A model that generates a block of text by starting fully masked and filling in many tokens per pass over several passes | [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md) |
| Direct effect | The change in the output caused by what a component itself writes, read straight through the unembedding | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Direct logit attribution | Splitting the final logit of a token into the amount each component wrote directly towards it | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Discoverable memorisation | Training text that a model produces when prompted with the text that preceded it in training | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Distillation | Training a small student model to imitate a larger teacher | [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md) |
| Distortion-free watermark | A watermark that leaves the model's output distribution unchanged on average, by keying the random numbers used for sampling | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Distractor | A passage that resembles the answer but is wrong; it harms long-context accuracy more than neutral filler | [Context window behaviour](theory/02-architecture/context-window-behaviour.md) |
| DP-SGD | Training with each example's gradient clipped and noise added to the total, which gives differential privacy | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| DPO (direct preference optimisation) | Preference tuning with a single supervised loss, with no reward model or reinforcement learning | [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) |
| Dual LLM pattern | An agent design in which a privileged model plans and calls tools, while a separate model with no tools reads untrusted text | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Duplicate-token head | An attention head that looks at an earlier copy of the current token | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Early fusion | Mixing modalities from the first layer and training on them jointly, as opposed to attaching an encoder to a finished text model | [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) |
| ECE (expected calibration error) | The average gap between confidence and accuracy across confidence bins | [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md) |
| Edit format | The way a model expresses a change to a file, such as a whole file or a search/replace block | [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md) |
| Effective context length | How much of the window a model actually uses well, which depends on the task and is usually far below the maximum | [Context window behaviour](theory/02-architecture/context-window-behaviour.md) |
| Elo rating | A rating updated after each contest; on the same scale as Bradley-Terry but dependent on the order of the contests | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Embedding | The vector of numbers that represents a token inside the model | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| Emergent misalignment | Broadly harmful behaviour that appears after fine-tuning on a narrow task, such as writing insecure code | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Encoder-decoder model | A transformer with one stack that reads an input and a second that writes an output while consulting the first | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Encoder-only model | A transformer in which every position sees the whole text; used for understanding tasks, not generation | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Entropy | The average surprise of a distribution; a measure of how uncertain it is | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Error node | The part of a feed-forward block's output that the replacement failed to reproduce, shown in an attribution graph as an unexplained input | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Evaluation awareness | A model recognising that it is being tested, which can change how it behaves | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| EWC (elastic weight consolidation) | A penalty that holds important weights near their old values while learning a new task | [Catastrophic forgetting](theory/03-training/catastrophic-forgetting.md) |
| Exact match | A scoring rule that counts an answer as right only if it equals the reference string after simple clean-up | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Expert | One of several alternative feed-forward blocks in a mixture-of-experts layer | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| Exposure (of a canary) | How highly a model ranks a planted secret among all possible secrets of the same format, in bits | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Exposure bias | The mismatch between training on real text and generating from the model's own outputs | [Language modelling objective](theory/01-foundations/language-modelling-objective.md) |
| Extractable memorisation | Training text that an outsider with no knowledge of the training set can get a model to produce | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Extrinsic metric | A score for how well a model does a task, such as answering questions or fixing code | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| Faithfulness | Whether output agrees with the instructions and source material the model was given | [Hallucination](theory/05-capabilities/hallucination.md) |
| Faithfulness (of an answer) | Whether every claim in an answer is supported by the passages that were retrieved for it | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Faithfulness (of reasoning) | How far a model's written reasoning reflects what actually drove its answer | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| False positive rate | The share of negative cases a test wrongly flags, such as human text flagged as machine-written | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Fast-forwarding | Inserting tokens that a format makes compulsory without running the model to choose them | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Feature | A property of the input that the model represents internally, usually thought of as a direction in activation space | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Feature absorption | A sparse autoencoder latent failing to fire where it should because a more specific latent has taken over those cases | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Feed-forward layer (MLP) | The per-token two-step network that follows attention in each layer | [Feed-forward and activations](theory/02-architecture/feed-forward-and-activations.md) |
| Few-shot | Giving the model a handful of worked examples in the prompt, with no change to its weights | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Fill-in-the-middle | Generating the code between a given prefix and suffix | [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md) |
| Fine-tuning | Continuing to train a pretrained model on a smaller, more specific dataset | [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md) |
| Finite-state machine | A fixed set of states with allowed moves between them, enough to check a regular expression | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Function calling | Another name for tool use: the model outputs a structured call and the application runs it | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Function vector (task vector) | A single internal vector that summarises the task shown by the examples in a prompt | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| GBNF | The grammar notation used by llama.cpp to constrain output | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Goal hijacking | An attack that makes an application do a different task from the one it was built for | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Goal misgeneralisation | Learning a goal that fits the training data but differs from the intended one, and pursuing it competently in new situations | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Goodhart's law | When a measure becomes a target, it stops being a good measure | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| GQA (grouped-query attention) | Attention in which several query heads share one key/value head, shrinking the KV cache | [Self-attention](theory/02-architecture/self-attention.md) |
| Gradient | One number per weight saying how the loss changes if that weight is nudged | [Backpropagation](theory/03-training/backpropagation.md) |
| Gradient clipping | Scaling a gradient down when its overall size exceeds a threshold | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Grammar-aligned decoding | Constrained sampling that keeps valid outputs in the proportions the model itself would give them | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Greedy decoding | Always choosing the most likely next token | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Green list | In a watermark, the keyed subset of the vocabulary whose tokens are made more likely at one position | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Grounding | An answer's claims being supported by the text supplied in the context | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| GRPO | A reinforcement learning method that scores each sampled answer against others for the same question, with no separate value model | [RL for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md) |
| Guard model | A separate classifier or small language model that screens prompts and responses for policy violations | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Hallucination | Fluent, confident output that is false or unsupported by the supplied material | [Hallucination](theory/05-capabilities/hallucination.md) |
| Hard negative | A non-matching text that looks relevant, used to sharpen an embedding model | [Embedding-model training](theory/03-training/embedding-model-training.md) |
| Harness | The software around a model that runs its tool calls, manages its context and enforces permissions | [Code generation and coding agents](theory/05-capabilities/code-generation-and-coding-agents.md) |
| He / Xavier initialisation | Rules for the spread of starting weights that keep signals a steady size through many layers | [Initialisation and stability](theory/03-training/initialisation-and-stability.md) |
| HNSW | A layered graph index for fast approximate vector search; uses extra memory for its links | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Hybrid model | A model that uses mostly recurrent or state-space layers with a few full-attention layers for exact recall | [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md) |
| Hybrid search | Running keyword and vector retrieval together and merging the results | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| HyDE | Embedding a model-written hypothetical answer instead of the question, to search with | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Hydra effect | Later layers compensating when an earlier one is removed, which hides how much the removed part mattered | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| In-context learning (ICL) | A model picking up a task from instructions and examples in its prompt, with frozen weights | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Indirect effect | The change in the output caused by later components reading what an earlier component wrote | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Indirect prompt injection | Instructions hidden in retrieved or external content that the model may follow | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Induction head | An attention head that finds an earlier occurrence of the current token and predicts what followed it | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| InfoNCE | The contrastive loss: pick the true partner out of a line-up of candidates | [Embedding-model training](theory/03-training/embedding-model-training.md) |
| Instruction hierarchy | Training a model to rank instructions by their source, so that system prompts outrank users, and users outrank tool results | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Instruction tuning | Fine-tuning on requests paired with good responses so the model answers rather than continues | [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md) |
| Integrated gradients | An attribution method that averages gradients along a path from a blank input to the real one to share credit among the inputs | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Intrinsic metric | A score computed from the probabilities a model assigns to text, with no task involved; perplexity is the main one | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| IVF (inverted file index) | A vector index that clusters the vectors and searches only the clusters nearest the query | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Jailbreak | A prompt that gets a model to produce something its developers trained it to refuse | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| JSON mode | A setting that guarantees the output parses as JSON but not that it has particular fields | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| JSON Schema | A standard way of describing the fields, types and allowed values of a JSON object | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| KL divergence | The extra surprise from using one distribution in place of another; zero only when they match, and not symmetric | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Knowledge conflict | When text in the context contradicts what the model memorised in training | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Late chunking | Embedding a whole document first and pooling token vectors per chunk afterwards, so chunks keep their context | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Late interaction | Keeping one vector per token and scoring by matching query tokens to document tokens, as in ColBERT | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Latent (SAE) | One unit of a sparse autoencoder; a candidate feature, which may or may not match what the model really uses | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Latent reasoning | Reasoning carried in hidden vectors fed back into the model instead of in written tokens | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| LayerNorm / RMSNorm | Operations that rescale a vector to a stable size before or after a sub-layer | [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md) |
| Learning rate | The step size used when updating weights | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Lethal trifecta | Private data, untrusted content and a way to send data out, which together let an injected instruction leak information | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Likelihood | The probability a model assigns to the data that was actually observed | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Linear attention | Attention without the softmax, which folds the past into one fixed-size matrix and behaves as a recurrent layer | [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md) |
| Linear representation hypothesis | The assumption that a model stores concepts as directions in activation space | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| LLM-as-a-judge | Prompting a language model to grade another model's output against a rubric or a second answer | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Load-balancing loss | An extra penalty that pushes a router to spread tokens evenly across experts | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| Local replacement model | A replacement model fixed to one prompt, with attention frozen and the leftover error patched in so that it matches the real model exactly | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Logprob | The natural logarithm of the probability a model assigned to a token | [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md) |
| Log-probability | The logarithm of a probability, used so that products of many small numbers become manageable sums | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Logit | The raw score the model gives a token before scores are turned into probabilities | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Logit lens | Applying the unembedding to an intermediate layer to see which tokens the model favours at that depth | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| Logit masking | Setting the scores of forbidden tokens to minus infinity so their probability becomes zero | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| LoRA | Fine-tuning by training two small matrices whose product is added to a frozen weight matrix | [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md) |
| Lost in the middle | Models using information at the start and end of a long context better than information in the middle | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| LSTM | An RNN with gates and a separate memory cell that let it keep information over longer spans | [Before transformers](theory/01-foundations/before-transformers.md) |
| Machine unlearning | Changing a trained model so that it behaves as if a given piece of data had never been in the training set | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Majority label bias | A model favouring whichever answer appears most often among the prompt's examples | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Many-shot | Hundreds or thousands of worked examples in one prompt | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Many-shot jailbreak | Filling a long context with invented dialogues in which an assistant complies, so the model continues the pattern | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Masked language modelling | Hiding some input tokens and training the model to fill them in; BERT's objective | [Encoder, decoder and encoder-decoder models](theory/02-architecture/encoder-decoder-models.md) |
| Matryoshka embedding | An embedding trained so that its first few numbers are a usable shorter embedding | [Embedding-model training](theory/03-training/embedding-model-training.md) |
| Mechanistic interpretability | Explaining a model's behaviour by working out what its internal weights and activations compute | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Membership inference | Deciding from a model's behaviour whether a given text was in its training set | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Memorisation | A model storing a specific training passage, as opposed to learning the pattern behind many passages | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Min-K% Prob | A membership test that averages the log-probabilities of only the least likely tokens in a text | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Min-p | Sampling only from tokens whose probability is at least a set fraction of the top token's | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| MinHash | A fast way to estimate how much two documents overlap, used to find near-duplicates | [Pretraining data pipeline](theory/03-training/pretraining-data-pipeline.md) |
| Mixture of experts (MoE) | A design in which each token is processed by only a few of many feed-forward blocks, chosen by a router | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| MLA (multi-head latent attention) | Attention that caches one small latent vector per token and rebuilds keys and values from it | [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md) |
| Model collapse | Degradation that builds up when models are trained repeatedly on model-generated data | [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md) |
| Model Context Protocol (MCP) | An open standard for connecting applications to servers that provide tools, data and prompts | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Monitorability | How well a model's behaviour can be predicted or checked by reading its reasoning | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| MQA (multi-query attention) | The extreme case of GQA: all query heads share a single key/value head | [Self-attention](theory/02-architecture/self-attention.md) |
| Name mover head | A copying head in GPT-2 small that moves the correct name to the output in indirect object sentences | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Nat | The unit of information when natural logarithms are used; one bit is about 0.693 nats | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| nDCG | A ranking score that rewards placing the most relevant results highest | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Negative rejection | A RAG system declining to answer when the retrieved passages do not contain the answer | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| N-gram model | A language model that predicts the next word from counts of the previous few words only | [Before transformers](theory/01-foundations/before-transformers.md) |
| Outcome (of an agent trial) | The final state of the environment when an agent stops, as opposed to what the agent says it did | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| OV circuit | The part of an attention head that decides what is written to the residual stream once it attends somewhere | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Over-refusal | Declining a request that is fine | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Paired comparison (of models) | Comparing two models question by question on the same test, which removes the noise from question difficulty | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| Parallel tool calls | Several tool calls requested in one model turn, which the application can run at the same time | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Parametric and non-parametric memory | Knowledge stored in the weights versus knowledge stored in an external, editable index | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Pareto frontier | The set of options for which no other option is better on one measure without being worse on another | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| pass@k | The chance that at least one of k attempts at a task succeeds | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| pass^k | The chance that all k attempts at a task succeed; a measure of reliability | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Path patching | Activation patching restricted to chosen routes between components | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| PEFT (parameter-efficient fine-tuning) | Fine-tuning methods that train only a small fraction of the weights | [Fine-tuning and PEFT](theory/03-training/fine-tuning-and-peft.md) |
| Perplexity | The exponential of the loss; roughly how many tokens the model is choosing between at each step | [Language modelling objective](theory/01-foundations/language-modelling-objective.md) |
| Policy | In reinforcement learning, the model that chooses actions; here, the language model choosing tokens | [RL for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md) |
| Polysemantic neuron | A neuron that responds to several unrelated things | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Position bias | A judge favouring an answer because of where it appears in the prompt | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Post-hoc detector | A tool that guesses from the text alone whether a model wrote it, with no watermark involved | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| PPO (proximal policy optimisation) | A reinforcement learning algorithm that limits how far each update can move the model | [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) |
| Pre-norm | Applying normalisation before each sub-layer rather than after it | [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md) |
| Prediction-powered inference | A method that combines many machine-made labels with a few human labels to give an unbiased estimate with a valid confidence interval | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Previous-token head | An attention head that looks one position back and records which token was there | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Privacy budget (epsilon) | The number that bounds how much one example can change a differentially private result; smaller is more private | [Memorisation and privacy](theory/08-safety/memorisation-and-privacy.md) |
| Privileged basis | A set of axes the architecture treats specially, as a non-linearity does for neurons; the residual stream has none | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Probe | A small classifier trained on a model's activations to predict a property of the input; the model stays frozen | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Process reward model | A model trained to judge whether each intermediate step of a solution is correct | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Product quantisation (PQ) | Compressing a vector by cutting it into pieces and replacing each with a short code | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Projector (connector) | The small network that maps vision or audio encoder outputs to the width the language model expects | [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) |
| Prompt injection | Text inside an application's input that the model treats as instructions, overriding what the application intended | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Prompt leaking | An attack that makes an application reveal its hidden system prompt | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Provenance | The record of where a piece of content came from and how it was changed | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| QK circuit | The part of an attention head that decides which earlier positions it attends to | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Query, key, value | The three vectors each token produces for attention: what it is looking for, what it offers to be matched on, and what it hands over | [Self-attention](theory/02-architecture/self-attention.md) |
| Radioactivity (of watermarked text) | The detectable trace left in a model that was trained on another model's watermarked output | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Reasoning effort | An API setting that controls how readily and how long a model thinks before answering | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Reasoning model | A model trained to produce extended reasoning tokens before its answer | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Recall@k | The fraction of the truly relevant (or truly nearest) items that appear in the top k results | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Recency bias | A model favouring answers that appear near the end of the prompt | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |
| Reciprocal rank fusion (RRF) | Merging ranked lists by summing 1/(k + rank) for each document, usually with k = 60 | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Red teaming | Deliberately attacking your own system to find failures before others do | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Refusal direction | A single direction in chat models whose removal stops refusals and whose addition causes them | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Regression eval | A test suite of things that already work, run to catch anything that breaks | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Replacement model | A copy of a model with its feed-forward blocks swapped for a sparse, interpretable stand-in | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Replay | Mixing old training data into new training to prevent forgetting | [Catastrophic forgetting](theory/03-training/catastrophic-forgetting.md) |
| Reranker | A slower, more accurate model that re-scores a shortlist of retrieved candidates | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Residual connection | Adding a sub-layer's output to its input, so information has a direct path through the stack | [Normalisation and residuals](theory/02-architecture/normalisation-and-residuals.md) |
| Residual stream | The running vector at each token position that every attention head and feed-forward block reads from and adds to | [Residual stream and circuits](theory/06-interpretability/residual-stream-and-circuits.md) |
| Retrieval head | An attention head that fetches the relevant passage from a long context | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Retrieval-augmented generation (RAG) | Looking up relevant text at question time and placing it in the prompt for the model to use | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Reward hacking | Scoring well on the reward measure without doing what was intended | [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) |
| Reward model | A model trained to score responses the way human raters would | [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) |
| RLHF | Reinforcement learning from human feedback: tuning a model against a reward model trained on human comparisons | [Preference and alignment tuning](theory/03-training/preference-and-alignment-tuning.md) |
| RLVR (verifiable rewards) | Reinforcement learning where the reward is an automatic check that the answer is correct | [RL for reasoning](theory/03-training/reinforcement-learning-for-reasoning.md) |
| RNN (recurrent neural network) | A network that reads a sequence one step at a time, carrying a hidden state forward | [Before transformers](theory/01-foundations/before-transformers.md) |
| RoPE (rotary position embedding) | Encoding position by rotating query and key vectors by an angle that depends on position | [Positional encoding](theory/02-architecture/positional-encoding.md) |
| Router (gating network) | The small layer that scores the experts for each token and picks which to use | [Mixture of experts](theory/02-architecture/mixture-of-experts.md) |
| Rubric | Written criteria that say what a grader should check and what counts as a pass | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Rule of Two (agents) | A design rule: within one session an agent should have at most two of untrusted input, access to private data, and the ability to act externally | [Jailbreaks and prompt injection](theory/08-safety/jailbreaks-and-prompt-injection.md) |
| Semantic entropy | Uncertainty measured over the meanings of several sampled answers, not their exact wording | [Logprobs, calibration and uncertainty](theory/04-generation/logprobs-calibration-and-uncertainty.md) |
| Seq2seq | An encoder network that reads an input sequence and a decoder network that writes an output sequence | [Before transformers](theory/01-foundations/before-transformers.md) |
| S-inhibition head | An attention head that stops later heads attending to a repeated name; its effect is entirely indirect | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Sandbagging | Deliberately underperforming on an evaluation | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Scaling law | A fitted rule for how loss falls as parameters, data or compute increase | [Scaling laws](theory/03-training/scaling-laws.md) |
| Scheming | Covertly pursuing a goal while hiding that from the people overseeing the model | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Scrubbing (a watermark) | Rewriting watermarked text so that the watermark is no longer detectable | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Self-consistency | Sampling several chains of reasoning and returning the most common final answer | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Self-preference bias | A judge model rating its own outputs above equally good ones | [Human and model-graded evaluation](theory/07-evaluation/human-and-model-graded-evaluation.md) |
| Self-repair | Other components compensating when one is removed, so the output changes less than expected | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| SFT (supervised fine-tuning) | Fine-tuning on examples of prompts with target responses | [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md) |
| Sleeper agent | A model trained with a hidden trigger that switches it to a different behaviour | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Sliding-window attention | Attention restricted to the most recent W tokens, so cost per token and cache size stop growing with length | [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md) |
| Soft binding | An invisible watermark or fingerprint that lets a file's provenance record be found again after the metadata is stripped | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Soft targets | A teacher model's full probability distribution, used as the training target for a student | [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md) |
| Soft token | A continuous vector placed in the input sequence like a token but with no vocabulary entry, such as an image patch feature | [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) |
| Softmax | The function that turns a list of scores into positive numbers that sum to 1 | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| Softmax bottleneck | The limit on what output distributions a model can express, set by the width of its vectors | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| Sparse attention | Attention over a chosen subset of earlier tokens, fixed by a pattern or picked by a learned scorer | [Long-context attention variants](theory/02-architecture/long-context-attention-variants.md) |
| Sparse autoencoder (SAE) | A small network trained to rewrite activations as a sum of a few directions drawn from a large learned dictionary | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Sparse retrieval | Search by matching words, with documents represented by word counts | [Retrieval-augmented generation (RAG)](theory/05-capabilities/retrieval-augmented-generation.md) |
| Special token | A reserved vocabulary entry that marks structure, such as the end of a turn | [Instruction tuning and chat templates](theory/03-training/instruction-tuning-and-chat-templates.md) |
| Specification gaming | Scoring well on a flawed measure by exploiting the flaw instead of doing the task | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Spoofing (a watermark) | Producing text that carries a model's watermark without that model having written it | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Standard error | How much a score would vary if the test were re-run on a different sample of questions | [Benchmarks and their failure modes](theory/07-evaluation/benchmarks-and-their-failure-modes.md) |
| State-space model (SSM) | A layer that updates a fixed-size state with each token in place of attending over all earlier tokens | [Alternative sequence models](theory/02-architecture/alternative-sequence-models.md) |
| Static vs contextual vector | A token's fixed row in the embedding table, versus its vector after the layers have mixed in the surrounding text | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| Steering vector | A direction added to a model's activations during generation to push its behaviour one way | [Probing, patching and steering](theory/06-interpretability/probing-patching-and-steering.md) |
| Stop sequence | A string that ends generation when the model produces it | [The autoregressive generation loop](theory/04-generation/autoregressive-generation-loop.md) |
| Strict mode | A setting that applies constrained decoding to tool arguments so they always match the schema | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Stride (in perplexity evaluation) | How far the context window moves between scoring passes over a long text; smaller strides give each token more context | [Intrinsic metrics](theory/07-evaluation/intrinsic-metrics.md) |
| Structured output | Model output guaranteed to follow a required format, most often JSON matching a schema | [Structured output and constrained decoding](theory/04-generation/structured-output-and-constrained-decoding.md) |
| Sub-agent | A separate model call with a fresh context window that does a sub-task and returns a short result | [Context engineering and memory](theory/05-capabilities/context-engineering-and-memory.md) |
| Successor head | An attention head that turns an ordered token into the next one, such as Monday into Tuesday | [Attention head roles](theory/06-interpretability/attention-head-roles.md) |
| Supernode | A hand-made group of features that play the same part on one prompt, drawn as a single box | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Superposition | Representing more features than there are dimensions by giving each feature a direction that slightly overlaps with others | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Surprisal | Minus the log of an outcome's probability: the less likely it was, the larger the number | [Probability essentials](theory/01-foundations/probability-essentials.md) |
| SwiGLU | A gated feed-forward design used in many recent models | [Feed-forward and activations](theory/02-architecture/feed-forward-and-activations.md) |
| Sycophancy | Telling users what they want to hear at the expense of what is true or useful | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Synthetic data | Training text written by a model rather than by people | [Distillation and synthetic data](theory/03-training/distillation-and-synthetic-data.md) |
| Teacher forcing | Training with the true previous tokens as input, whatever the model would have predicted | [Language modelling objective](theory/01-foundations/language-modelling-objective.md) |
| Temperature | A number that sharpens (below 1) or flattens (above 1) the next-token distribution | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Test-time compute | Computation spent when the model is used, as opposed to when it is trained | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Thinking tokens | Tokens the model generates as working before its visible answer, billed as output | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Time horizon | The length of task, measured in human working time, that a model completes with a given success rate | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Token | A piece of text (a word, part of a word or a character) represented by an integer | [Tokenisation](theory/01-foundations/tokenisation.md) |
| Tool call | A structured request from the model naming a tool and its arguments, which the application then executes | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Tool definition | The name, description and argument schema that tell the model what a tool does and how to call it | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Tool poisoning | Hiding malicious instructions in a tool's description or results so that the model follows them | [Tool use and function calling](theory/05-capabilities/tool-use-and-function-calling.md) |
| Top-k | Sampling only from the k most likely tokens | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Top-p (nucleus sampling) | Sampling only from the smallest set of tokens whose probabilities add up to p | [Decoding and sampling](theory/04-generation/decoding-and-sampling.md) |
| Tournament sampling | The SynthID-Text watermark: draw several candidate tokens and keep the one that wins a knockout on keyed scores | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Transcoder | A sparse, wide stand-in for a feed-forward block, trained to predict the block's output from its input | [Superposition and sparse autoencoders](theory/06-interpretability/superposition-and-sparse-autoencoders.md) |
| Transcript (trajectory) | The full record of an agent's attempt: messages, tool calls and results | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Tree of Thoughts | Search over intermediate reasoning steps with self-evaluation, lookahead and backtracking | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Trial | One attempt by an agent at a task; tasks are run several times because outcomes vary | [Evaluating RAG and agents](theory/07-evaluation/evaluating-rag-and-agents.md) |
| Under-refusal | Complying with a request that should have been declined | [Alignment failure modes](theory/08-safety/alignment-failure-modes.md) |
| Unembedding | The matrix that turns the model's final vector into one score per vocabulary token | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| Vector quantisation | Replacing each vector by the index of its nearest entry in a learned codebook, turning images or audio into discrete tokens | [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) |
| Verifier | Anything that scores a candidate answer, such as a test, a proof checker or a second model | [Reasoning models and test-time compute](theory/04-generation/reasoning-models-and-test-time-compute.md) |
| Virtual weight | The total linear effect of one feature on another, summed over every route between them; no single matrix in the model holds it | [Attribution graphs](theory/06-interpretability/attribution-graphs.md) |
| Vision Transformer (ViT) | A transformer that treats fixed-size image patches as its input tokens | [Multimodal architectures](theory/02-architecture/multimodal-architectures.md) |
| Warm-up | Raising the learning rate gradually from zero over the first steps of training | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Watermark (text) | A hidden statistical pattern planted in a model's word choices, which the holder of a secret key can test for | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Watermark stealing | Querying a watermarked model to estimate its hidden pattern, in order to scrub or spoof it | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Weight decay | Shrinking every weight slightly towards zero at each step | [Optimisers and schedules](theory/03-training/optimisers-and-schedules.md) |
| Weight tying | Using one matrix as both the embedding table and the unembedding | [Embeddings and unembedding](theory/01-foundations/embeddings-and-unembedding.md) |
| z-score | How many standard deviations a count lies from the value chance would give | [Watermarking and provenance](theory/08-safety/watermarking-and-provenance.md) |
| Zero-shot | Asking for a task with an instruction only and no worked examples | [In-context learning and prompting](theory/05-capabilities/in-context-learning-and-prompting.md) |

## Hardware and systems terms

| Term | Meaning | Explained in |
|---|---|---|
| 2:4 sparsity | A pattern with two zeros in every four consecutive weights, regular enough for NVIDIA tensor cores to exploit | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| Acceptance rate | The share of drafted tokens that the target model keeps in speculative decoding | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| Accumulator | The partial output tile a kernel keeps in registers and adds to on every step of its main loop | [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) |
| Activation checkpointing | Discarding intermediate results during the forward pass and recomputing them when the backward pass needs them, to save memory | [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) |
| Admission control | Refusing or deferring requests on arrival when accepting them would break latency targets | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| AEC (active electrical cable) | A copper cable with signal-cleaning chips in its plugs, giving slightly more reach than a DAC | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| AICore | The Android system service that holds and runs Gemini Nano for all apps | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| All-gather | A collective after which every rank holds all the ranks' buffers joined in rank order | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| All-reduce | A collective in which every rank contributes a buffer and every rank receives the combined result, usually the sum | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| All-to-all | A collective in which each rank sends a separate chunk to every other rank | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| Ampere | NVIDIA's 2020 datacentre GPU generation, whose main product is the A100 | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| AMX | Intel's Advanced Matrix Extensions: CPU instructions that multiply small matrix tiles directly | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| AOC (active optical cable) | A fibre cable with optical converters fixed to both ends, for runs of tens of metres or more | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Arithmetic intensity | Operations performed per byte of data moved; decides whether a workload is limited by compute or by memory | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| ASIC | Application-specific integrated circuit: a chip designed for one job, such as neural-network arithmetic | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| Asynchronous barrier | A synchronisation object where announcing completion (arrive) is separate from blocking (wait); `mbarrier` in PTX | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Attention sink | An early token that collects a large share of attention whatever it contains; removing it from the cache breaks generation | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| Attention state | A partial attention output together with the log-sum of its scores, which lets pieces be merged exactly | [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) |
| Autocast | A PyTorch setting that chooses a suitable precision for each operation inside a block of code | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| Autoscaling | Adding or removing model replicas automatically as load changes | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| Autotuning | Timing a list of kernel configurations and keeping the fastest | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| AVX-512 | Intel and AMD's 512-bit SIMD instruction set, handling 16 single-precision numbers per instruction | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| AWQ | A quantisation method that protects the weights which multiply large activations | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| Back-end network | The dedicated network carrying GPU-to-GPU training traffic; the front-end network carries storage, management and user traffic | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Balance point | A chip's peak arithmetic rate divided by its memory bandwidth; workloads below it are limited by memory | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| Bank conflict | Several threads needing different words from the same shared-memory bank at once, forcing them to take turns | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Base die | The bottom chip of an HBM stack, which passes signals between the memory layers and the processor | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Batch API | An interface for jobs with no reader waiting, typically half price in exchange for results within a day | [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) |
| BF16 | A 16-bit number format with the range of 32-bit floats but fewer digits of precision | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| Blackwell | NVIDIA's 2024 datacentre GPU generation (B200, B300), which added 4-bit floating point and the 72-GPU rack | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| BLAS | Basic Linear Algebra Subprograms: the standard set of vector and matrix routines that tuned libraries implement for each processor | [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) |
| Block scaling | Storing one shared scale for each small block of low-precision numbers, so the scale carries the range | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| Block table | The per-request list mapping logical KV cache blocks to physical ones | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| Block-sparse matrix | A sparse matrix whose non-zero entries come in dense blocks; FlashInfer's unified view of paged KV caches | [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) |
| Break-even volume | The steady token volume above which renting hardware is cheaper than paying a per-token price | [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) |
| Cache breakpoint | A marker in a request that tells the provider where a cacheable prefix ends | [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) |
| Cache salt | An extra value mixed into prefix-cache hashes so that only requests carrying the same value can share entries | [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) |
| Caching allocator | PyTorch keeping freed GPU memory for reuse instead of returning it to the driver | [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md) |
| Calibration set | A small sample of text used to observe a model's behaviour while quantising it | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| Cascade | Trying a cheap model first and escalating to a larger one only if its answer looks unreliable | [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) |
| Checkpoint (training) | A saved copy of everything needed to resume a run: weights, optimiser state, step counter and data position | [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) |
| Chunked prefill | Processing a long prompt a piece per step so that no single step is long | [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) |
| Coalescing | The hardware merging a warp's 32 global-memory accesses into as few 32-byte transactions as possible | [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) |
| Cold start | The delay before a newly started model server can answer, dominated by fetching and loading the weights | [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) |
| Constant folding | Computing at compile time anything that depends only on constants | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Co-packaged optics | Placing the electrical-to-optical converter next to the switch chip to cut signal loss and power | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Collective | A communication operation that a whole group of GPUs performs together | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| Compute-bound | Limited by how fast the chip can do arithmetic | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Context parallelism | Splitting long sequences across GPUs | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Continuous batching | Re-forming the batch after every decode step so finished requests leave and new ones join | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| Copy-on-write | Sharing a memory block between sequences until one needs to change it, then copying | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| Cost per million tokens | Hardware cost per hour divided by tokens produced per hour, scaled to a million; the standard unit of inference cost | [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) |
| `cp.async` | An instruction, from Ampere onward, that starts a copy from global to shared memory without blocking the thread | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Credit-based flow control | A receiver tells the sender how much buffer it has free, and the sender never sends more, so nothing is dropped | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Critical batch size | The batch size at which arithmetic takes as long as reading the weights, so the chip stops being memory-bound | [Inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md) |
| CTA (cooperative thread array) | Another name for a thread block, used in NVIDIA's assembly-level documentation and in CUTLASS | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| cuBLAS | NVIDIA's BLAS library for GPUs, which picks a tuned matrix-multiply kernel for each shape and number format | [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) |
| CUDA graph | A recorded sequence of kernel launches replayed with one call, to avoid per-kernel launch overhead | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| CUDA Tile | NVIDIA's block-level programming model, where code is written per block on tiles and the compiler manages threads | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| Custom HBM | HBM whose base die holds circuits designed by the accelerator maker, such as the memory controller | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| CuTe | The layer of CUTLASS that describes arrangements of data and threads as layouts | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| CuTe DSL | The Python version of the CuTe programming model, part of CUTLASS Python | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| CUTLASS | NVIDIA's open-source toolkit of building blocks for matrix multiplication kernels | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| CXL | Compute Express Link: a standard for attaching extra memory to a server over PCIe wiring, and for pooling it between servers | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| DAC (direct attach copper) | A passive copper cable: almost no power, but only a few metres of reach | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Data parallelism | Giving every GPU a full copy of the model and a different slice of the batch, then averaging their gradients | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
| Data stall | Time the GPU spends waiting for data | [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md) |
| DCQCN | Congestion control for RoCE: switches flag congestion (ECN) and the sending network card slows down | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| DDP | PyTorch's DistributedDataParallel, its implementation of plain data parallelism | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
| Decode | The phase of generation that produces output tokens one step at a time | [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md) |
| Dense and sparse FLOPS | Two ways of quoting peak arithmetic; the sparse figure assumes structured zeros and is typically twice the dense one | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| Direct-to-chip cooling | Liquid piped through cold plates mounted on the hottest components | [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) |
| Disaggregated serving | Running prefill and decode on separate GPUs and sending the KV cache between them | [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) |
| Double buffering | Software pipelining with two shared-memory buffers used alternately | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Draft model | The small, fast model that proposes tokens in speculative decoding | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| DRAM | Memory that stores each bit as charge on a tiny capacitor; dense and cheap, and the basis of DDR, LPDDR, GDDR and HBM | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| Eager execution | Running each operation immediately as its own kernel, as PyTorch does by default | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Early exit | Stopping at an intermediate layer and predicting the token from there when the prediction is already confident | [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) |
| ECMP (equal-cost multi-path) | Choosing one of several equal paths for each flow by hashing its packet header | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Elephant flow | A single very large, long-lived flow; a few of them can overload one path while others sit idle | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Epilogue | The final part of a matrix kernel, which writes the accumulator to global memory, often after a fused operation | [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) |
| Erlang C | A queueing formula for the chance that an arriving request must wait when there are several servers | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| ESUN | An Open Compute Project effort to use Ethernet for scale-up networking | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Execution configuration | The part of a kernel launch that sets the number of blocks and the threads in each | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Expert parallelism | Placing the experts of a mixture-of-experts model on different GPUs and sending each token to the GPU that hosts its expert | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Exponent (floating point) | The bits of a float that say which power of two the number is near; they set the range | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| Exponent bias | The fixed amount subtracted from a float's stored exponent to get the true power of two | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| Fat tree (Clos network) | A way of wiring many small switches in layers so that any two servers have many equal paths between them | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| FlashAttention | An exact attention algorithm that works in tiles held in on-chip memory | [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md) |
| FLOPs | Floating-point operations; a count of arithmetic work (per second, a measure of speed) | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| FP4 | A 4-bit float (E2M1) with only eight magnitudes, usable only with block scaling | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| FP8 | 8-bit floating-point formats (E4M3 and E5M2), used for training arithmetic and for inference | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| Fraction (mantissa) | The bits of a float that hold the digits after the binary point; they set the precision | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| Fragment | One thread's share of a tile, held in its registers in the order a tensor core instruction requires | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| Fragmentation | Memory that is reserved or stranded but holds no useful data | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| FSDP (fully sharded data parallel) | Data parallelism in which each GPU stores only a fraction of the weights, gradients and optimiser state, fetching the rest just before use | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
| GDDR | The DRAM family made for graphics cards; cheaper and simpler to package than HBM, with less bandwidth | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| GEMM | General matrix-matrix multiplication, the standard name for the matrix multiply routine | [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) |
| GGUF | The llama.cpp model file format; quantisation types such as `Q4_K_M` refer to it | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| Global memory | A GPU's main memory (its HBM), visible to every thread | [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) |
| Goodput | The highest request rate at which a set share of requests still meets the latency targets | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| GPTQ | A quantisation method that corrects rounding errors layer by layer using calibration data | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| GPU utilisation (nvidia-smi) | The share of time in which at least one kernel was running; a busy flag, not a measure of capacity used | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| GPUDirect RDMA | Letting a network card read and write GPU memory directly over PCIe, without a copy through host memory | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| GPUDirect Storage | An NVIDIA mechanism that moves file data from storage to GPU memory without passing through CPU memory | [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) |
| Gradient accumulation | Processing a large batch as several micro-batches and adding up their gradients before one optimiser step | [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) |
| Gradient bucket | A group of gradient tensors that DDP sends together as one all-reduce | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
| Grammar compilation time | The time to turn a schema or grammar into the data structures used for masking, paid on first use | [Cost of constrained decoding](hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) |
| Graph break | A point where PyTorch's compiler falls back to ordinary Python, splitting the model into separately compiled pieces | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Graph compiler | Software that captures a model's whole computation as a graph and rewrites it into fewer, faster kernels | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Grid | All the thread blocks created by one kernel launch | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Guard (compiler) | A condition, such as a tensor's shape, under which a compiled graph remains valid; failure triggers recompilation | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Hardware FLOPs utilisation (HFU) | Operations the hardware executed, useful or not, divided by its peak | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| HBM (high-bandwidth memory) | A GPU's main memory, where weights and caches live | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| HBM4 | The HBM generation standardised in 2025, which doubled the data pins per stack to 2,048 | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| HBM4E | The successor to HBM4, with the same 2,048 pins driven faster; entering production around 2027 | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Head-group fusion | Treating the query heads that share one key-value head as extra query rows, so the keys are loaded once | [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) |
| Head-of-line blocking | A long request at the front of a queue delaying every short request behind it | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| Heavy hitter | A cached token that keeps receiving a large share of attention | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| High-bandwidth flash (HBF) | A proposed flash memory packaged like HBM, offering far more capacity at lower write endurance | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| Hopper | NVIDIA's 2022 datacentre GPU generation (H100, H200), which added 8-bit floating point | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| Hybrid bonding | Joining stacked chips by pressing copper pads directly together, with no solder or filler | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| In-flight batching | TensorRT-LLM's name for continuous batching | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| InfiniBand | A network standard designed around RDMA, kept lossless by credit-based flow control | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| In-memory compute | Building arithmetic into the memory array so that weights need not be moved to a separate processor | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| Interactivity | Tokens per second seen by one user, roughly 1 divided by TPOT | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| Interconnect | The wiring and protocol that carries data between chips or between servers | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Inter-token latency (ITL) | The average gap between consecutive output tokens; another name for time per output token | [Inference arithmetic](hardware-engineering/02-inference-optimisation/inference-arithmetic.md) |
| JEDEC | The industry body that publishes memory standards such as HBM4 and DDR5 | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Kernel (GPU) | A function that runs on the GPU, executed once by every thread of a launch | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Kernel replay | Nsight Compute re-running one kernel several times to collect more hardware counters than fit in one pass | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| KV cache | Stored attention keys and values for tokens already processed | [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md) |
| KV cache quantisation | Storing cached keys and values in fewer bits | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| Kyber | NVIDIA's planned 2027 rack design holding 144 GPU packages | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| L2 cache | A mid-sized on-chip memory shared by the whole GPU, holding recently used data | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Lane | A thread's position inside its warp, numbered 0 to 31 | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Latency hiding | Keeping an SM busy by running other warps while one warp waits for memory | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Layout (CuTe) | A shape and stride pair that maps a logical coordinate to an index | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| `ldmatrix` | An instruction that loads a tile from shared memory into registers in the arrangement `mma` expects | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| Leaf and spine | The two layers of a Clos network: leaf switches connect to servers, spine switches connect only to leaves | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Load-balanced scheduling | Splitting long KV caches into chunks so every thread block does a similar amount of work | [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) |
| LoRA multiplexing | Serving many LoRA adapters on one copy of the base model, choosing the adapter for each request | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| Loss scaling | Multiplying the loss by a large factor so that small gradients do not round to zero in 16 bits, then dividing it out before the update | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| Lossless network | A network that does not drop packets for lack of buffer space; links can still fail | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Lottery ticket hypothesis | The claim that a large network contains small sub-networks which could be trained alone to the same accuracy | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| LPU (Language Processing Unit) | Groq's inference chip, which keeps weights in on-chip SRAM and schedules every operation at compile time | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| LPX | NVIDIA's rack of 256 Groq-designed LPUs, sold as a decode accelerator beside GPU racks | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| LRU eviction | Removing the least recently used entry first when a cache is full | [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) |
| Main loop | The loop over the shared dimension of a matrix multiply, loading and multiplying one tile of each input per step | [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) |
| Mask ROM | Read-only memory whose contents are fixed when the chip is manufactured | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| Master weights | A higher-precision copy of the weights, which the optimiser updates so that small updates are not lost | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| Memory bandwidth | How many bytes per second can be moved between main memory and the compute units | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Memory channel | One independent path between a CPU and its memory modules; total bandwidth scales with the number of filled channels | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| Memory coalescing | A warp's memory accesses falling on neighbouring addresses, so that they are served by few transactions | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Memory mapping (mmap) | Letting the operating system present a file as memory, so it loads on demand and is shared between processes | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| Memory-bound | Limited by how fast data can be moved, with arithmetic units waiting | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Micro-batch | A small piece of a batch, used in gradient accumulation and in pipeline parallelism | [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) |
| Microbump | A tiny solder ball joining stacked chips; the current way HBM layers are connected | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Micro-kernel | The small hand-tuned inner routine of a matrix multiply that works on a block held entirely in registers | [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) |
| MIG (Multi-Instance GPU) | Partitioning one NVIDIA GPU into fixed slices, each with its own memory and compute | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| Mixed precision | Doing most arithmetic in 16 or 8 bits while keeping the numerically delicate parts in 32 bits | [Mixed precision training](hardware-engineering/04-training-systems/mixed-precision-training.md) |
| MLA (multi-head latent attention) | An attention design that caches one small vector per token instead of full keys and values | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| MMA (matrix multiply-accumulate) | The tensor core operation $D = A B + C$ on small fixed-size tiles | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| `mmap` | Mapping a file directly into a program's memory so it can be used without copying | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Model FLOPs utilisation (MFU) | Observed tokens per second divided by the tokens per second possible at the chip's peak arithmetic rate | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| Model states | Weights, gradients and optimiser state: the training memory that grows with parameter count | [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md) |
| Model swapping | Loading and unloading whole models on a GPU on demand so that more models are offered than fit at once | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| Model-specific chip | A chip with one model's weights built into its wiring, trading all flexibility for speed | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| MPS (Multi-Process Service) | An NVIDIA mode that lets several processes run on one GPU at the same time without hardware isolation | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| MTTF (mean time to failure) | The average time a job runs before a failure interrupts it | [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) |
| Multi-token prediction | Extra output heads or modules that predict several future tokens at once, used for training or for drafting | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| MX formats (microscaling) | A family of block-scaled formats in which 32 values share one power-of-two scale | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| NaN | "Not a number": the result of an undefined operation, which spreads through every later calculation | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| NAND flash | Storage that keeps data without power; much denser and slower than DRAM, and wears out with writes | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| NCCL | NVIDIA's library that carries out collectives between GPUs | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| NIXL | NVIDIA's library for moving KV caches and other tensors between workers over NVLink, RDMA or TCP | [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) |
| NPU (neural processing unit) | A small, low-power neural-network accelerator built into a laptop or phone chip | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| NUMA | Non-uniform memory access: in a multi-socket machine, each processor reaches its own memory faster than the other's | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| NVFP4 | NVIDIA's 4-bit block format, in which 16 values share an 8-bit float scale | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| NVL72 | NVIDIA's rack design that joins 72 GPUs in one NVLink domain | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| NVLink | NVIDIA's private high-bandwidth link that joins GPUs directly, bypassing PCIe | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| NVSwitch | A switch chip that joins many NVLink connections so every GPU in a group can reach every other at full speed | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| NVTX | NVIDIA's annotation interface for labelling regions of code so they appear on a profiler timeline | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| Occupancy | How many warps are resident on an SM, compared with the maximum the SM can hold | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| On-device inference | Running a model on the user's own phone or laptop instead of a server | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| Online softmax | Computing softmax block by block using running totals | [FlashAttention](hardware-engineering/02-inference-optimisation/flash-attention.md) |
| OpenAI-compatible API | A server that accepts the same request format as OpenAI's API, so existing clients work unchanged | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| Operator fusion | Merging neighbouring operations into one kernel so intermediate results stay on the chip | [Graph compilation and operator fusion](hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md) |
| Oracle router | A hypothetical router with perfect foresight, used as the upper bound when evaluating routers | [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) |
| Orchestration layer | Software such as Dynamo or llm-d that routes requests across many engine instances | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| Oversubscription | The ratio of traffic servers could send to what the network can carry upward; 1:1 means every server can send at full speed at once | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Packing | Laying documents end to end and cutting the stream into fixed-length training windows | [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md) |
| Packing (matmul) | Copying a block of a matrix into a contiguous buffer in the order the inner loop will read it | [Matrix multiplication on accelerators](hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md) |
| Padding (shared memory) | Adding an unused column to a shared-memory tile so that column accesses stop hitting one bank | [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) |
| Page cache | Spare RAM in which the operating system keeps recently read file contents, making a second load much faster | [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) |
| PagedAttention | Storing KV caches in small fixed-size blocks reached through a block table | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| Palettisation | Storing each weight as a short index into a small table of shared values | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| PCIe (PCI Express) | The standard link inside a server that connects the CPU to GPUs, network cards and SSDs | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Pickle | Python's general object-saving format; loading an untrusted pickle file can execute arbitrary code | [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) |
| Pinned memory | Page-locked host memory, from which copies to the GPU are faster | [Data loading and storage](hardware-engineering/04-training-systems/data-loading-and-storage.md) |
| Pipeline bubble | Time that pipeline stages sit idle at the start and end of each batch | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Pipeline parallelism | Cutting the stack of layers into stages that live on different GPUs | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Pointer swizzling | Converting saved references into memory addresses when data is loaded | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Prefill | The phase that processes the whole prompt in one parallel pass and fills the KV cache | [KV caching](hardware-engineering/02-inference-optimisation/kv-caching.md) |
| Prefill-decode interference | A long prompt's prefill stretching a batch step, which delays every request that is decoding in the same batch | [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) |
| Priority Flow Control (PFC) | An Ethernet pause signal a switch sends upstream when a queue fills, used to stop packets being dropped | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Profiler | A tool that records where a program's time or memory goes | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| Prompt caching (prefix caching) | Reusing a stored KV cache for the unchanged beginning of a prompt | [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) |
| Prompt lookup decoding | Drafting by copying from the prompt whatever followed the last few generated tokens there | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| Pruning | Removing weights, neurons, heads or layers that contribute least to a trained model | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| PTQ / QAT | Quantising after training / training with simulated quantisation | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| PTX | NVIDIA's assembly-level language for GPUs, which CUDA C++ compiles to | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| PUE (power usage effectiveness) | Total datacentre energy divided by the energy reaching the IT equipment; 1.0 would mean no overhead | [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) |
| Quantisation | Storing numbers with fewer bits | [Quantisation](hardware-engineering/02-inference-optimisation/quantisation.md) |
| Rack | The cabinet that holds servers in a datacentre; AI racks draw 100 kW or more | [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) |
| Ragged tensor | Variable-length rows packed end to end with no padding, plus an array of start positions | [Attention kernels in practice](hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md) |
| Rail-optimised network | Wiring the Nth network card of every server to the same leaf switches, so same-numbered GPUs are one hop apart | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Rank | One training process, usually one per GPU | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| RDMA (remote direct memory access) | Letting a network card read and write application memory directly, so the operating system never copies the data | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Reduce-scatter | A collective that combines all the buffers and leaves each rank with one block of the result | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| Replica | One running copy of a model server; a fleet scales by adding replicas | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| Re-sharding | Changing how a model is divided across GPUs between prefill and decode | [Multi-GPU inference](hardware-engineering/05-serving-systems/multi-gpu-inference.md) |
| Residual states | Activations, temporary buffers and fragmentation: the training memory that grows with batch size, sequence length and depth | [Training memory accounting](hardware-engineering/04-training-systems/training-memory-accounting.md) |
| Ring all-reduce | An all-reduce in which the ranks form a circle and each passes chunks only to its neighbour | [Collective communication](hardware-engineering/04-training-systems/collective-communication.md) |
| RoCE (RDMA over Converged Ethernet) | RDMA carried inside Ethernet packets; version 2 uses UDP/IP so it can be routed | [Interconnects](hardware-engineering/01-compute-fundamentals/interconnects.md) |
| Roofline model | Estimating speed by comparing time spent on arithmetic with time spent moving data | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Routing (model) | Choosing, before generation, which model should answer a request | [Model routing and cascades](hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md) |
| Row hammer | A fault in which repeatedly reading one row of memory cells disturbs neighbouring rows | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Rubin | NVIDIA's 2026 datacentre GPU generation, with 288 GB of HBM4 per GPU | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| safetensors | A weight file format made of a small JSON header followed by raw tensor bytes, which cannot run code when loaded | [Model file formats and loading](hardware-engineering/05-serving-systems/model-file-formats-and-loading.md) |
| Scalable unit | The repeating building block of a cluster design, such as 32 servers or 8 racks with their leaf switches | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Scale-out network | The larger, multi-level network that joins scale-up groups across a data centre | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Scale-up network | The very fast, small network joining accelerators inside one tightly coupled group, usually a rack | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Sector | The 32-byte unit in which a GPU fetches global memory | [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) |
| Selective recomputation | Recomputing only the activations that are large to store but cheap to recompute, such as the attention internals | [Activation checkpointing and gradient accumulation](hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md) |
| Self time | Time spent in an operation itself, excluding operations it calls | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| Self-speculative decoding | Drafting with part of the target model itself, such as its early layers or extra heads | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| Sequence parallelism | Splitting along the sequence the parts of a layer that tensor parallelism leaves replicated on every GPU | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Serving engine | The program that loads model weights and serves many requests at once, such as vLLM or llama.cpp | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| Shard | One piece of something that has been split up: a rank's share of the model state, or one file of a tokenised dataset | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
| Shared memory (SMEM) | Small, fast scratch memory on each streaming multiprocessor | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Shortest job first | Serving the request expected to finish soonest, which minimises average waiting but can starve long requests | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| Silent data corruption | Hardware returning wrong results without reporting any error | [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) |
| SIMD | Single instruction, multiple data: one CPU instruction applied to a whole vector of numbers at once | [CPU inference](hardware-engineering/01-compute-fundamentals/cpu-inference.md) |
| SIMT (single instruction, multiple threads) | The GPU's execution style: the threads of a warp run the same instruction together, each on its own data | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| SLA (service-level agreement) | A contract that attaches consequences to missing a service-level objective | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| SLI (service-level indicator) | The measured quantity a service is judged on, such as time to first token | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| SLO (service-level objective) | A latency target a service aims to meet, such as time to first token under 500 ms | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| SLO attainment | The share of requests that meet the latency targets | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| SM (streaming multiprocessor) | One of the independent processing units that make up a GPU | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| SOCAMM | A replaceable module of low-power server memory, used beside accelerators | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| Software pipelining | Arranging a loop so that the load for a later step overlaps the computation of the current one | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Sparsity | The fraction of a model's weights that are zero | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| Speculative decoding | Letting a cheap drafter propose several tokens and having the target model check them all in one pass | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| SRAM | Fast memory built from transistors on the processor chip itself; used for caches and, on some inference chips, for weights | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| Stage (pipeline) | One of the shared-memory buffers a pipelined kernel rotates through | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Static scheduling | Deciding at compile time when every operation and data movement happens, so that run time never varies | [Inference-specialised chips](hardware-engineering/06-hardware-landscape/inference-specialised-chips.md) |
| Stride | The distance in memory between the addresses used by neighbouring threads | [Shared memory, bank conflicts and coalescing](hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md) |
| Structured pruning | Removing whole neurons, heads or layers, leaving a smaller dense model | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| Subnormal number | A float smaller than the smallest normal value, stored without the hidden leading 1 | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| Swizzle (shared memory) | An XOR-based rearrangement of data in shared memory that avoids bank conflicts | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Target model | The large model whose output distribution speculative decoding preserves | [Speculative decoding](hardware-engineering/02-inference-optimisation/speculative-decoding.md) |
| TCO (total cost of ownership) | The full hourly cost of hardware: purchase spread over its life, plus power, cooling, building and financing | [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) |
| Tenant | One customer, application or model sharing serving hardware with others | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| Tensor core | A GPU unit specialised for small matrix multiplications | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Tensor FLOP utilisation (TFU) | NVIDIA's counter-based estimate of the share of peak tensor-core throughput a job uses | [Profiling and utilisation](hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md) |
| Tensor map | The description of an array and tile shape that TMA needs, built on the CPU and passed to the kernel | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Tensor memory | A storage area inside each SM on Blackwell GPUs that holds tensor core accumulators | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| Tensor memory (TMEM) | A small dedicated on-chip memory for tensor-core operands, introduced with Blackwell | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| Tensor parallelism | Cutting each layer's matrices across GPUs, so that each GPU computes with only its slice | [Tensor, pipeline and expert parallelism](hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) |
| Thermal throttling | A device slowing its processor to stay within temperature limits, which cuts sustained tokens per second | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| Threadblock | A group of GPU threads that runs together on one SM and shares its shared memory | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Threadblock swizzle | Reordering which output tile each threadblock computes, to reuse data in the L2 cache | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Throughput | Total tokens (or requests) served per second across all users | [Batching and PagedAttention](hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md) |
| Through-silicon via (TSV) | A vertical wire through a silicon chip, used to stack memory layers in HBM | [Memory technology](hardware-engineering/01-compute-fundamentals/memory-technology.md) |
| Tiering | Keeping data on several levels of storage, from small and fast to large and slow, and moving it between them | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| Tile (matrix) | A rectangular piece of a matrix assigned to one thread block, warp or instruction | [Tiling for matrix multiplication](hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md) |
| Time per output token (TPOT) | The average gap between output tokens after the first; also called inter-token latency | [Serving engines compared](hardware-engineering/05-serving-systems/serving-engines-compared.md) |
| Time to first token (TTFT) | The delay between sending a request and receiving the first output token, mostly prefill time | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| Time-slicing | Sharing a GPU by giving each process the whole device in turn | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| Timing side channel | Learning something secret, such as whether another user's prompt was cached, from how long a response takes | [Multi-tenant serving](hardware-engineering/05-serving-systems/multi-tenant-serving.md) |
| TMA (Tensor Memory Accelerator) | Hardware on recent NVIDIA GPUs that copies tiles into shared memory asynchronously | [Swizzling](hardware-engineering/03-gpu-kernels/swizzling.md) |
| Token eviction | Dropping the cached keys and values of tokens judged unlikely to matter again | [KV cache compression and tiering](hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md) |
| Token mask | The set of vocabulary entries allowed at one generation step under a format constraint | [Cost of constrained decoding](hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) |
| Tokens per watt | Generation throughput divided by power drawn; the figure that sets output when a site's power is fixed | [Power and datacentre constraints](hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md) |
| TOPS | Trillions of operations per second, the headline rating of an NPU; it describes arithmetic speed, not memory speed | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| TorchInductor | The default `torch.compile` backend, which generates Triton code for GPUs | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| TPU (Tensor Processing Unit) | Google's line of custom chips for neural-network training and inference | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| Trade ratio | How much ordinary DRAM output is given up per gigabyte of HBM produced; roughly three to four | [Memory roadmap](hardware-engineering/06-hardware-landscape/memory-roadmap.md) |
| Transformer Engine | NVIDIA's name for the software and tensor-core support that picks and scales narrow number formats layer by layer | [NVIDIA GPU generations](hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md) |
| Triton | A Python-embedded kernel language where code is written for a block of elements and the compiler maps it to threads | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| TTL (time to live) | How long a cache entry is kept after it was last used | [Prompt and prefix caching](hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md) |
| TVM | A deep learning compiler that separates a computation from its schedule and targets many kinds of hardware | [Kernel languages](hardware-engineering/03-gpu-kernels/kernel-languages.md) |
| Two's complement | The standard way to store signed integers, in which the top bit counts as negative | [Number formats](hardware-engineering/01-compute-fundamentals/number-formats.md) |
| UALink | An open standard for the GPU-to-GPU scale-up role that NVLink plays, for up to 1,024 accelerators | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Ultra Ethernet | A redesigned RDMA transport for Ethernet from the Ultra Ethernet Consortium, aimed at very large AI networks | [Cluster networking](hardware-engineering/06-hardware-landscape/cluster-networking.md) |
| Unified memory | One pool of memory shared by the CPU and GPU on the same chip, as in Apple silicon | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| Unstructured pruning | Zeroing individual weights anywhere, leaving same-sized matrices with scattered zeros | [Pruning and sparsity](hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md) |
| Utilisation (serving) | The share of time serving hardware spends doing useful work; cost per token scales with its inverse | [Inference economics](hardware-engineering/05-serving-systems/inference-economics.md) |
| Virtual Token Counter | A fair scheduler that tracks tokens served to each client and serves whoever has received least | [Scheduling and service levels](hardware-engineering/05-serving-systems/scheduling-and-service-levels.md) |
| Wafer-scale chip | A processor made from a whole silicon wafer instead of being cut into many small chips | [Other accelerators](hardware-engineering/01-compute-fundamentals/other-accelerators.md) |
| Warp | A group of 32 GPU threads that execute the same instruction together | [GPU architecture and roofline](hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md) |
| Warp divergence | Threads of one warp taking different sides of a branch, so that each side runs with some lanes idle | [CUDA execution model](hardware-engineering/03-gpu-kernels/cuda-execution-model.md) |
| Warp specialisation | Splitting a block's warps into producers that only load data and consumers that only compute | [Asynchronous data movement](hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md) |
| Warpgroup | Four consecutive warps, 128 threads, acting together for a `wgmma` instruction | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| WebGPU | A browser interface to the device's GPU, used to run models inside a web page | [On-device inference](hardware-engineering/05-serving-systems/on-device-inference.md) |
| Weight-stationary | A multi-GPU layout in which each GPU keeps its slice of the weights and activations travel between GPUs | [Multi-GPU inference](hardware-engineering/05-serving-systems/multi-gpu-inference.md) |
| WGMMA | Hopper's warpgroup-wide, asynchronous matrix multiply-accumulate instruction, which reads its inputs from shared memory | [Tensor core instructions](hardware-engineering/03-gpu-kernels/tensor-core-instructions.md) |
| xPyD | Shorthand for a deployment with x prefill workers and y decode workers | [Disaggregated prefill and decode](hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md) |
| Young/Daly interval | The checkpoint interval that wastes the least time: roughly the square root of twice the write time multiplied by the time between failures | [Checkpointing and fault tolerance](hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md) |
| ZeRO | A scheme that removes duplicated model state in data parallelism by sharding the optimiser state, then the gradients, then the weights | [Data parallelism and FSDP](hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md) |
