# Multimodal architectures

## In one sentence

A multimodal LLM handles images, audio or video by turning them into sequences of vectors that sit in the same stream as text tokens, and the designs differ mainly in how that conversion is done and how early the modalities are mixed.

## Why it matters

- Most current LLMs accept images. Many accept audio and video, and some produce speech or images.
- Non-text inputs cost context tokens, sometimes thousands per image. That affects price, speed and how much else fits. See [context window behaviour](context-window-behaviour.md).
- The way an image is tokenised decides what the model can and cannot see: small text, fine detail, exact positions.
- The terms **vision encoder**, **projector**, **early fusion** and **native multimodal** appear in every model card. This note defines them.

## The basic recipe

A transformer does not care what its input vectors represent. It needs a sequence of vectors of the right width. Text gets there through a tokeniser and an [embedding table](../01-foundations/embeddings-and-unembedding.md). Other modalities need their own route.

The standard route for images has three parts:

1. **Encoder.** A vision model turns the image into a grid of feature vectors.
2. **Connector** (also called projector or adapter). A small network maps those vectors to the width the LLM expects, and often reduces their number.
3. **LLM.** The resulting vectors are placed in the input sequence alongside the text embeddings. From there on, the model treats them like any other token.

These image vectors are called **soft tokens**: they occupy positions in the sequence like tokens, but they are continuous vectors, not entries from a vocabulary.

## Building block 1: the Vision Transformer

The **Vision Transformer (ViT)** ([Dosovitskiy et al., 2020](https://arxiv.org/pdf/2010.11929)) made images look like sentences.

1. Cut the image into fixed-size square **patches**, 16 by 16 pixels in the original paper.
2. Flatten each patch and pass it through one linear layer to get a vector.
3. Add position information so the model knows where each patch came from.
4. Feed the sequence to a standard transformer encoder.

The number of patches is the sequence length: height times width divided by the patch area. A 224 by 224 image with 16-pixel patches gives 196.

ViT has less built-in knowledge of images than a convolutional network, so it needed far more training data to match one. The paper used datasets of 14 to 300 million images.

![Animation: a picture cut into 256 patches, passed through a vision encoder and a projector, and placed in front of 12 text tokens](../../visuals/gifs/theory/02-architecture/image-patches-to-tokens.gif)

Animation: an image becoming tokens, with the numbers from Part 1 of [Seeing it in code](#seeing-it-in-code). That code uses 14-pixel patches, so a 224 by 224 image gives 16 × 16 = 256 patches of 588 numbers each; the 16-pixel patches quoted above give 196. A vision encoder and a projector turn each patch into a vector of 4,096 numbers, the language model's width. Joined to 12 text tokens, the model receives 268 tokens in one sequence. The picture and the wording of the question are illustrative. Source: [multimodal_architectures.py](../../visuals/src/theory/02-architecture/multimodal_architectures.py).

## Building block 2: contrastive pretraining

A vision encoder is most useful to an LLM if its features already line up with language. **CLIP** ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)) achieved this.

- It trained an image encoder and a text encoder together on 400 million image and caption pairs from the web.
- The task: given a batch of images and captions, work out which caption belongs to which image.
- This is **contrastive** learning. Matching pairs are pulled together in a shared vector space, and mismatched pairs are pushed apart.

The result is an image encoder whose outputs are organised by meaning in a way that text can address. CLIP could classify images it had never been trained to classify, matching a standard supervised network on ImageNet without using any of its training examples.

**SigLIP** ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343)) replaced CLIP's batch-wide softmax with a simple yes-or-no judgement on each image-text pair. That removes the need to compare across the whole batch and performs better at smaller batch sizes. SigLIP-family encoders are the usual choice in open models: Gemma 3 uses one, and Qwen3-VL uses SigLIP-2.

## Three ways to connect vision to an LLM

![Diagram: three designs side by side, each with the same frozen vision encoder and the same stack of LLM layers. Flamingo turns the image into 64 vectors, which enter from the side through new cross-attention layers. BLIP-2 turns 257 features into 32 vectors that join the text sequence. LLaVA projects all 256 features and puts all of them in the sequence](../../visuals/diagrams/theory/02-architecture/three-vision-connectors.svg)

Diagram: the image as each LLM receives it. Every small yellow square is one image vector, so the areas can be compared. Flamingo keeps them out of the text sequence, and the other two put them in it. LLaVA's 256 is for a 224-pixel image, as in [Seeing it in code](#seeing-it-in-code). Its LLM is frozen at first and trained only in the second stage. The 32 text tokens are made up. Source: [multimodal_architectures_diagrams.py](../../visuals/src/theory/02-architecture/multimodal_architectures_diagrams.py).

### A. Cross-attention into a frozen LLM

**Flamingo** ([Alayrac et al., 2022](https://arxiv.org/pdf/2204.14198)) kept a pretrained vision encoder and a pretrained LLM frozen and added two new parts:

- A **Perceiver Resampler** that turns any number of image or video features into a fixed 64 visual vectors.
- New **gated cross-attention** layers inserted between the LLM's existing layers. Text tokens attend to the visual vectors through these.

The image never enters the token sequence. It is consulted from the side. The new layers were set up to start as a no-op, so the frozen LLM's behaviour was preserved at the beginning of training.

### B. A query network

**BLIP-2** ([Li et al., 2023](https://arxiv.org/pdf/2301.12597)) also froze both models. Its connector, the **Q-Former**, is a small transformer of 188 million parameters with 32 learnable query vectors. The queries attend to the image features and come out as 32 vectors that are fed to the LLM as soft tokens.

That is a strong compression: 257 feature vectors from the encoder become 32.

### C. A plain projection

**LLaVA** ([Liu et al., 2023](https://arxiv.org/pdf/2304.08485)) took the simplest option. It passed every patch feature from a CLIP encoder through a single trainable linear layer and put them all in the sequence.

Training had two stages:

1. **Alignment.** Freeze the encoder and the LLM. Train only the projection, so that image features land in a region of embedding space the LLM can interpret.
2. **Fine-tuning.** Keep the encoder frozen. Train the projection and the LLM together on instruction-following data.

The follow-up, [LLaVA-1.5](https://arxiv.org/abs/2310.03744), swapped the linear layer for a small MLP and a higher-resolution encoder, and trained in about a day on eight GPUs with 1.2 million examples. Its authors called the simple connector "surprisingly powerful and data-efficient".

### Which one won

The projection approach became the default for open models. The reasons are practical: no changes inside the LLM, nothing new to design, and image tokens reuse every existing optimisation, including the KV cache.

Its cost is token count. Compressing connectors like the Q-Former save context but can discard detail. Most current models take a middle path: project every patch, then merge neighbouring ones.

| Approach | Image enters as | Tokens per image | LLM changed? | Example |
|---|---|---|---|---|
| Cross-attention | Side input | 0 in the sequence | New layers added | Flamingo |
| Query network | Soft tokens | Small, fixed (32) | No | BLIP-2 |
| Projection | Soft tokens | One per patch, or per merged group | No | LLaVA, Qwen-VL, Gemma |

## Resolution and token count

A fixed low resolution is the main weakness of the early designs. A 224-pixel image cannot show small print.

Three techniques raise the usable resolution.

- **Tiling.** Cut a large image into crops, encode each at the encoder's native size, and include all of them. Gemma 3 calls its version Pan and Scan. Its encoder works at 896 by 896 and condenses each crop to 256 vectors ([Gemma 3 report](https://arxiv.org/pdf/2503.19786)).
- **Native dynamic resolution.** Let the encoder accept any image size and emit a variable number of tokens. [Qwen2-VL](https://arxiv.org/pdf/2409.12191) does this by replacing the encoder's fixed position embeddings with a two-dimensional form of [RoPE](positional-encoding.md).
- **Merging.** After encoding, combine each 2 by 2 block of neighbouring patch vectors into one. Qwen2-VL does this with a small MLP, cutting the count by four.

Position inside the LLM needs care too. Text has one dimension of position. An image has two and a video three. Qwen2-VL splits the rotary position signal into time, height and width components so that the LLM knows the layout of the patches.

Many models expose the trade-off as a setting. Gemma 4 offers a choice of maximum vision tokens per image: 70, 140, 280, 560 or 1,120 ([Gemma 4 report](https://arxiv.org/pdf/2607.02770)).

## Video

Video is a sequence of images plus time, and the difficulty is volume.

- Frames are sampled sparsely. Qwen2-VL sampled two frames per second in training.
- Adjacent frames are merged, and frame resolution is reduced as the video gets longer. Qwen2-VL capped each video at 16,384 tokens.
- The model must know **when** each frame occurred. [Qwen3-VL](https://arxiv.org/html/2511.21631) moved from encoding time in position indices to writing a text timestamp, such as "<3.0 seconds>", before each frame group. Its report says the earlier scheme produced very large, sparse position values on long videos, which hurt understanding.

Qwen3-VL also feeds visual features from several depths of the vision encoder into the first few LLM layers, so that fine detail and high-level content are both available.

## Audio

### Understanding speech

**Whisper** ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)) is the reference speech recogniser: an [encoder-decoder](encoder-decoder-models.md) transformer trained on 680,000 hours of audio with transcripts gathered from the web. Its encoder, or one like it, is a common audio front end for LLMs.

Audio is first converted to a **spectrogram**, a picture of how much energy is present at each pitch over time. An encoder then downsamples it to a manageable token rate. Two published rates from 2026 models:

- Qwen3.8-Omni's audio encoder emits 6.25 tokens per second, one per 160 ms ([Qwen Team, 2026](https://arxiv.org/pdf/2609.25611)).
- Gemma 4's 12B model takes raw audio in 40 ms chunks, 25 per second.

### Producing speech

Text output can be passed to a separate speech synthesiser, but that adds delay and loses tone. Native speech output needs audio as tokens.

A **neural audio codec** compresses audio into a small number of discrete tokens per second, from which a decoder can rebuild the waveform. The LLM, or a companion model, predicts those tokens.

Two designs:

- **Moshi** ([Défossez et al., 2024](https://arxiv.org/abs/2410.00037)) models the user's speech and its own speech as two parallel token streams. Neither side has to wait for a turn, so interruptions and overlap work naturally. It also predicts the text of what it is about to say just ahead of the audio, which improved the quality of its speech. Theoretical latency is 160 ms.
- **Thinker and Talker.** Qwen's omni models split the work ([Qwen2.5-Omni report](https://arxiv.org/abs/2503.20215)). The Thinker is the LLM that understands all inputs and writes text. The Talker is a second autoregressive model that takes the Thinker's hidden representations and produces audio tokens.

## Discrete tokens and early fusion

The designs so far bolt an encoder onto a text model. The alternative is to make everything a token from the start.

### Vector quantisation

A **VQ-VAE** ([van den Oord, Vinyals and Kavukcuoglu, 2017](https://arxiv.org/abs/1711.00937)) learns a **codebook**: a fixed list of vectors. An encoder turns an image into a grid of vectors, and each is replaced by the index of its nearest codebook entry. The image becomes a grid of integers, which is exactly what a language model's vocabulary is made of. A decoder turns the integers back into pixels.

![Diagram: a small picture cut into 6 by 6 patches becomes 36 vectors, then a grid of 36 numbers from 0 to 7, then a rougher version of the picture. One patch is followed through. Its vector is compared with all eight entries of the codebook, entry 5 is the nearest at a distance of 0.09, and the number 5 is kept](../../visuals/diagrams/theory/02-architecture/vq-codebook.svg)

Diagram: one patch followed all the way through (yellow). Its vector is closest to entry 5, so 5 is all that is kept of it. The rebuilt picture is rougher because all 36 patches share eight entries. This is a real calculation on a made-up picture, and the brightness of each quarter of a patch stands in for a trained encoder. Chameleon's codebook has 8,192 entries. Source: [multimodal_architectures_diagrams.py](../../visuals/src/theory/02-architecture/multimodal_architectures_diagrams.py).

### Chameleon

[Chameleon](https://arxiv.org/pdf/2405.09818) (Meta, 2024) applied this fully.

- A 512 by 512 image becomes 1,024 discrete tokens from a codebook of 8,192.
- Those token ids are added to the vocabulary. One transformer is trained on interleaved text and image tokens with the ordinary next-token objective.
- Because image tokens are in the output vocabulary, the model can **generate** images as well as read them.

The paper is candid about two costs. Training became unstable at scale and needed changes to normalisation to fix. And the tokeniser loses detail: it reconstructs images containing a lot of text poorly, which limits reading text from images.

### What "early fusion" means now

**Early fusion** means the modalities are mixed from the first layer and trained together, as opposed to **late fusion**, where a finished text model has an encoder attached afterwards. A [2026 survey](https://aclanthology.org/2026.findings-emnlp.220/) describes the field's shift from late fusion towards such "native" designs, while noting that the design space is not yet well defined.

The term is used loosely. [Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) is described as early fusion and jointly pretrained on text, image and video, yet it still uses a separate vision encoder. So "early fusion" today usually means "trained jointly from the start", not "no encoder".

Gemma 4's 12B model goes furthest in the open: it is **encoder-free**. A 550 million parameter vision encoder is replaced by a single 35 million parameter matrix that projects raw 48 by 48 pixel patches straight into the model, and raw audio chunks are projected the same way.

![Diagram: three routes from one image to an LLM. A vision encoder and a connector give vectors. An encoder and a codebook give token numbers. A single matrix applied to 48 by 48 pixel patches gives vectors with no encoder at all. Two bars below compare Gemma 4's 550 million parameter vision encoder with the 35 million parameter matrix that replaces it](../../visuals/diagrams/theory/02-architecture/three-routes-for-pixels.svg)

Diagram: the third route skips the encoder, and one matrix does its job (yellow). The two bars are to scale: the matrix has about a sixteenth of the encoder's parameters (my arithmetic). Nothing else in the picture is to scale. The shades of the vectors are made up, and the three token numbers are from the output of the code below. Source: [multimodal_architectures_diagrams.py](../../visuals/src/theory/02-architecture/multimodal_architectures_diagrams.py).

| | Soft tokens from an encoder | Discrete tokens (VQ) | Encoder-free patches |
|---|---|---|---|
| Input detail | High | Limited by the codebook | High |
| Can generate the modality | No, needs a separate decoder | Yes | No |
| Extra components | Encoder and connector | Tokeniser and decoder | One projection |
| Relies on pretrained vision features | Yes | No | No |
| Examples | LLaVA, Qwen3-VL, Gemma 3 | Chameleon | Gemma 4 12B |

## Seeing it in code

Part 1 builds soft tokens the LLaVA way. Part 2 counts context tokens for different inputs. Part 3 shows vector quantisation.

```python
import numpy as np

rng = np.random.default_rng(0)

# Part 1: turn an image into "soft tokens" the LLaVA way.
H = W = 224; P = 14; d_vision = 1024; d_model = 4096
image = rng.random((H, W, 3))                        # stand-in for a real picture

patches = image.reshape(H // P, P, W // P, P, 3).swapaxes(1, 2).reshape(-1, P * P * 3)
print("Part 1: image -> patches -> soft tokens")
print(f"  image {image.shape} -> {patches.shape[0]} patches of {patches.shape[1]} numbers each")

vision_encoder = rng.normal(size=(P * P * 3, d_vision)) * 0.01   # stand-in for a ViT
projector = rng.normal(size=(d_vision, d_model)) * 0.01          # the trained connector
image_tokens = patches @ vision_encoder @ projector
text_tokens = rng.normal(size=(12, d_model))                     # 12 embedded text tokens
sequence = np.concatenate([image_tokens, text_tokens])
print(f"  image tokens {image_tokens.shape} + text tokens {text_tokens.shape} -> LLM input {sequence.shape}")

# Part 2: how many tokens does an input cost?
def image_tokens_for(h, w, patch, merge):
    return (h // patch) * (w // patch) // (merge * merge)

print("\nPart 2: context tokens used")
for name, h, w, patch, merge in [
    ("224 x 224, patch 14, no merging", 224, 224, 14, 1),
    ("336 x 336, patch 14, no merging", 336, 336, 14, 1),
    ("896 x 896, patch 14, 4 x 4 pooling", 896, 896, 14, 4),
    ("1344 x 1008, patch 14, 2 x 2 merging", 1344, 1008, 14, 2),
]:
    print(f"  {name:<38} {image_tokens_for(h, w, patch, merge):>6,} tokens")
frames = 60 * 2                                       # one minute at 2 frames per second
per_frame = image_tokens_for(448, 448, 14, 2) // 2    # frame pairs share tokens
print(f"  {'1 minute of video, 2 fps, 448 x 448':<38} {frames * per_frame:>6,} tokens")
for rate in (6.25, 25):
    print(f"  {'1 minute of audio, ' + str(rate) + ' tokens/s':<38} {int(60 * rate):>6,} tokens")

# Part 3: discrete image tokens by vector quantisation.
codebook = rng.normal(size=(8192, 16))                # 8,192 learned code vectors
latents = rng.normal(size=(32 * 32, 16))              # encoder output: a 32 x 32 grid
dist = (latents**2).sum(1, keepdims=True) - 2 * latents @ codebook.T + (codebook**2).sum(1)
ids = dist.argmin(axis=1)                             # nearest code for each grid cell
print("\nPart 3: vector quantisation")
print(f"  {latents.shape[0]} latent vectors -> {ids.shape[0]} token ids, e.g. {ids[:6].tolist()}")
print(f"  bits per image: {ids.shape[0]} x log2(8192) = {ids.shape[0] * 13:,} "
      f"(raw 512 x 512 RGB is {512 * 512 * 24:,})")
```

Output:

```text
Part 1: image -> patches -> soft tokens
  image (224, 224, 3) -> 256 patches of 588 numbers each
  image tokens (256, 4096) + text tokens (12, 4096) -> LLM input (268, 4096)

Part 2: context tokens used
  224 x 224, patch 14, no merging           256 tokens
  336 x 336, patch 14, no merging           576 tokens
  896 x 896, patch 14, 4 x 4 pooling        256 tokens
  1344 x 1008, patch 14, 2 x 2 merging    1,728 tokens
  1 minute of video, 2 fps, 448 x 448    15,360 tokens
  1 minute of audio, 6.25 tokens/s          375 tokens
  1 minute of audio, 25 tokens/s          1,500 tokens

Part 3: vector quantisation
  1024 latent vectors -> 1024 token ids, e.g. [2821, 451, 3104, 413, 920, 4182]
  bits per image: 1024 x log2(8192) = 13,312 (raw 512 x 512 RGB is 6,291,456)
```

Walking through it:

1. The `reshape` and `swapaxes` line cuts the image into a 16 by 16 grid of patches and flattens each to 588 numbers (14 × 14 pixels × 3 colours).
2. `vision_encoder` stands in for a ViT. A real one is a deep transformer, but the shape of the result is the same: one vector per patch.
3. `projector` is the connector: one matrix mapping vision width to LLM width. In LLaVA's first training stage, this is the only thing trained.
4. `np.concatenate` is the whole of "multimodal input": 256 image vectors followed by 12 text vectors, 268 positions in all. The LLM sees one sequence.
5. Part 2 shows how fast tokens add up. Raising resolution from 224 to 336 more than doubles the count. Pooling brings an 896-pixel image back to 256. A large image with 2 by 2 merging still costs 1,728.
6. A minute of video at two frames per second costs about 15,000 tokens under these settings. A minute of audio costs a few hundred to 1,500. The video and merging settings are illustrative, in the style of Qwen2-VL, not its exact configuration.
7. Part 3 finds the nearest codebook vector for each of 1,024 latent vectors. The image is now 1,024 integers.
8. The last line shows why discrete tokens lose detail: 13,312 bits stand in for over 6 million bits of raw pixels. The decoder has to invent whatever was not kept.

The encoder and projector here are random matrices, so the tokens mean nothing. The point is the shapes and counts.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| More tokens per image | Fine detail, small text | Context, latency and price |
| Compressing connector | Few tokens | Detail lost before the LLM sees it |
| Frozen encoder | Cheap training; keeps pretrained features | Encoder cannot adapt to what the LLM needs |
| Joint training from scratch | Deeper integration | Much more data and compute; stability problems |
| Discrete image tokens | Can generate images in the same model | Lossy; weak on text in images |
| Native speech output | Low delay; keeps tone | More complex model and serving |

## Common confusions

- **"The LLM looks at the image."** It receives a sequence of vectors produced from the image. What the encoder and connector drop, the LLM never sees.
- **"Image tokens are tokens from the vocabulary."** In most models they are soft tokens: continuous vectors with no vocabulary entry. Only discrete-token designs like Chameleon have image entries in the vocabulary.
- **"Multimodal input means multimodal output."** Most models read images and write only text. Generating images or speech needs discrete tokens or a separate decoder.
- **"CLIP is a multimodal LLM."** CLIP scores how well an image and a caption match. It cannot generate text. It supplies the vision encoder for models that can.
- **"Early fusion means there is no vision encoder."** Usually it means joint training from the start. Llama 4 is called early fusion and has a vision encoder.
- **"Higher resolution is always better."** It costs tokens, and long inputs bring their own accuracy problems.
- **"Video understanding means the model sees every frame."** Frames are sampled, typically a few per second or fewer, and then merged.

## Related concepts

- [Embeddings](../01-foundations/embeddings-and-unembedding.md): the shared vector space the other modalities are mapped into.
- [Self-attention](self-attention.md): the mechanism that mixes image and text tokens once they are in one sequence.
- [Positional encoding](positional-encoding.md): RoPE and its two- and three-dimensional extensions.
- [Encoder-decoder models](encoder-decoder-models.md): the family Whisper and vision encoders belong to.
- [Context window behaviour](context-window-behaviour.md): what thousands of image tokens do to the rest of the prompt.
- [Model anatomy case studies](model-anatomy-case-studies.md): full model designs, including their multimodal parts.
- [Alternative sequence models](alternative-sequence-models.md): diffusion, the usual method for generating images.

## Sources

- Dosovitskiy et al. (2020), [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/pdf/2010.11929)
- Radford et al. (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (CLIP)
- Zhai et al. (2023), [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) (SigLIP)
- Alayrac et al. (2022), [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/pdf/2204.14198)
- Li et al. (2023), [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/pdf/2301.12597)
- Liu et al. (2023), [Visual Instruction Tuning](https://arxiv.org/pdf/2304.08485) (LLaVA)
- Liu et al. (2024), [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) (LLaVA-1.5)
- Radford et al. (2022), [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) (Whisper)
- van den Oord, Vinyals and Kavukcuoglu (2017), [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) (VQ-VAE)
- Chameleon Team (2024), [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/pdf/2405.09818)
- Wang et al. (2024), [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/pdf/2409.12191)
- Qwen Team (2025), [Qwen3-VL Technical Report](https://arxiv.org/html/2511.21631)
- Défossez et al. (2024), [Moshi: a speech-text foundation model for real-time dialogue](https://arxiv.org/abs/2410.00037)
- Xu et al. (2025), [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215)
- Qwen Team (2026), [Qwen3.8-Omni: Towards Native Omni-Modal Agents](https://arxiv.org/pdf/2609.25611)
- Gemma Team (2025), [Gemma 3 Technical Report](https://arxiv.org/pdf/2503.19786)
- Gemma Team (2026), [Gemma 4 Technical Report](https://arxiv.org/pdf/2607.02770)
- Meta (2025), [The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- An et al. (2026), [Toward Native Multimodal Modeling: A Roadmap](https://aclanthology.org/2026.findings-emnlp.220/)
