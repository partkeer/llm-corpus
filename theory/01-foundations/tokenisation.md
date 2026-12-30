# Tokenisation

## In one sentence

Tokenisation chops text into small pieces called tokens and replaces each piece with an integer, because a neural network can only work with numbers.

## Why it matters

- The model never sees letters or words. It sees a list of integers such as `[15496, 995]`.
- The choice of pieces sets the vocabulary size, the length of every sequence, and therefore the cost of running the model.
- Odd model behaviour, such as trouble counting letters in a word, often traces back to how the text was split.

## The three options

| Split by | Vocabulary | Sequence length | Main problem |
|---|---|---|---|
| Word | Very large | Short | Unknown words map to a catch-all `<unk>` token |
| Character | Tiny | Very long | Each piece carries little meaning |
| Subword | Medium, chosen in advance | Medium | Needs a training step to learn the pieces |

The [Hugging Face tokeniser summary](https://huggingface.co/docs/transformers/tokenizer_summary) describes these trade-offs. Subword tokenisation keeps common words whole and breaks rare words into known parts, and it is what modern LLMs use.

![Diagram: the sentence "The cat is untrainable" cut in three ways on the same scale. Whole words give 4 pieces, with "untrainable" replaced by an unknown-word token. Single characters give 22 pieces. Subwords give 6, with "untrainable" as "un", "train" and "able"](../../visuals/diagrams/theory/01-foundations/one-sentence-three-splits.svg)

Diagram: follow the rare word (yellow) down the page. Whole words lose it, single characters spell it out in many tiny pieces, and subwords keep it in three familiar parts. The word split assumes a vocabulary that lacks "untrainable". The subwords are those of the [Llama 3 tokeniser](https://huggingface.co/NousResearch/Meta-Llama-3-8B-Instruct/blob/main/tokenizer.json). A space (␣) counts with the word after it, except in the character row. Source: [tokenisation_diagrams.py](../../visuals/src/theory/01-foundations/tokenisation_diagrams.py).

## How byte-pair encoding (BPE) works

BPE is the most common subword method. It was adapted for language models in [Sennrich et al. (2016)](https://arxiv.org/pdf/1508.07909).

Training the tokeniser:

1. Start with a vocabulary of single characters. Every word is a sequence of characters.
2. Count how often each adjacent pair of symbols occurs in the training text.
3. Merge the most frequent pair into a new symbol, everywhere it occurs.
4. Repeat steps 2 and 3 until the vocabulary reaches the target size.

The number of merges is the only setting. The final vocabulary size is the starting alphabet plus the number of merges.

A tiny example. Suppose the training text contains `low` 6 times, `lowest` twice, `widest` 3 times and `oldest` 4 times:

| Step | Most frequent pair (count) | New symbol | `lowest` becomes |
|---|---|---|---|
| 0 | | | `l o w e s t` |
| 1 | `e` + `s` (9) | `es` | `l o w es t` |
| 2 | `es` + `t` (9) | `est` | `l o w est` |
| 3 | `l` + `o` (8) | `lo` | `lo w est` |
| 4 | `lo` + `w` (8) | `low` | `low est` |

After four merges, `lowest` is two tokens, `low` and `est`. Nothing told the algorithm about English suffixes. It found `est` purely because those letters often appear together.

![Animation: four training words drawn as rows of letter boxes, with the most frequent neighbouring pair glued into one box four times over](../../visuals/gifs/theory/01-foundations/bpe-merges.gif)

Animation: the four merges in the table. Each row is one training word with its count. A pair's count is the sum of the counts of the words that contain it, so `e` + `s` scores 2 + 3 + 4 = 9. Every occurrence of the winning pair is glued into one symbol, and the new symbol joins the vocabulary. After `es`, `est`, `lo` and `low`, the word `lowest` is two pieces. Source: [tokenisation.py](../../visuals/src/theory/01-foundations/tokenisation.py).

Using the tokeniser:

1. Split the new text into base symbols.
2. Apply the learned merges in the order they were learned.
3. Look up each resulting piece in the vocabulary to get its integer ID.

Because the merges are fixed, any new word can be segmented, even one never seen in training.

## Byte-level BPE

Starting from characters still leaves a gap: what about a character never seen in training, such as a rare emoji?

- Byte-level BPE starts from the 256 possible byte values instead of characters.
- Any text is a sequence of bytes, so nothing is ever out of vocabulary.
- GPT-2 uses 50,257 tokens: 256 byte tokens, 50,000 merges and one end-of-text token, as set out in the [Hugging Face summary](https://huggingface.co/docs/transformers/tokenizer_summary).

OpenAI's [tiktoken library](https://github.com/openai/tiktoken) implements this family. Its README notes that BPE is reversible and lossless, works on text outside the training data, and averages about 4 bytes per token in practice.

## Other subword methods

| Method | How pieces are chosen | Used by |
|---|---|---|
| BPE | Merge the most frequent adjacent pair | GPT family, Llama, Gemma, Qwen |
| WordPiece | Merge the pair with the highest score = freq(pair) / (freq(first) × freq(second)) | BERT family |
| Unigram | Start with many candidates and remove the ones whose loss matters least | T5, Pegasus |

The scores and model lists are from the [Hugging Face summary](https://huggingface.co/docs/transformers/tokenizer_summary). WordPiece favours pairs that occur together more often than chance would predict, not simply the most frequent pair.

## SentencePiece

[SentencePiece (Kudo and Richardson, 2018)](https://arxiv.org/pdf/1808.06226) is a library, not a separate algorithm. It implements both BPE and Unigram.

- It trains directly on raw sentences, with no need to split into words first. This helps for languages without spaces.
- It treats a space as an ordinary symbol, written `▁`, so the original text can be rebuilt exactly.
- The vocabulary size is fixed up front.

The original [LLaMA paper](https://arxiv.org/pdf/2302.13971) uses BPE through SentencePiece, and falls back to raw bytes for unknown characters.

## Common confusions

- **A token is not a word.** Common words are often one token. Rare words become several.
- **Tokenisers are not interchangeable.** A model only understands the IDs of the tokeniser it was trained with.
- **Token counts drive cost and limits.** Context windows and API prices are measured in tokens, not characters.
- **Special tokens are extra entries.** Markers such as end-of-text or chat-role tags are added to the vocabulary by hand, not learned by merging.

## Related concepts

- [Transformer overview](../02-architecture/transformer-overview.md): what happens to token IDs next.
- [Decoding and sampling](../04-generation/decoding-and-sampling.md): how the model picks the next token ID.
- [Intrinsic metrics](../07-evaluation/intrinsic-metrics.md): why per-token perplexity cannot be compared across tokenisers

## Sources

- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/pdf/1508.07909) (Sennrich, Haddow, Birch, 2016)
- [SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer](https://arxiv.org/pdf/1808.06226) (Kudo, Richardson, 2018)
- [Tokenization algorithms, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/tokenizer_summary)
- [tiktoken](https://github.com/openai/tiktoken) (OpenAI)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
