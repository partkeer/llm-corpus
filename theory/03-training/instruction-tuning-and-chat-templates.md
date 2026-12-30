# Instruction tuning and chat templates

## In one sentence

Instruction tuning fine-tunes a text-continuing model on examples of requests and good responses so that it answers rather than merely continues, and a chat template is the exact text format, with special marker tokens, that tells the model who said what.

## Why it matters

- A freshly pretrained model is an autocomplete engine. Ask it a question and it may reply with more questions, because that is a plausible continuation.
- Instruction tuning is the step that turns it into an assistant.
- The chat template is the interface between an application and the model. Using the wrong one is among the most common causes of a model behaving badly.

## From continuing text to following instructions

Pretraining teaches one skill: predict the next token (see [The language modelling objective](../01-foundations/language-modelling-objective.md)).

Instruction tuning keeps that objective and changes the data. The model is shown many examples shaped like this:

```
[an instruction or question]
[a good response]
```

Having seen enough of them, it learns the general pattern: when text looks like a request, the likely continuation is a helpful answer.

The method is ordinary supervised fine-tuning (often shortened to SFT). Nothing about the architecture or loss changes.

### The evidence that it generalises

[FLAN (Wei et al., 2021)](https://arxiv.org/pdf/2109.01652) tested whether a model tuned on some tasks would follow instructions for tasks it had never seen.

1. They took 62 existing datasets, grouped into 12 task types.
2. For each dataset they wrote ten different instruction wordings.
3. They fine-tuned a 137-billion-parameter model on the mix, holding out entire task types for testing.

Results:

- With no examples in the prompt, the tuned model beat GPT-3 175B on 20 of 25 datasets.
- More task types in training gave better results on held-out ones, with no sign of levelling off.
- **Scale mattered.** Instruction tuning helped the largest models but hurt held-out performance for models of 8 billion parameters and below. The authors suggest small models spend all their capacity on the training tasks themselves.

## Where the examples come from

| Source | How | Example |
|---|---|---|
| Existing datasets, reworded | Wrap labelled data in instruction templates | [FLAN](https://arxiv.org/pdf/2109.01652): 62 datasets |
| Human-written demonstrations | Pay people to write prompts and ideal answers | [InstructGPT](https://arxiv.org/pdf/2203.02155): about 13,000 training prompts from about 40 contractors |
| Model-generated | Have a strong model write instructions and answers, then filter | [Self-Instruct](https://arxiv.org/pdf/2212.10560): 175 seed tasks grown into over 52,000 instructions |

Model-generated data is cheap but noisy. In Self-Instruct's own quality check, only 54% of sampled examples were fully valid. Training on them still improved the model substantially. More on this in [Distillation and synthetic data](distillation-and-synthetic-data.md).

A notable detail from [InstructGPT](https://arxiv.org/pdf/2203.02155): its 1.3-billion-parameter tuned model was preferred by human raters over the untuned 175-billion-parameter GPT-3. Tuning on the right data outweighed a hundredfold difference in size.

## From single instructions to conversations

A chat has structure that plain text lacks:

- Several speakers: the system (the developer's standing instructions), the user and the assistant.
- Turn boundaries: where one message ends and the next begins.

The model takes a single flat sequence of tokens. The conversation has to be flattened into that, with markers that preserve the structure.

## Chat templates

A **chat template** is the recipe for that flattening. In the words of the [Hugging Face documentation](https://huggingface.co/docs/transformers/chat_templating), it converts a list of messages, each with a `role` and `content`, into one token sequence, usually with control tokens that mark the structure.

### Special tokens

The markers are **special tokens**: single entries in the vocabulary reserved for structure, which never arise from ordinary text.

[Llama 3's](https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/) set:

| Token | Meaning |
|---|---|
| `<\|begin_of_text\|>` | Start of the whole prompt |
| `<\|start_header_id\|>` … `<\|end_header_id\|>` | Encloses the role of the next message: `system`, `user` or `assistant` |
| `<\|eot_id\|>` | End of a message ("end of turn") |
| `<\|end_of_text\|>` | End of the sequence; generation stops |

### A template in code

```python
def render_llama3(messages, add_generation_prompt=True):
    text = "<|begin_of_text|>"                                   # start of the whole prompt
    for m in messages:
        text += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n"   # who is speaking
        text += m["content"] + "<|eot_id|>"                      # what they said, then end-of-turn
    if add_generation_prompt:
        text += "<|start_header_id|>assistant<|end_header_id|>\n\n"      # cue: the assistant speaks next
    return text

chat = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is France's capital?"},
]
print(render_llama3(chat))
```

Output:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is France's capital?<|eot_id|><|start_header_id|>assistant<|end_header_id|>


```

Walking through it:

1. **Start marker.** One token opens the prompt.
2. **Each message** becomes a role header, a blank line, the content and an end-of-turn token.
3. **The generation prompt.** The text ends with an assistant header and nothing after it. This is the cue. The most likely continuation of that text is an assistant reply.
4. **Stopping.** The model writes its answer and then produces `<|eot_id|>` itself, because every assistant message in its training data ended that way. The serving software watches for that token and stops.

This is a simplified version of the real template, which lives in the model's tokeniser files. In practice you call the library's `apply_chat_template` rather than writing this by hand.

### Formats differ between models

| Family | A user turn looks like | Source |
|---|---|---|
| ChatML | `<\|im_start\|>user` … `<\|im_end\|>` | [OpenAI ChatML document](https://github.com/openai/openai-python/blob/v0.28.1/chatml.md) |
| Llama 3 | `<\|start_header_id\|>user<\|end_header_id\|>` … `<\|eot_id\|>` | [Meta's Llama 3 prompt format](https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/) |
| Mistral 7B Instruct | `[INST]` … `[/INST]` | [Hugging Face documentation](https://huggingface.co/docs/transformers/chat_templating) |
| Zephyr | `<\|user\|>` … `</s>` | [Hugging Face documentation](https://huggingface.co/docs/transformers/chat_templating) |

None is better in principle. What matters is that inference uses the same format the model was tuned on. A mismatched format raises no error: the model simply sees text unlike its training data and tends to answer worse.

## How the training loss is applied

During instruction tuning the whole formatted conversation is fed in, but there is a choice about which tokens count towards the loss.

| Option | Loss computed on | Effect |
|---|---|---|
| Full sequence | Every token | The model also learns to predict user messages |
| Assistant only | Assistant replies only; system and user tokens are masked out | The model learns to respond, not to imitate users |

The second is a standard option in fine-tuning libraries, for example `assistant_only_loss` in [Hugging Face's SFT trainer](https://huggingface.co/docs/trl/sft_trainer).

Either way, the model still **reads** every token. Masking only removes those positions from the average loss.

![Diagram: a system message, a user message and an assistant reply written out as 33 Llama 3 tokens, with a bar under every token. The bar says "read, not counted in the loss" everywhere except under the words of the reply and the end-of-turn token after them](../../visuals/diagrams/theory/03-training/template-and-loss-mask.svg)

Diagram: a short chat in the Llama 3 format, trained with the second option. The model reads all 33 tokens, but only 6 count towards the loss: the reply, and the `<|eot_id|>` that ends it (yellow). Counting that last token is how the model learns to stop. The assistant header is not counted, as in [TRL's training template for Llama 3](https://github.com/huggingface/trl/blob/main/trl/chat_templates/llama3_training.jinja). Source: [instruction_tuning_and_chat_templates_diagrams.py](../../visuals/src/theory/03-training/instruction_tuning_and_chat_templates_diagrams.py).

## Why roles matter for safety

The [ChatML document](https://github.com/openai/openai-python/blob/v0.28.1/chatml.md) makes a comparison with SQL injection. If instructions and user text are simply joined into one string, a user can type text that looks like instructions.

Role markers make the source of each piece of text explicit. That gives the model a basis for treating developer instructions differently from user input.

It is a mitigation, not a guarantee. Models can still be talked into ignoring their system message.

## Trade-offs

| Choice | Benefit | Cost |
|---|---|---|
| Human-written data | High quality | Slow and expensive; reflects the writers' views |
| Model-generated data | Cheap and plentiful | Errors and a narrower style |
| Many task types | Better generalisation to new instructions | More data to gather |
| Heavy instruction tuning | Reliable assistant behaviour | Can erode abilities not represented in the tuning data (see [Catastrophic forgetting](catastrophic-forgetting.md)) |

## Common confusions

- **Instruction tuning is not a new training objective.** It is next-token prediction on differently shaped data.
- **The system prompt is not a separate input channel.** It is text in the same sequence as everything else, marked by a role header.
- **The model has no memory of earlier turns.** The whole conversation is re-sent as one sequence every time. ([KV caching](../../hardware-engineering/02-inference-optimisation/kv-caching.md) avoids recomputing it.)
- **Special tokens are not the strings you see.** `<|eot_id|>` is one token with its own ID. Typing those characters into a message should not produce it.
- **"Base" and "instruct" models are different products.** A base model has never seen the chat markers, so a chat-formatted prompt means little to it. An instruct model expects them.
- **Instruction tuning is not the same as preference tuning.** It teaches the format and the basic behaviour. [Preference tuning](preference-and-alignment-tuning.md) then shapes which of several possible answers the model favours.

## Related concepts

- [The language modelling objective](../01-foundations/language-modelling-objective.md)
- [Tokenisation](../01-foundations/tokenisation.md)
- [Fine-tuning and PEFT](fine-tuning-and-peft.md)
- [Preference and alignment tuning](preference-and-alignment-tuning.md)
- [Distillation and synthetic data](distillation-and-synthetic-data.md)
- [Decoding and sampling](../04-generation/decoding-and-sampling.md)
- [In-context learning and prompting](../05-capabilities/in-context-learning-and-prompting.md)
- [Tool use and function calling](../05-capabilities/tool-use-and-function-calling.md)
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): attacks that blur the system, user and tool roles

## Sources

- [Finetuned Language Models Are Zero-Shot Learners (FLAN)](https://arxiv.org/pdf/2109.01652) (Wei et al., 2021)
- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/pdf/2203.02155) (Ouyang et al., 2022)
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/pdf/2212.10560) (Wang et al., 2022)
- [Chat templates, Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/chat_templating)
- [Llama 3 model cards and prompt formats](https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/) (Meta)
- [ChatML v0](https://github.com/openai/openai-python/blob/v0.28.1/chatml.md) (OpenAI)
- [SFT Trainer, Hugging Face TRL documentation](https://huggingface.co/docs/trl/sft_trainer)
