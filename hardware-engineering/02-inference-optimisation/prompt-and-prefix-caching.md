# Prompt and prefix caching

## In one sentence

When a new request begins with exactly the same tokens as an earlier one, the server reuses the saved attention keys and values for that shared beginning and only processes what is new.

## Why it matters

- Many requests repeat the same opening: a system prompt, tool definitions, a long document, or the whole conversation so far.
- Reusing that work cuts the wait before the first output token, and hosted APIs bill reused input at a small fraction of the normal rate.
- It changes how prompts should be written. A prompt that is identical in meaning but laid out badly can cost many times more.

This note goes deeper than the short section in [KV caching](kv-caching.md). Read that note first if the terms "keys and values" or "prefill" are unfamiliar.

## The problem it solves

Reading the prompt ("prefill") is real work: every prompt token passes through every layer.

Consider an agent that calls tools in a loop. Each step sends the full history again, plus one new tool result.

- The input grows at every step, while each output is short.
- The makers of the Manus agent report an average input-to-output ratio of [around 100 to 1](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus).

Without caching, step 50 re-reads everything from steps 1 to 49, although none of it has changed.

## Why reuse is possible

In a causal model, a token's keys and values depend only on the tokens before it (see [KV caching](kv-caching.md)).

So if two prompts share their first 1,000 tokens, their keys and values for those 1,000 tokens are identical. The second request can load them and start from token 1,001.

Two consequences follow directly:

- **The match must start at the first token.** A shared passage in the middle of two different prompts does not qualify, because what came before it differs.
- **One changed token invalidates everything after it.** Every later token's keys and values depended on the token that changed.

"Prompt caching" and "prefix caching" are two names for this. Hosted APIs tend to say prompt caching. Serving engines tend to say prefix caching.

## What is stored

The cache holds key and value tensors for each layer, not text and not answers.

- These tensors are large. For the 7-billion-parameter example in the [KV caching](kv-caching.md) note, each token takes about 0.5 MB, so a 2,000-token system prompt takes about 1 GB (my arithmetic).
- They are tied to one model. Another model, or the same model with a different adapter, produces different tensors.
- By default they live in GPU memory on one machine. Moving them elsewhere is covered in [KV cache compression and tiering](kv-cache-compression-and-tiering.md).

## How a server finds a match

The server needs to answer one question quickly: what is the longest beginning of this prompt that I already hold?

### Method 1: a chain of block hashes (vLLM)

[vLLM](https://docs.vllm.ai/en/latest/design/prefix_caching/) already stores the KV cache in fixed-size blocks (see [Batching and PagedAttention](batching-and-paged-attention.md)). Prefix caching gives each full block a name:

1. Split the prompt's tokens into blocks.
2. For each full block, compute a hash from three things: the hash of the block before it, the tokens in this block, and any extra identifiers.
3. Look each hash up in a table. Stop at the first one that is missing.
4. Every block found before that point is reused.

Because each hash includes its parent's hash, a block's name stands for the entire prompt up to that point. Two blocks with the same tokens but different histories get different names.

Details from the same document:

- Only full blocks are cached. A partly filled final block is not.
- The default hash has been SHA-256 since version 0.11, to avoid two different prefixes colliding on one name.
- The "extra identifiers" include adapter IDs, hashes of image inputs, and an optional per-request salt (see the security section).

![Animation: three prompts cut into blocks, each block named by a hash chained to the block before it](../../visuals/gifs/hardware-engineering/02-inference-optimisation/prefix-caching-hash-chain.gif)

Animation: three prompts from the runnable example below, in blocks of 4 tokens. B shares A's system prompt, so its first three block names match and 12 of its 17 tokens are reused. C changes one token in the first block, so every name changes and nothing is reused. The four-character names are the start of the real hashes produced by that code, where prompt C is called D. Source: [prompt_and_prefix_caching.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching.py).

### Method 2: a radix tree (SGLang)

[SGLang](https://arxiv.org/pdf/2312.07104) keeps all cached sequences in a radix tree, a tree in which sequences that share a beginning share a path from the root.

- Matching is a walk down the tree, token by token, until the path ends.
- A conversation that branches (several different follow-ups to one history) becomes several branches under one shared path.
- The scheduler uses the tree too. When requests are queued, it runs those with the longest cached prefix first, to avoid the cache being pushed out and rebuilt repeatedly.

![Diagram: a tree grows from a root through one system prompt to two chats, each with follow-ups. A new request follows the system prompt and chat A, then adds a new branch.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/radix-tree.svg)

Diagram: each box is a run of tokens whose keys and values are kept once, however many prompts pass through it. A new request walks from the root for as long as its tokens match (yellow). Where the path ends, the rest of the request is computed and added as a new branch (blue). The chats are made up, and box widths do not show their length. Source: [prompt_and_prefix_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching_diagrams.py).

### Method 3: compare with the last request (llama.cpp)

The [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) takes the simplest approach. With `cache_prompt` enabled, the prompt is compared with the previous completion and only the unseen ending is evaluated.

This suits a single user in one conversation, which is the common case for a local model.

| Method | Structure | Suits |
|---|---|---|
| Block hash chain | Hash table of fixed-size blocks | Many users, paged KV memory |
| Radix tree | Tree of token sequences | Branching programs and conversations |
| Compare with previous | One saved sequence per slot | One user, one conversation |

## A runnable example

A toy version of the hash-chain method, with a block size of 4 tokens and room for 8 blocks.

```python
import hashlib
from collections import OrderedDict

BLOCK = 4   # tokens per cache block (real systems use larger blocks, such as 16)

# 1. Each full block is named by a hash of (parent block's hash, its own tokens)
def block_hashes(tokens, salt=""):
    hashes, parent = [], salt
    for i in range(0, len(tokens) - len(tokens) % BLOCK, BLOCK):
        block = tuple(tokens[i:i + BLOCK])
        parent = hashlib.sha256(repr((parent, block)).encode()).hexdigest()[:8]
        hashes.append(parent)
    return hashes

# 2. A tiny cache: hash -> "KV block", least recently used first
class PrefixCache:
    def __init__(self, capacity):
        self.capacity, self.blocks = capacity, OrderedDict()

    def lookup(self, tokens, salt=""):
        hits = 0
        for h in block_hashes(tokens, salt):
            if h not in self.blocks:
                break                      # first miss ends the reusable prefix
            self.blocks.move_to_end(h)     # mark as recently used
            hits += 1
        return hits * BLOCK                # tokens whose prefill can be skipped

    def store(self, tokens, salt=""):
        for h in block_hashes(tokens, salt):
            self.blocks[h] = "KV tensors"
            self.blocks.move_to_end(h)
            if len(self.blocks) > self.capacity:
                self.blocks.popitem(last=False)   # evict least recently used

def serve(cache, name, tokens, salt=""):
    reused = cache.lookup(tokens, salt)
    cache.store(tokens, salt)
    print(f"{name:<34} reused {reused:>2} of {len(tokens)} tokens")

# 3. Three prompts sharing a 12-token system prompt
system = list(range(100, 112))
cache = PrefixCache(capacity=8)
serve(cache, "A: system + question 1", system + [1, 2, 3, 4, 5])
serve(cache, "B: system + question 2", system + [6, 7, 8, 9, 10])
serve(cache, "C: same as A, plus a follow-up", system + [1, 2, 3, 4, 5, 20, 21, 22])

# 4. One changed token near the start invalidates everything after it
edited = [100, 999] + system[2:]
serve(cache, "D: system prompt with 1 edit", edited + [1, 2, 3, 4, 5])

# 5. A different salt gives different hashes, so nothing is shared
serve(cache, "E: same as A, other tenant", system + [1, 2, 3, 4, 5], salt="tenant-2")

# 6. The cache holds only 8 blocks, so D and E pushed the older entries out
serve(cache, "F: same as B, sent again", system + [6, 7, 8, 9, 10])

# 7. Cost of n requests sharing a prefix, in units of "one uncached pass over the prefix"
def cost(n, write=1.25, read=0.1):
    return write + (n - 1) * read

for n in (1, 2, 10):
    print(f"{n:>2} requests: cached {cost(n):.2f} vs uncached {n:.2f}")
```

Output:

```
A: system + question 1             reused  0 of 17 tokens
B: system + question 2             reused 12 of 17 tokens
C: same as A, plus a follow-up     reused 16 of 20 tokens
D: system prompt with 1 edit       reused  0 of 17 tokens
E: same as A, other tenant         reused  0 of 17 tokens
F: same as B, sent again           reused  0 of 17 tokens
 1 requests: cached 1.25 vs uncached 1.00
 2 requests: cached 1.35 vs uncached 2.00
10 requests: cached 2.15 vs uncached 10.00
```

Walking through it:

1. **Block 1.** The name of each block is a hash of its parent's name and its own tokens. The loop skips a partly filled last block, so only full blocks get names.
2. **Block 2.** `lookup` walks the chain and stops at the first unknown name. `store` adds blocks and, when over capacity, drops the one used longest ago.
3. **Block 3.** Request A finds nothing. Request B reuses the 12 system-prompt tokens (three blocks) and stops where its question differs. Request C reuses 16 tokens: the system prompt plus the first block of A's question. The 17th token was in a partly filled block and was never cached.
4. **Block 4.** Request D changes the second token only. Its first block has a new name, so every later name changes too, and nothing is reused.
5. **Block 5.** Request E is identical to A but carries a different salt. The salt enters the first hash, so the two tenants can never share blocks.
6. **Block 6.** D and E each added four blocks to a cache with room for eight. The older blocks were pushed out, so request F, which matched earlier, now finds nothing.
7. **Block 7.** Cost arithmetic, explained in the pricing section.

One simplification to note. This toy can evict a block from the middle of a chain, leaving later blocks stored but unreachable. Real systems avoid this, as the next section describes.

## Eviction: what to drop when memory is full

Cached blocks compete with running requests for the same GPU memory, so the cache must give way.

How [vLLM](https://docs.vllm.ai/en/latest/design/prefix_caching/) handles it:

- Each block has a reference count: the number of running requests using it. A block in use is never evicted.
- When a request finishes, its blocks go into a "free queue" but keep their contents and names. They are free and cached at the same time.
- New requests take blocks from the head of the queue. Only at that moment is the old content really lost.
- A finished request's blocks join the queue in reverse order, so its last block is taken first. The reasoning given is that later blocks cover longer prefixes and are less likely to be reused.

The useful idea here: the cache uses memory that would otherwise sit idle, and costs nothing until that memory is needed.

SGLang also evicts least-recently-used entries, working on the tree. The llama.cpp server caps its prompt cache with a memory limit (`--cache-ram`, 8,192 MiB by default in the documentation at the time of writing).

## Hosted APIs

The same mechanism sits behind prompt caching in commercial APIs. The details below are from each provider's documentation in December 2026. They change often, so check the linked pages before relying on them.

| | [OpenAI](https://platform.openai.com/docs/guides/prompt-caching) | [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | [Google Gemini](https://ai.google.dev/gemini-api/docs/caching) |
|---|---|---|---|
| How it is switched on | On by default. Newer models also accept explicit breakpoints. | Opt in with `cache_control`, either automatic or at up to 4 explicit breakpoints | Implicit caching on by default for Gemini 2.5 and newer |
| Minimum prefix | 1,024 tokens on current models | 512 to 4,096 tokens depending on the model | 4,096 tokens on Gemini 4 |
| Lifetime | 30 minutes by default on current models, 12 hours as an option | 5 minutes by default, refreshed on each use. 1 hour as an option. | A default minimum of 5 minutes is announced for January 2027 |
| Price of writing | 1.25 times normal input (2.5 times for 12 hours) on current models | 1.25 times normal input (2 times for 1 hour) | 1.25 times normal input on Gemini 4 from January 2027 |
| Price of reading | 0.1 times normal input on most current models, lower on some | 0.1 times normal input as standard, lower on some newer models | 95% less than normal input on Gemini 4 |

Three points that apply across providers:

- **The cache is on particular machines.** OpenAI's documentation says cached states live on individual machines, and that a request can only reuse a prefix if it reaches a machine holding it. Requests are routed using a hash of the prompt's opening tokens. Heavy traffic on one prefix can overflow to other machines, which then miss.
- **A hit is never guaranteed.** Entries expire, machines fill up, and routing is best-effort.
- **Order within the prompt is fixed.** Anthropic's documentation describes the hierarchy as tools, then system, then messages. A change at one level invalidates that level and everything after it.

## What it saves and what it costs

Where writing to the cache carries a surcharge, caching is a bet that the prefix will be used again.

Using a write price of 1.25 and a read price of 0.1 (block 7 of the snippet):

| Requests sharing the prefix | With caching | Without |
|---|---|---|
| 1 | 1.25 | 1.00 |
| 2 | 1.35 | 2.00 |
| 10 | 2.15 | 10.00 |

- A prefix used once costs 25% more.
- From the second use onwards, caching is cheaper.
- At ten uses it costs about a fifth as much.

OpenAI's documentation gives the same 1.35 and 2.15 figures for its own rates.

![Diagram: two plots of cost against requests. For one request caching costs 1.25 against 1.00. For two it costs 1.35 against 2.00, and for ten 2.15 against 10.00.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/cost-of-reuse.svg)

Diagram: the table drawn as two plots, two requests on the left and ten on the right. The lines meet between one request and two (yellow), so a prefix used once costs more with caching and a prefix used twice costs less. The cost covers only the shared prefix, with every reuse arriving before the entry expires. The points between 2 and 10 are calculated from the same two prices. Source: [prompt_and_prefix_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching_diagrams.py).

The saving in time is separate from the saving in money. A cache hit removes prefill work for the shared part, so the first output token arrives sooner. The output tokens themselves are generated at the usual speed.

For a self-hosted server there is no price list, but the same trade exists: memory spent holding old prefixes is memory not available for running requests.

## Writing cache-friendly prompts

Everything follows from one rule: **a change invalidates everything after it**. So put the things that change last.

![Diagram: the same prompt sent twice. With the time at the start, the second request reuses nothing. With the time at the end, it reuses the tools, system prompt, documents and history.](../../visuals/diagrams/hardware-engineering/02-inference-optimisation/cache-friendly-prompt.svg)

Diagram: the same prompt sent at 10:41 and again at 10:42. A server can reuse saved work only up to the first difference. With the time at the start nothing is reused, although the rest has not changed. With the time at the end, everything before it is reused (yellow). The lengths are made up. The user's new message, which would also go at the end, is left out. Source: [prompt_and_prefix_caching_diagrams.py](../../visuals/src/hardware-engineering/02-inference-optimisation/prompt_and_prefix_caching_diagrams.py).

1. **Stable content first.** Tool definitions, system prompt and reference documents go at the start. The user's newest message goes at the end.
2. **Keep volatile values out of the opening.** The [Manus write-up](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) singles out a timestamp at the start of the system prompt as a common mistake. A clock that changes every second makes every request unique from its first line.
3. **Only append.** Add new turns and tool results to the end. Do not go back and edit, trim or re-summarise earlier turns unless the saving is worth a full cache miss.
4. **Serialise the same way every time.** The same write-up warns that many libraries do not guarantee a stable key order when writing JSON. Two tool lists with the same content in a different order are different token sequences.
5. **Do not add or remove tools mid-conversation.** Tool definitions sit near the start, so changing them invalidates the cache for everything after. The [Manus write-up](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) recommends keeping the full tool list in place and restricting which tools the model may pick at each step instead.
6. **Per-user content goes after shared content.** A shared system prompt followed by a user's profile can be shared across users. The reverse order cannot.
7. **Send follow-ups before the entry expires.** With a 5-minute lifetime, a user who pauses for 6 minutes pays for a full write again.
8. **Measure it.** API responses report how many input tokens were read from cache. A low number is the first sign that something near the start is changing.

## Security: caches leak timing

A cache hit is faster than a miss, and that difference can be observed from outside.

If a cache is shared between customers, an attacker can send a guess and time the reply. A fast reply suggests someone else recently sent a prompt with the same beginning.

[Gu et al. (2025)](https://arxiv.org/pdf/2502.07776) tested this on real services in September and October 2024:

- They detected prompt caching at 8 of 17 API providers.
- At 7 of those, the cache was shared globally across users.
- After disclosure, at least five providers made changes, such as disabling sharing across organisations.

The fix is to scope the cache:

- OpenAI's and Anthropic's documentation both now state that caches are not shared between organisations.
- vLLM offers a per-request `cache_salt`. It is mixed into the first block's hash, so only requests with the same salt can share blocks. This is what request E in the snippet shows.

Scoping costs some efficiency, since identical public prefixes are stored once per tenant.

## Beyond exact prefixes

Two attempts to loosen the "must match from the first token" rule:

- **Prompt modules.** [Prompt Cache](https://arxiv.org/pdf/2311.04934) (Gim et al.) has the user mark reusable segments in advance and assigns each a fixed range of position numbers. Segments can then be cached separately and combined. The authors report time-to-first-token improvements from 8 times on GPUs to 60 times on CPUs. The caveat is that each module is encoded without seeing the others, which is not what the model does normally, so it is not an exact technique.
- **Shifting cached chunks.** The llama.cpp server has a `--cache-reuse` option that tries to reuse cached chunks at a shifted position.

Neither is as widely deployed as plain prefix matching, which is exact and needs no change to the model.

## Trade-offs

| Benefit | Cost |
|---|---|
| Less prefill work, so a faster first token | Memory held by entries that may never be reused |
| Lower input price on hosted APIs | A write surcharge, where one applies, on prefixes used only once |
| No change to model outputs | Prompts must be laid out with care, and kept that way |
| Free when memory is otherwise idle | Timing differences reveal cache state unless the cache is scoped |

## Common confusions

- **It is not response caching.** Nothing about the answer is stored. The model still generates a fresh reply every time.
- **It is not semantic caching.** Semantic caches return a stored answer for a similar question. Prefix caching requires identical tokens and returns no answer.
- **It does not make output faster.** Only the reading of the prompt is skipped. For faster output see [speculative decoding](speculative-decoding.md).
- **"Same text" is not always "same tokens".** A different chat template, an extra space, or a reordered JSON object changes the token sequence.
- **Similar prompts do not share a cache.** Two prompts that differ in their first sentence share nothing, however much they have in common later.
- **A longer lifetime is not always better.** It costs more to write where lifetimes are priced, and holds memory for longer.

## Related concepts

- [KV caching](kv-caching.md): what the cached tensors are and why they exist.
- [Batching and PagedAttention](batching-and-paged-attention.md): the block structure that hash-based prefix caching builds on.
- [KV cache compression and tiering](kv-cache-compression-and-tiering.md): making cached prefixes smaller and moving them off the GPU.
- [Speculative decoding](speculative-decoding.md): the matching optimisation for output tokens.
- [Instruction tuning and chat templates](../../theory/03-training/instruction-tuning-and-chat-templates.md): how messages become the token sequence that must match.
- [Serving engines compared](../05-serving-systems/serving-engines-compared.md): which engines implement which kind of prefix cache.
- [In-context learning and prompting](../../theory/05-capabilities/in-context-learning-and-prompting.md): why long fixed prefixes of instructions and examples exist in the first place.
- [Retrieval-augmented generation (RAG)](../../theory/05-capabilities/retrieval-augmented-generation.md): a common source of long, repeated context.
- [Context engineering and memory](../../theory/05-capabilities/context-engineering-and-memory.md): how context edits interact with the cache.
- [Multi-tenant serving](../05-serving-systems/multi-tenant-serving.md): cache sharing between tenants and its side channel.
- [Inference economics](../05-serving-systems/inference-economics.md): why cached input is priced so low.

## Sources

- [Automatic Prefix Caching design, vLLM documentation](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/pdf/2312.07104) (Zheng et al., 2023)
- [llama.cpp HTTP server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [Prompt caching, OpenAI API documentation](https://platform.openai.com/docs/guides/prompt-caching)
- [Prompt caching, Claude Platform documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [Context caching, Gemini API documentation](https://ai.google.dev/gemini-api/docs/caching)
- [Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus) (Ji, 2025)
- [Auditing Prompt Caching in Language Model APIs](https://arxiv.org/pdf/2502.07776) (Gu et al., 2025)
- [Prompt Cache: Modular Attention Reuse for Low-Latency Inference](https://arxiv.org/pdf/2311.04934) (Gim et al., 2023)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/pdf/2309.06180) (Kwon et al., 2023)
