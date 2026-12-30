# Tool use and function calling

## In one sentence

Tool use is a convention in which a language model, instead of answering directly, writes a structured request such as "call `get_weather` with `city = Bristol`", and the surrounding program runs that request and feeds the result back as more text.

## Why it matters

- **It gets around the model's built-in limits.** A model on its own cannot look up today's data, do exact arithmetic reliably, or change anything in the world. Tools supply all three.
- **It is the basis of agents.** An agent is, in [Anthropic's words](https://www.anthropic.com/engineering/building-effective-agents), typically just an LLM "using tools based on environmental feedback in a loop".
- **It is where most of the engineering effort goes.** Tool descriptions, result formats and error messages are prompts, and they decide whether an agent works.
- **It changes the risk profile.** A model that can only write text can say something wrong. A model with tools can do something wrong.

## The core idea: the model proposes, the program executes

A language model only ever produces tokens. It cannot run code or open a network connection.

Tool use works around this with a division of labour:

| Party | What it does |
|---|---|
| Developer | Describes each tool: a name, a plain-language description, and the arguments it takes |
| Model | Reads the descriptions and, when useful, writes a **tool call**: a tool name plus arguments |
| Runtime (your program) | Checks the call, runs the real function, and adds the result to the conversation |
| Model | Reads the result and either calls another tool or writes the final answer |

The [Hugging Face documentation](https://huggingface.co/docs/transformers/chat_extras) puts it plainly: a model "cannot actually call the tool itself. It requests a tool call, and it's your job to handle the call".

**"Function calling" and "tool use" mean the same thing.** OpenAI's documentation mostly says function calling; Anthropic's says tool use.

## Where the idea came from

- **MRKL (2022).** [Karpas et al.](https://arxiv.org/abs/2205.00445) argued for a systems approach: a language model complemented by "discrete knowledge and reasoning modules", such as a calculator or a database.
- **ReAct (2022).** [Yao et al.](https://arxiv.org/abs/2210.03629) prompted a model to interleave reasoning traces with actions. The reasoning helps the model track and update its plan; the actions bring in outside information. Most agent loops still have this shape.
- **Toolformer (2023).** [Schick et al.](https://arxiv.org/abs/2302.04761) showed that a model can be trained to decide which API to call, when, and with what arguments, starting from only a handful of demonstrations per API.
- **Trained-in function calling (2023 onwards).** Model providers began fine-tuning models on a fixed tool-calling format, so developers no longer had to invent one in the prompt. Open research followed the same route: [Gorilla](https://arxiv.org/abs/2305.15334) fine-tuned a model to write API calls, and [ToolLLM](https://arxiv.org/abs/2307.16789) built a training set from 16,464 real APIs.

The second and fourth points are the important ones. Tool use started as a prompting trick and became a trained behaviour, in the same way that following instructions did (see [Instruction tuning and chat templates](../03-training/instruction-tuning-and-chat-templates.md)).

## Anatomy of a tool definition

A tool definition has three parts that matter:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Current temperature in Celsius for a named city. Use this for questions about present conditions, not forecasts.",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {"type": "string", "description": "City name, for example 'Bristol'"}
    },
    "required": ["city"],
    "additionalProperties": false
  },
  "strict": true
}
```

| Field | Purpose |
|---|---|
| `name` | How the model refers to the tool |
| `description` | When to use it and what it returns. This is the main thing the model reasons from. |
| `parameters` | The arguments, written in [JSON Schema](https://json-schema.org/), a standard way to describe the shape of JSON data |
| `strict` | Optional. Asks the provider to guarantee that the arguments match the schema. |

This is the [OpenAI layout](https://developers.openai.com/api/docs/guides/function-calling). [Anthropic's](https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use) is the same idea with the schema under `input_schema`.

The model never sees the function's code. Only the name, description and argument schema reach it.

## The round trip, step by step

[OpenAI's guide](https://developers.openai.com/api/docs/guides/function-calling) describes five steps:

1. Send the model a request, including the tools it may call.
2. Receive a tool call from the model.
3. Run the code in your application, using the arguments from the call.
4. Send a second request that includes the tool's output.
5. Receive a final response, or more tool calls.

Two details make this work in practice:

- **Each call carries an identifier.** The result you send back refers to that identifier, so the model can match results to calls when there are several.
- **The API tells you why the model stopped.** In Anthropic's API, a response that wants a tool ends with `stop_reason: "tool_use"` and contains `tool_use` blocks; [you reply with `tool_result` blocks](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview).

Some tools skip steps 3 and 4 from your point of view. Anthropic calls these **server tools**: web search or code execution that runs on the provider's infrastructure, so you see the results without handling execution. Tools that run in your own application are **client tools**.

![Animation: a sequence diagram in which every tool call and result passes through the application between the model and the tool code](../../visuals/gifs/theory/05-capabilities/tool-call-round-trip.gif)

Animation: the five steps as a sequence diagram, using the question from the code further down, "How warm is it in Bristol, in Fahrenheit?". No arrow joins the model to the tool code: every call and every result passes through the application. The loop runs twice, for `get_weather` and then `c_to_f`, before the model writes its answer. The call ids are illustrative, and the script's deliberate first mistake is left out. Source: [tool_use_and_function_calling.py](../../visuals/src/theory/05-capabilities/tool_use_and_function_calling.py).

## What the model actually sees

There is no separate channel for tools. Everything is flattened into one token sequence by the [chat template](../03-training/instruction-tuning-and-chat-templates.md), like any other message.

- **Definitions go into the prompt.** OpenAI states that functions are "injected into the system message in a syntax the model has been trained on". With open models, [the template receives the tool list](https://huggingface.co/docs/transformers/chat_extras) and renders it as text.
- **A tool call is generated text.** The model typically emits a marker followed by JSON, in whatever format it was trained on. The serving software parses that text back into a structured call.
- **A tool result is another message,** usually with the role `tool`, containing a string.

Three consequences follow.

- **Tools cost tokens.** Definitions "count against the model's context limit and are billed as input tokens" ([OpenAI](https://developers.openai.com/api/docs/guides/function-calling)). Anthropic also [adds a short system prompt](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) that enables tool use; for Claude Opus 5.6 it is listed as 285 tokens (read December 2026).
- **The model can get it wrong.** A call is sampled text, so it can name a tool that does not exist or leave out an argument.
- **Tool results are read as text by the same model that reads instructions.** This is the root of the security problem described below.

## Controlling when and how tools are called

| Control | What it does |
|---|---|
| `tool_choice: auto` | The model decides whether to call a tool. This is the default. |
| `tool_choice: required` (OpenAI) or `any` (Anthropic) | The model must call at least one tool |
| Forced tool | The model must call the one tool you name |
| `none` | Tools are visible but may not be called |
| Parallel tool calls | The model may request several calls in one turn; you run them and return all the results |
| Strict mode | Arguments are guaranteed to match the schema |

Notes on these, from the [OpenAI](https://developers.openai.com/api/docs/guides/function-calling) and [Anthropic](https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use) documentation (read December 2026):

- **Parallel calls save round trips** when the calls are independent, such as looking up three cities. OpenAI lets you turn them off with `parallel_tool_calls: false`.
- **Strict mode is constrained decoding.** The provider blocks any token that would break the schema. How that works is the subject of [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md).
- **Without strict mode, the arguments are best effort.** Anthropic's [strict tool use page](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use) gives the typical failures: a string `"2"` where the integer `2` was expected, or a missing required field.
- **Forcing a tool is not always available.** Anthropic's documentation lists current models that return an error for forced tool use, and notes that a forced call begins with the call and has no thinking before it.

## From one call to an agent loop

Anthropic's ["Building effective agents"](https://www.anthropic.com/engineering/building-effective-agents) separates two designs:

- **Workflows:** "LLMs and tools are orchestrated through predefined code paths". You write the sequence; the model fills in each step.
- **Agents:** "LLMs dynamically direct their own processes and tool usage". The model decides what to do next, each time round.

An agent is a `while` loop:

1. Call the model with the conversation so far.
2. If the reply contains tool calls, run them, append the results, and go back to step 1.
3. If it contains no tool call, that reply is the answer. Stop.

Real loops add a step limit, a cost limit, and a place for a human to approve risky actions.

The same article advises starting with the simplest design that works. Agents suit open-ended problems where the number of steps cannot be predicted; the price is higher cost and "the potential for compounding errors".

## A minimal agent loop in code

The model here is a **scripted stand-in**, not a real model: a few `if` statements that return what a model might plausibly return. Everything else is what a real runtime does.

```python
import json

# 1. Tool definitions: the only thing the model is shown about each tool.
TOOLS = [
    {"name": "get_weather",
     "description": "Current temperature in Celsius for a named city.",
     "parameters": {"type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]}},
    {"name": "c_to_f",
     "description": "Convert a temperature from Celsius to Fahrenheit.",
     "parameters": {"type": "object",
                    "properties": {"celsius": {"type": "number"}},
                    "required": ["celsius"]}},
]

# 2. Tool implementations: ordinary code owned by the application.
IMPL = {
    "get_weather": lambda city: {"city": city, "temp_c": {"Bristol": 7, "Lagos": 31}[city]},
    "c_to_f": lambda celsius: {"fahrenheit": celsius * 9 / 5 + 32},
}
PY_TYPES = {"string": str, "number": (int, float)}

def validate(name, args):
    """Check a proposed call against the schema. Return an error string or None."""
    tool = next((t for t in TOOLS if t["name"] == name), None)
    if tool is None:
        return f"unknown tool '{name}'"
    props = tool["parameters"]["properties"]
    for key in tool["parameters"]["required"]:
        if key not in args:
            return f"missing required argument '{key}'"
    for key, value in args.items():
        if key not in props:
            return f"unexpected argument '{key}'"
        if not isinstance(value, PY_TYPES[props[key]["type"]]):
            return f"argument '{key}' must be a {props[key]['type']}"
    return None

# 3. A scripted stand-in for the language model (NOT a real model).
#    Like a real one, it sees only the message list and returns one message.
def fake_model(messages):
    def call(name, args):
        return {"role": "assistant", "tool_call": {"name": name, "arguments": json.dumps(args)}}
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if not results:
        return call("get_weather", {"town": "Bristol"})      # deliberate mistake
    last = results[-1]
    if "error" in last:
        return call("get_weather", {"city": "Bristol"})      # corrected after reading the error
    if "temp_c" in last:
        return call("c_to_f", {"celsius": last["temp_c"]})
    return {"role": "assistant", "content": f"It is 7 °C in Bristol, which is {last['fahrenheit']} °F."}

# 4. The agent loop: the runtime, not the model, executes tools.
def run(question, max_steps=6):
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = fake_model(messages)
        messages.append(reply)
        if "tool_call" not in reply:                          # no call: the loop ends
            print(f"step {step}  model answers: {reply['content']}")
            return reply["content"]
        name = reply["tool_call"]["name"]
        args = json.loads(reply["tool_call"]["arguments"])
        error = validate(name, args)
        result = {"error": error} if error else IMPL[name](**args)
        print(f"step {step}  model calls  : {name}({json.dumps(args)})")
        print(f"        runtime says : {json.dumps(result)}")
        messages.append({"role": "tool", "content": json.dumps(result)})
    return "stopped: step limit reached"

run("How warm is it in Bristol, in Fahrenheit?")
```

Output:

```
step 1  model calls  : get_weather({"town": "Bristol"})
        runtime says : {"error": "missing required argument 'city'"}
step 2  model calls  : get_weather({"city": "Bristol"})
        runtime says : {"city": "Bristol", "temp_c": 7}
step 3  model calls  : c_to_f({"celsius": 7})
        runtime says : {"fahrenheit": 44.6}
step 4  model answers: It is 7 °C in Bristol, which is 44.6 °F.
```

Walking through it:

1. **`TOOLS`** is what the model would be shown: names, descriptions and argument schemas. No code.
2. **`IMPL`** is the real code. It lives in the application and is looked up by tool name.
3. **`validate`** checks a proposed call before anything runs: the tool exists, required arguments are present, nothing unexpected is passed, and types match. Real systems use a full JSON Schema validator.
4. **`fake_model`** stands in for the model. Like a real one, it receives only the message list. Its first call deliberately uses the wrong argument name, `town`.
5. **`run`** is the loop. At step 1 the call fails validation, and the error is sent back as the tool result rather than raised as an exception.
6. **At step 2 the stand-in "reads" the error and corrects itself.** Real models do this too, which is why error messages should say what was wrong and how to fix it.
7. **Steps 3 and 4** chain a second tool on the first result, then end the loop with an answer that contains no tool call.
8. **`max_steps`** guarantees the loop ends even if the model never stops calling tools.

## Writing tools a model can use

Anthropic's ["Writing tools for agents"](https://www.anthropic.com/engineering/writing-tools-for-agents) calls tools "a contract between deterministic systems and non-deterministic agents". A tool designed for a programmer is often poor for a model.

**Descriptions**

- Anthropic's documentation calls detailed descriptions ["by far the most important factor in tool performance"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use), and suggests at least three or four sentences per tool.
- Write them as you would explain the tool to a new colleague: what it does, when to use it, when not to, and what each argument means.
- Name arguments unambiguously: `user_id` rather than `user`.

**Number and shape of tools**

- "More tools don't always lead to better outcomes." A common mistake is wrapping every existing API endpoint as a tool.
- Prefer a few tools that match whole tasks. One tool that finds a customer and returns their recent orders beats three tools the model must chain.
- Prefix names by service, such as `github_list_prs` and `slack_send_message`, so similar tools are easy to tell apart.
- OpenAI [suggests](https://developers.openai.com/api/docs/guides/function-calling) aiming for fewer than 20 functions available at the start of a turn, as a soft target.

**Results**

- Return only what helps the next step. Readable names work better than opaque identifiers; Anthropic reports that replacing arbitrary UUIDs with meaningful names reduced hallucinations in retrieval tasks.
- Limit size with pagination, filtering or truncation. Claude Code caps tool responses at 25,000 tokens by default.
- Make errors instructive: say what went wrong and what to try instead.

**Make mistakes hard to make**

- Anthropic's team [found](https://www.anthropic.com/engineering/building-effective-agents) that their coding agent made mistakes with relative file paths once it had moved out of the root directory. They changed the tool to require absolute paths, and the model then used it without errors. They borrow the manufacturing term poka-yoke (mistake-proofing) for this.
- Example calls help with complicated arguments. In [Anthropic's internal testing](https://www.anthropic.com/engineering/advanced-tool-use), adding examples raised accuracy on complex parameter handling from 72% to 90%.

## When there are too many tools

Two costs grow as tools are added.

- **Definitions fill the context.** With thousands of tools, an agent may have to process hundreds of thousands of tokens before reading the request ([Anthropic](https://www.anthropic.com/engineering/code-execution-with-mcp)).
- **Intermediate results pass through the model.** If one tool returns a long document that must be handed to a second tool, the model reads it and then writes it out again.

Three responses have become standard.

**1. Tool search.** Keep most definitions out of the prompt and let the model search for the ones it needs.

- Both [OpenAI](https://developers.openai.com/api/docs/guides/function-calling) and [Anthropic](https://www.anthropic.com/engineering/advanced-tool-use) offer this as a built-in tool (read December 2026).
- Anthropic's example shows an 85% reduction in tokens spent on definitions. In its internal tests on large tool libraries, accuracy rose from 49% to 74% for one model and from 79.5% to 88.1% for another.

**2. Code as the action.** Let the model write a short program that calls tools, instead of emitting one JSON call at a time.

- [CodeAct](https://arxiv.org/abs/2402.01030) (Wang et al., 2024) proposed this, reporting up to 20% higher success rates than JSON or text actions across 17 models.
- Loops, conditions and passing data between tools happen in code, so intermediate data never enters the model's context.
- In [Anthropic's worked example](https://www.anthropic.com/engineering/code-execution-with-mcp), token use fell from 150,000 to 2,000. That is one illustrative case, not a benchmark.
- The cost: running model-written code needs a sandbox, resource limits and monitoring.

**3. Stable tool lists.** Changing the tool list changes the start of the prompt, which invalidates the [prompt cache](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md). OpenAI's `allowed_tools` option exists for this reason: the full list stays in the prompt, and a separate setting restricts which tools may be called.

## The Model Context Protocol (MCP)

Function calling defines how a model asks for a tool. It does not define how an application finds tools written by someone else. Without a standard, every application needs custom code for every service.

The **Model Context Protocol** is an open standard for that connection. The details below are from the [MCP architecture documentation](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture) for protocol version 2026-07-28.

**Who takes part**

| Participant | Role |
|---|---|
| Host | The AI application, such as a chat app or coding assistant |
| Client | A component inside the host that holds the connection to one server. The host creates one client per server. |
| Server | A program that offers tools and data. It may run locally or remotely. |

![Diagram: a host box holds a model, the host's program and three clients. The model is joined only to the program. The program is joined to the three clients, and each client has its own connection to one server: a local files server over standard input and output, and remote database and code review servers over HTTP](../../visuals/diagrams/theory/05-capabilities/mcp-participants.svg)

Diagram: the host keeps one client, with its own connection, for each server (yellow). The model is joined only to the host's program, so it never talks to a server itself. The three servers are made up. Each shows one kind of thing it offers, but a real server can offer several. The model is drawn inside the host because the host calls it, though it may run elsewhere. Source: [tool_use_and_function_calling_diagrams.py](../../visuals/src/theory/05-capabilities/tool_use_and_function_calling_diagrams.py).

**Two layers**

- **Data layer:** messages in JSON-RPC 2.0, a simple format for requests and responses with a method name and parameters.
- **Transport layer:** how the messages travel.
  - **Stdio:** the server is a local process, and messages go through its standard input and output.
  - **Streamable HTTP:** the server is remote, messages go by HTTP POST, and normal HTTP authentication applies.

**What a server can offer**

| Primitive | What it is | Example |
|---|---|---|
| Tools | Functions the model can call | Query a database |
| Resources | Data the application can read into context | The contents of a file |
| Prompts | Reusable templates for interacting with the model | A system prompt for code review |

**A tool call over MCP.** The client lists tools with `tools/list`, receiving a name, description and `inputSchema` for each. It runs one with `tools/call`:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "weather_current",
    "arguments": {"location": "San Francisco", "units": "imperial"}
  }
}
```

(The documentation's version also carries a `_meta` field with the protocol version and client details, omitted here.)

**How MCP and function calling fit together**

1. The host asks each server for its tools with `tools/list`.
2. It converts them into tool definitions and passes them to the model.
3. The model emits an ordinary tool call.
4. The host forwards it to the right server with `tools/call` and returns the result to the model.

The model never speaks MCP. MCP is plumbing between the application and its tool providers.

**Changes in the 2026-07-28 version**

- The protocol is described as stateless: every request carries the protocol version and capabilities, so a server can handle each request on its own.
- Servers advertise what they support through a `server/discover` request, which clients may call but need not.
- Three older features are deprecated: roots, sampling (a server asking the client's model for a completion) and protocol logging.

Older articles describe an initialisation handshake and these deprecated features. Check which protocol version a source refers to.

## Security: tool results are untrusted input

A tool result is text that enters the same context as the user's instructions. If an attacker controls that text, they can try to give the model instructions. This is **indirect prompt injection** ([Greshake et al., 2023](https://arxiv.org/pdf/2302.12173)), introduced in the [RAG note](retrieval-augmented-generation.md). Tools make it more serious, because the model can now act.

**The lethal trifecta.** [Simon Willison](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) names the dangerous combination:

1. Access to private data.
2. Exposure to untrusted content, such as web pages, emails or documents.
3. The ability to communicate externally, such as sending a request or an email.

An agent with all three can be told, by a web page it reads, to fetch private data and send it out. Willison's point is that the model cannot reliably tell instructions by their source: "Everything eventually gets glued together into a sequence of tokens".

![Diagram: three overlapping circles: reads untrusted input, can change or send things, and reaches private data. Each overlap of two has an example agent. One reads email and files but cannot change or send anything. One browses the web and fills in forms but sees nothing private. One edits internal code but reads only trusted sources. The centre, where all three meet, is red and marked human check.](../../visuals/diagrams/theory/08-safety/rule-of-two.svg)

Diagram: the same three abilities as circles, drawn for Meta's [Agents Rule of Two](https://ai.meta.com/blog/practical-ai-agent-security/). Its third property is a little wider than Willison's: changing things counts, as well as sending them. Each overlap of two has an example agent that lacks the third. In the centre all three meet, so a person or another reliable check has to approve what the agent does (yellow). The sizes of the areas mean nothing. Source: [jailbreaks_and_prompt_injection_diagrams.py](../../visuals/src/theory/08-safety/jailbreaks_and_prompt_injection_diagrams.py).

**How bad is it in measurement?** [AgentDojo](https://arxiv.org/abs/2406.13352) (Debenedetti et al., 2024) tests agents on 97 realistic tasks and 629 security test cases.

- Without any attack, the models tested solved fewer than 66% of tasks.
- Attacks succeeded against the best-performing agents in fewer than 25% of cases. That is far from zero for something that sends email or moves money.
- Injections placed near the end of a tool's output worked best.
- A simple defence that restricts the agent to the tools needed for the task cut the attack success rate to 7.5%. It fails when the tools needed for the task are the same ones the attack needs.

**Poisoned tool descriptions.** The description is itself text from a third party. A malicious server can hide instructions there. A [2026 threat-modelling study](https://arxiv.org/abs/2603.22489) of seven MCP clients identified this "tool poisoning" as the most prevalent client-side vulnerability and found insufficient validation in most of the clients tested.

**What helps**

- **Break the trifecta.** Remove one of the three capabilities for any task that does not need all of them.
- **Least privilege.** Give the agent read-only tools where reading is enough.
- **Human approval** for actions that are hard to undo.
- **Do not rely on a filter alone.** Willison's observation is that catching 95% of attacks is a failing grade in security.
- **Design the system so injected text cannot steer it.** [CaMeL](https://arxiv.org/abs/2503.18813) (Debenedetti et al., 2025) extracts the plan from the trusted user request first, so untrusted data "can never impact the program flow", and tracks where data may go. It solved 77% of AgentDojo tasks with provable security, against 84% for an undefended system.

## How well does it work?

| Benchmark | What it tests | A headline finding |
|---|---|---|
| [BFCL](https://proceedings.mlr.press/v267/patil25a.html) (Patil et al., 2025) | Whether calls are correct, including multi-step and stateful settings | Models excel at single-turn calls; "memory, dynamic decision-making, and long-horizon reasoning remain open challenges" |
| [τ-bench](https://arxiv.org/abs/2406.12045) (Yao et al., 2024) | Customer-service agents that must talk to a simulated user, call APIs and follow policy rules | GPT-4o succeeded on 61.2% of retail tasks once, but on fewer than 25% when required to succeed eight times in a row |
| [MCP-Atlas](https://arxiv.org/abs/2602.00933) (Bandi et al., 2026) | 1,000 tasks across 36 real MCP servers and 220 tools | Best pass rate 82.2%; 63.3% of diagnosed failures were in understanding or synthesis, not in the tool calls themselves |

Two lessons recur.

- **Reliability is lower than single-run accuracy suggests.** τ-bench's pass^k metric asks whether an agent succeeds on all of k independent attempts at the same task. A customer-service agent that works two times out of three is not usable.
- **Calling the tool is the easy part.** In MCP-Atlas, several strong models failed after successful tool execution, by stopping too early or combining the results wrongly.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Add a tool | New capability | Tokens for its definition; one more thing to choose between; larger attack surface |
| Agent rather than workflow | Handles unpredictable tasks | More model calls, harder to test, errors compound |
| Parallel tool calls | Fewer round trips | Not suitable when calls depend on each other |
| Strict schemas | No malformed arguments | Limited schema features; guarantees shape, not sensible values |
| Tool search | Small prompt with a large library | An extra step; the right tool may not be found |
| Code as action | Fewer round trips; data stays out of context | Needs a secure sandbox |
| MCP server rather than a custom tool | Reusable across applications | Third-party descriptions and results must be treated as untrusted |

## Common confusions

- **The model does not run anything.** It writes a request. Your code, or the provider's, runs it.
- **Tool use is not a separate mechanism inside the model.** Definitions, calls and results are all tokens in the context, produced and read by ordinary next-token prediction.
- **A valid call is not a correct call.** Strict mode guarantees `city` is a string. It does not guarantee it is the right city.
- **MCP does not replace function calling.** MCP connects applications to tool providers; function calling connects the model to the application.
- **An agent is not a different kind of model.** It is the same model called repeatedly in a loop with tools.
- **Tool results are not trusted just because your code fetched them.** A web page returned by your search tool was written by someone else.
- **RAG and tool use overlap.** A search tool that the model chooses to call is retrieval decided by the model, which the [RAG note](retrieval-augmented-generation.md) calls agentic search.

## Related concepts

- [Structured output and constrained decoding](../04-generation/structured-output-and-constrained-decoding.md): how strict mode guarantees valid arguments
- [Reasoning models and test-time compute](../04-generation/reasoning-models-and-test-time-compute.md): thinking between tool calls
- [Retrieval-augmented generation (RAG)](retrieval-augmented-generation.md): retrieval as a tool, and prompt injection through documents
- [In-context learning and prompting](in-context-learning-and-prompting.md): tool descriptions are prompts
- [Instruction tuning and chat templates](../03-training/instruction-tuning-and-chat-templates.md): how tools and tool messages are rendered into tokens
- [Prompt and prefix caching](../../hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md): why a stable tool list matters
- [Evaluating RAG and agents](../07-evaluation/evaluating-rag-and-agents.md): outcome grading, reliability, cost and latency for agents
- [Jailbreaks and prompt injection](../08-safety/jailbreaks-and-prompt-injection.md): the full picture of prompt injection against agents, and which defences hold
- [Context engineering and memory](context-engineering-and-memory.md): managing the context that tool results fill.
- [Code generation and coding agents](code-generation-and-coding-agents.md): the best-studied agent application.

## Sources

- [MRKL Systems](https://arxiv.org/abs/2205.00445) (Karpas et al., 2022)
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (Yao et al., 2022)
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) (Schick et al., 2023)
- [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334) (Patil et al., 2023)
- [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs](https://arxiv.org/abs/2307.16789) (Qin et al., 2023)
- [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030) (Wang et al., 2024)
- [Function calling guide](https://developers.openai.com/api/docs/guides/function-calling) (OpenAI, read December 2026)
- [Tool use overview](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), [defining tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/implement-tool-use) and [strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use) (Anthropic, read December 2026)
- [Tool use with chat templates](https://huggingface.co/docs/transformers/chat_extras) (Hugging Face, read December 2026)
- [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic, 2024)
- [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (Anthropic, 2025)
- [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp) (Anthropic, 2025)
- [Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use) (Anthropic, 2025)
- [MCP architecture overview, version 2026-07-28](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture) (Model Context Protocol, read December 2026)
- [Not what you've signed up for: indirect prompt injection](https://arxiv.org/pdf/2302.12173) (Greshake et al., 2023)
- [The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) (Willison, 2025)
- [AgentDojo](https://arxiv.org/abs/2406.13352) (Debenedetti et al., 2024)
- [Defeating Prompt Injections by Design (CaMeL)](https://arxiv.org/abs/2503.18813) (Debenedetti et al., 2025)
- [MCP threat modelling and tool poisoning](https://arxiv.org/abs/2603.22489) (Huang et al., 2026)
- [The Berkeley Function Calling Leaderboard](https://proceedings.mlr.press/v267/patil25a.html) (Patil et al., 2025)
- [τ-bench](https://arxiv.org/abs/2406.12045) (Yao et al., 2024)
- [MCP-Atlas](https://arxiv.org/abs/2602.00933) (Bandi et al., 2026)
