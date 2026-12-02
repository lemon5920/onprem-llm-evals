"""The prompt tool-call format: the request carries no `tools` field, the
system message lists the tools and one calling convention, and the client
reads calls out of the model's text.

The convention: each call is one JSON object, `{"name": ..., "arguments": {...}}`,
between `<tool_call>` and `</tool_call>`. It is the form Qwen2.5's own chat
template teaches for tool calls, so a 7B model of that family follows it
without the template's help, and the fixed tags let a parser read it
strictly. Results go back in one ordinary `user` message per turn, one
`<tool_response>` block per call, which any chat template accepts.

How a reply is read:

- No `<tool_call>` and no `</tool_call>` anywhere: the reply is the final answer.
- Each `<tool_call>` ... `</tool_call>` pair is one call; several pairs are
  several calls, run in the order written. Text outside the pairs is kept in
  the conversation and the record but is not an answer.
- A pair whose body is not a JSON object with a non-empty string `name` and
  an object `arguments` (which may be left out, meaning `{}`), or that has
  any other key, is a malformed call: not run, and the reason goes back to
  the model as a `malformed_call` error.
- A `<tool_call>` with no `</tool_call>` before the next `<tool_call>` or
  the end of the reply is malformed too; when the reply stopped at
  `max_tokens` the error says so. A `</tool_call>` with no opening tag is
  malformed. So a reply that clearly attempted a call is never taken as the
  final answer.
"""

import json
from typing import Any

from onprem_llm_evals.chat import AnyMessage, CallResult
from onprem_llm_evals.agent.loop import ToolCall

OPEN, CLOSE = "<tool_call>", "</tool_call>"

TOOLS_PLACEHOLDER = "{tools}"
INSTRUCTIONS = """\
# Tools

You have the tools below, one per line. Each is a JSON object with the tool's name, what it does, and the JSON Schema of its arguments.

{tools}

To call a tool, write a JSON object with the tool's name and its arguments between <tool_call> and </tool_call>, like this:
<tool_call>
{"name": "tool_name", "arguments": {"argument_name": "value"}}
</tool_call>
Write one <tool_call> block per call. You may write several blocks in one reply; they run in the order you write them. \
The results come back in the next user message, one <tool_response> block per call, in the same order. \
When you need no tool, reply without any <tool_call> block; that reply is your final answer."""

FIX_HINT = 'Write each call as <tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>.'


def render_tools(tools: list[dict[str, Any]]) -> str:
    return "\n".join(
        json.dumps({"name": t["name"], "description": t.get("description", ""), "parameters": t["inputSchema"]},
                   ensure_ascii=False)
        for t in tools
    )


def parse_calls(text: str, step: int, stopped_at_length: bool) -> list[ToolCall]:
    """The calls in a reply, malformed ones included (see the module docstring)."""
    calls: list[ToolCall] = []

    def add(name: str, arguments: str, problem: str | None = None) -> None:
        calls.append(ToolCall(id=f"call-{step}-{len(calls)}", name=name, arguments=arguments, problem=problem))

    position = 0
    while True:
        opening, closing = text.find(OPEN, position), text.find(CLOSE, position)
        if opening == -1 and closing == -1:
            return calls
        if closing != -1 and (opening == -1 or closing < opening):
            add("", "", f"a {CLOSE} has no {OPEN} before it. {FIX_HINT}")
            position = closing + len(CLOSE)
            continue
        start = opening + len(OPEN)
        closing, following = text.find(CLOSE, start), text.find(OPEN, start)
        if closing == -1 or (following != -1 and following < closing):
            end = following if following != -1 else len(text)
            if following == -1 and stopped_at_length:
                problem = f"the reply reached max_tokens before {CLOSE}, so the call was cut off and not run"
            else:
                problem = f"a {OPEN} is not closed with {CLOSE}. {FIX_HINT}"
            add("", text[start:end].strip(), problem)
            position = end
            continue
        name, arguments, problem = _read(text[start:closing])
        add(name, arguments, problem)
        position = closing + len(CLOSE)


def _read(body: str) -> tuple[str, str, str | None]:
    """The name, the arguments as JSON text, and the problem if the body is not a valid call."""
    raw = body.strip()
    try:
        call = json.loads(raw)
    except json.JSONDecodeError as error:
        return "", raw, f"the text between {OPEN} and {CLOSE} is not valid JSON ({error}). {FIX_HINT}"
    if not isinstance(call, dict):
        return "", raw, f"the text between {OPEN} and {CLOSE} must be a JSON object, not {type(call).__name__}. {FIX_HINT}"
    name = call.get("name")
    if not isinstance(name, str) or not name:
        return "", raw, f"the call has no tool name (a non-empty string \"name\"). {FIX_HINT}"
    extra = sorted(set(call) - {"name", "arguments"})
    if extra:
        return name, raw, f"the call has keys other than \"name\" and \"arguments\": {extra}. {FIX_HINT}"
    arguments = call.get("arguments", {})
    if not isinstance(arguments, dict):
        return name, raw, f"\"arguments\" must be a JSON object, not {type(arguments).__name__}. {FIX_HINT}"
    return name, json.dumps(arguments, ensure_ascii=False), None


class PromptFormat:
    """Tools described in the system message; calls parsed from the model's text."""

    def system_prompt(self, base: str, tools: list[dict[str, Any]]) -> str:
        if not tools:
            return base
        return base + "\n\n" + INSTRUCTIONS.replace(TOOLS_PLACEHOLDER, render_tools(tools))

    def request_tools(self, tools: list[dict[str, Any]]) -> None:
        return None

    def request_options(self) -> dict[str, Any]:
        return {}

    def calls(self, result: CallResult, step: int) -> list[ToolCall]:
        return parse_calls(result.content or "", step, result.finish_reason == "length")

    def assistant_message(self, result: CallResult) -> AnyMessage:
        return {"role": "assistant", "content": result.content or ""}

    def result_messages(self, results: list[tuple[ToolCall, str]]) -> list[AnyMessage]:
        blocks = [
            f"<tool_response name={json.dumps(call.name, ensure_ascii=False)}>\n{content}\n</tool_response>"
            for call, content in results
        ]
        return [{"role": "user", "content": "\n".join(blocks)}]

    def describe(self) -> dict[str, Any]:
        return {
            "name": "prompt",
            "request": "no `tools` field and no `tool_choice`; the tools and the calling convention follow the system prompt",
            "instructions": INSTRUCTIONS,
            "tool_rendering": f"{TOOLS_PLACEHOLDER} is one JSON object per tool: name, description, and parameters (the inputSchema)",
            "response": f"one JSON object {{\"name\", \"arguments\"}} per {OPEN}...{CLOSE} block in the assistant's text",
            "malformed": "a block that is not a valid call, an unclosed or unopened tag: not run, a `malformed_call` error",
            "results": "one `user` message per turn, one <tool_response name=\"...\"> block per call, in call order",
        }
