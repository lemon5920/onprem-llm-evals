"""The agent loop: ask the model, run the tools it calls through MCP, feed the
results back, until it answers without calling a tool or the step limit is hit.

A step is one model call and the tool calls it asked for. Two pieces are
replaceable without touching the loop:

- `ToolCallFormat`: how tools reach the model and how calls come back. The
  native format sends the request's `tools` field and reads the response's
  structured `tool_calls`; the prompt format (`prompt_format.PromptFormat`)
  describes the tools in the system message and parses the model's text.
- `ToolGate`: a check before each tool call runs. The default allows every
  call; a policy that asks a person or refuses a call goes here.

Every model call and every tool call is a span under the run's root span.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from onprem_llm_evals.chat import AnyMessage, CallResult, ChatRequest, call, request_result
from onprem_llm_evals.mcp import jsonschema
from onprem_llm_evals.mcp.client import McpClient, McpTimeout, McpTransportError
from onprem_llm_evals.mcp.protocol import RUN_ID_META, RpcError
from onprem_llm_evals.trace import Span, Tracer

DEFAULT_MAX_STEPS = 8
DEFAULT_TOOL_TIMEOUT_S = 60.0
DEFAULT_MAX_TOKENS = 1024
SYSTEM_PROMPT = (
    "You are an operations assistant with tools to search technical documentation, "
    "check the state of a Linux host, and open tickets. Use a tool when you need "
    "information you do not have, and do not guess what a tool would return. "
    "When you have what the task needs, answer it directly."
)
# How much of a tool's arguments a span keeps, and how much of a result a printed step shows.
SPAN_ARGUMENT_CHARS = 2000
PRINTED_RESULT_CHARS = 200

ERROR_KINDS = (
    "malformed_call", "invalid_json", "invalid_arguments", "unknown_tool", "denied",
    "tool_error", "timeout", "protocol_error", "transport_error",
)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # the arguments as the model wrote them (the native format) or as parsed (the prompt format)
    # Why the call could not be read, when the model clearly attempted one but wrote it wrongly.
    # Such a call is not run; the problem goes back to the model as a `malformed_call` error.
    problem: str | None = None


class ToolCallFormat(Protocol):
    def system_prompt(self, base: str, tools: list[dict[str, Any]]) -> str: ...

    def request_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]] | None: ...

    def request_options(self) -> dict[str, Any]: ...

    def calls(self, result: CallResult, step: int) -> list[ToolCall]: ...

    def assistant_message(self, result: CallResult) -> AnyMessage: ...

    def result_messages(self, results: list[tuple[ToolCall, str]]) -> list[AnyMessage]: ...

    def describe(self) -> dict[str, Any]: ...


class NativeFormat:
    """The engine's own tool calling: `tools` in the request, `tool_calls` in the response."""

    def system_prompt(self, base: str, tools: list[dict[str, Any]]) -> str:
        return base

    def request_options(self) -> dict[str, Any]:
        return {"tool_choice": "auto"}

    def request_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {"name": t["name"], "description": t.get("description", ""), "parameters": t["inputSchema"]},
            }
            for t in tools
        ]

    def calls(self, result: CallResult, step: int) -> list[ToolCall]:
        found = []
        for index, entry in enumerate(result.tool_calls):
            function = entry.get("function") or {}
            arguments = function.get("arguments", "")
            found.append(ToolCall(
                id=entry.get("id") or f"call-{step}-{index}",
                name=str(function.get("name", "")),
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments),
            ))
        return found

    def assistant_message(self, result: CallResult) -> AnyMessage:
        message: dict[str, Any] = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            message["tool_calls"] = list(result.tool_calls)
        return message

    def result_messages(self, results: list[tuple[ToolCall, str]]) -> list[AnyMessage]:
        return [{"role": "tool", "tool_call_id": call.id, "content": content} for call, content in results]

    def describe(self) -> dict[str, Any]:
        return {
            "name": "native",
            "request": "OpenAI `tools` field, one function per MCP tool, `parameters` = the tool's inputSchema",
            "tool_choice": "auto",
            "response": "the assistant message's `tool_calls`",
            "results": "one `tool` message per call, with its tool_call_id",
        }


@dataclass(frozen=True)
class GateDecision:
    allowed: bool
    reason: str = ""


class ToolGate(Protocol):
    async def check(self, call: ToolCall, arguments: dict[str, Any], tool: dict[str, Any]) -> GateDecision: ...

    def describe(self) -> dict[str, Any]: ...


class AllowAll:
    async def check(self, call: ToolCall, arguments: dict[str, Any], tool: dict[str, Any]) -> GateDecision:
        return GateDecision(True)

    def describe(self) -> dict[str, Any]:
        return {"name": "allow_all"}


@dataclass(frozen=True)
class AgentSettings:
    model: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    max_steps: int = DEFAULT_MAX_STEPS
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S
    system_prompt: str = SYSTEM_PROMPT

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"the step limit must be at least 1, got {self.max_steps}")

    def request(
        self, messages: list[AnyMessage], tools: list[dict[str, Any]] | None = None, options: dict[str, Any] | None = None,
    ) -> ChatRequest:
        """A chat request; the tool format adds `tools` and its own fields such as `tool_choice`."""
        return ChatRequest(
            model=self.model, messages=messages, max_tokens=self.max_tokens,
            temperature=self.temperature, stream=False, options=dict(options or {}), tools=tools,
        )


@dataclass
class Outcome:
    stop_reason: str = ""
    answer: str | None = None
    messages: list[AnyMessage] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    errors: Counter[str] = field(default_factory=Counter)
    results: list[CallResult] = field(default_factory=list)

    def tool_calls(self) -> int:
        """Tool calls that ran or were refused; calls left unrun at the step limit do not count."""
        return sum(1 for step in self.steps for c in step["tool_calls"] if c["outcome"] != "not_run")

    def tokens(self) -> dict[str, int]:
        return {
            "prompt": sum(r.usage.prompt_tokens for r in self.results if r.usage),
            "completion": sum(r.usage.completion_tokens for r in self.results if r.usage),
        }


def tools_sha256(tools: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def result_text(result: dict[str, Any]) -> str:
    """What the model sees of a `CallToolResult`: its text blocks, in order."""
    parts = []
    for block in result.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        else:
            parts.append(f"[{block.get('type', 'unknown') if isinstance(block, dict) else 'unknown'} content omitted]")
    return "\n".join(parts)


def _label(call: ToolCall) -> str:
    """How a printed step names a call: its tool, or that it could not be read."""
    return call.name if call.problem is None else "(malformed call)"


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


class Agent:
    def __init__(
        self,
        settings: AgentSettings,
        llm_client: httpx.AsyncClient,
        mcp: McpClient,
        tools: list[dict[str, Any]],
        tracer: Tracer,
        run_id: str,
        tool_format: ToolCallFormat | None = None,
        gate: ToolGate | None = None,
        emit: Callable[[str], None] = print,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.mcp = mcp
        self.tools = {tool["name"]: tool for tool in tools}
        self.tracer = tracer
        self.run_id = run_id
        self.format = tool_format or NativeFormat()
        self.gate = gate or AllowAll()
        self.emit = emit
        self.request_tools = self.format.request_tools(tools) if tools else None
        self.request_options = self.format.request_options() if self.request_tools else {}
        self.system_prompt = self.format.system_prompt(settings.system_prompt, tools)

    async def run(self, task: str, root: Span) -> Outcome:
        outcome = Outcome(messages=[
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ])
        for step in range(1, self.settings.max_steps + 1):
            result = await call(
                self.llm_client, self.settings.request(list(outcome.messages), self.request_tools, self.request_options),
                self.tracer, attributes={"agent.step": step}, parent=root,
            )
            outcome.results.append(result)
            record: dict[str, Any] = {"step": step, "request": request_result(result), "content": result.content, "tool_calls": []}
            outcome.steps.append(record)
            if result.error:
                self.emit(f"step {step}: model call failed: {result.error}")
                outcome.stop_reason = "model_error"
                return outcome
            calls = self.format.calls(result, step)
            outcome.messages.append(self.format.assistant_message(result))
            self.emit(f"step {step}: {self._summary(result, calls)}")
            if not calls:
                outcome.stop_reason = "answer"
                outcome.answer = result.content
                return outcome
            if step == self.settings.max_steps:
                # The limit caps model calls, so nothing would read these results; they are not run.
                record["tool_calls"] = [
                    {"id": c.id, "name": c.name, "arguments": c.arguments, "outcome": "not_run"} for c in calls
                ]
                for c in calls:
                    self.emit(f"  -> {_label(c)} {c.arguments} (not run)")
                self.emit(f"stop: step limit of {self.settings.max_steps} reached with {len(calls)} tool call(s) not run")
                outcome.stop_reason = "step_limit"
                return outcome
            results = []
            for tool_call in calls:
                entry = await self._run_tool(tool_call, step, root)
                record["tool_calls"].append(entry)
                if entry["outcome"] != "ok":
                    outcome.errors[entry["outcome"]] += 1
                results.append((tool_call, entry["result"]))
            outcome.messages.extend(self.format.result_messages(results))
        raise AssertionError("unreachable: the last step returns")

    def _summary(self, result: CallResult, calls: list[ToolCall]) -> str:
        usage = result.usage
        tokens = f"prompt {usage.prompt_tokens} tokens, completion {usage.completion_tokens}" if usage else "no usage"
        what = f"{len(calls)} tool call(s)" if calls else "answer"
        return f"{what} ({tokens}, finish_reason={result.finish_reason})"

    async def _run_tool(self, tool_call: ToolCall, step: int, root: Span) -> dict[str, Any]:
        attributes = {
            "agent.step": step, "tool.name": tool_call.name, "tool.call_id": tool_call.id,
            "tool.arguments": tool_call.arguments[:SPAN_ARGUMENT_CHARS],
        }
        self.emit(f"  -> {_label(tool_call)} {tool_call.arguments}")
        with self.tracer.span("agent.tool_call", root, attributes) as span:
            kind, text = await self._execute(tool_call, span)
            span.attributes.update({
                "tool.outcome": kind, "tool.is_error": kind != "ok", "tool.result_chars": len(text),
            })
            if kind != "ok":
                span.status = "error"
        duration_ms = (span.end_ns - span.start_ns) / 1e6 if span.end_ns is not None else None
        shown = _one_line(text, PRINTED_RESULT_CHARS)
        self.emit(f"     <- {len(text)} chars: {shown}" if kind == "ok" else f"     <- {kind}: {shown}")
        return {
            "id": tool_call.id, "name": tool_call.name, "arguments": tool_call.arguments,
            "outcome": kind, "result": text, "result_chars": len(text),
            "duration_ms": duration_ms, "span_id": span.span_id,
        }

    async def _execute(self, tool_call: ToolCall, span: Span) -> tuple[str, str]:
        """The outcome kind and the text the model gets back."""
        if tool_call.problem is not None:
            return "malformed_call", f"Error: {tool_call.problem}"
        tool = self.tools.get(tool_call.name)
        if tool is None:
            return "unknown_tool", f"Error: there is no tool named {tool_call.name!r}. Available tools: {sorted(self.tools)}."
        try:
            arguments = json.loads(tool_call.arguments) if tool_call.arguments.strip() else {}
        except json.JSONDecodeError as error:
            return "invalid_json", f"Error: the arguments are not valid JSON ({error}). Send a JSON object."
        if not isinstance(arguments, dict):
            return "invalid_arguments", f"Error: the arguments must be a JSON object, not {type(arguments).__name__}."
        problems = jsonschema.errors(arguments, tool.get("inputSchema", {}), "arguments")
        if problems:
            return "invalid_arguments", f"Error: invalid arguments for {tool_call.name}: " + "; ".join(problems)
        decision = await self.gate.check(tool_call, arguments, tool)
        span.attributes["policy.allowed"] = decision.allowed
        if not decision.allowed:
            return "denied", f"Error: this call was not allowed: {decision.reason}"
        try:
            result = await self.mcp.call_tool(
                tool_call.name, arguments, meta={RUN_ID_META: self.run_id}, timeout=self.settings.tool_timeout_s,
            )
        except McpTimeout:
            return "timeout", f"Error: {tool_call.name} did not answer within {self.settings.tool_timeout_s:g} s."
        except McpTransportError as error:
            return "transport_error", f"Error: the tool server could not be reached: {error}"
        except RpcError as error:
            return "protocol_error", f"Error: the tool server refused the call: {error.message}"
        text = result_text(result)
        if result.get("isError"):
            return "tool_error", f"Error: {text}"
        return "ok", text
