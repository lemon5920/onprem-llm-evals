"""The agent loop: ask the model, run the tools it calls through MCP, feed the
results back, until it answers without calling a tool or the step limit is hit.

A step is one model call and the tool calls it asked for. Two pieces are
replaceable without touching the loop:

- `ToolCallFormat`: how tools reach the model and how calls come back. The
  native format sends the request's `tools` field and reads the response's
  structured `tool_calls`; the prompt format (`prompt_format.PromptFormat`)
  describes the tools in the system message and parses the model's text.
- `ToolGate` (`gate.py`): a check before each tool call runs. Without a
  policy every call runs; with one, a call is allowed, refused, held for
  an approver's answer, or held back because it must be the only call in
  the model's reply and was not.

A reply with no tool calls is the final answer, except one that holds
`<tool_call>` text the server did not parse into a call (`holds_tool_call_text`).
What happens to it is `on_tool_call_text`: `answer` (the default) takes it as
the final answer, as before the option existed; `retry` keeps it in the
conversation as it is, adds a user message (`TOOL_CALL_TEXT_RETRY`) asking for
the call again, and goes on. The retry takes a step; the step limit is its only
limit. The loop never parses the text itself.

Every model call and every tool call is a span under the run's root span; a
tool call's wait for approval and its MCP request are spans under it.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from onprem_llm_evals.agent import gate as gates
from onprem_llm_evals.agent.gate import AllowAll, CallPlace, ToolGate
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

# The opening tag of a tool call in text: what the Hermes parser and the prompt format read.
TOOL_CALL_TAG = "<tool_call>"
ON_TOOL_CALL_TEXT = ("answer", "retry")
DEFAULT_ON_TOOL_CALL_TEXT = "answer"
# What a record without `on_tool_call_text` did: the option did not exist, and the reply was the answer.
UNNAMED_ON_TOOL_CALL_TEXT = "answer"
# The user message `retry` adds after a reply that holds tool-call text.
TOOL_CALL_TEXT_RETRY = (
    "Error: your last message contains tool-call text that was not parsed as a tool call, so no tool was run. "
    "If you need a tool, send the call again with valid JSON arguments; inside a JSON string, write a line break "
    "as \\n. If you need no tool, reply with your final answer."
)

ERROR_KINDS = (
    "malformed_call", "invalid_json", "invalid_arguments", "unknown_tool",
    "policy_denied", "own_turn_required", "approval_rejected", "approval_missing",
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
    """The engine's own tool calling: `tools` in the request, `tool_calls` in the response.

    With `parallel_tool_calls=False` the request also carries
    `"parallel_tool_calls": false`, asking the engine for at most one call per
    reply; without it the field is not sent. Whether the engine honors it is
    the engine's; the loop handles any number of calls either way.
    """

    def __init__(self, parallel_tool_calls: bool | None = None) -> None:
        if parallel_tool_calls not in (None, False):
            raise ValueError("parallel_tool_calls is either left out (None) or false")
        self.parallel_tool_calls = parallel_tool_calls

    def system_prompt(self, base: str, tools: list[dict[str, Any]]) -> str:
        return base

    def request_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"tool_choice": "auto"}
        if self.parallel_tool_calls is not None:
            options["parallel_tool_calls"] = self.parallel_tool_calls
        return options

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
        described: dict[str, Any] = {
            "name": "native",
            "request": "OpenAI `tools` field, one function per MCP tool, `parameters` = the tool's inputSchema",
            "tool_choice": "auto",
            "response": "the assistant message's `tool_calls`",
            "results": "one `tool` message per call, with its tool_call_id",
        }
        if self.parallel_tool_calls is not None:
            described["parallel_tool_calls"] = self.parallel_tool_calls
        return described


@dataclass(frozen=True)
class AgentSettings:
    model: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    max_steps: int = DEFAULT_MAX_STEPS
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S
    system_prompt: str = SYSTEM_PROMPT
    seed: int | None = None  # sent as the request's `seed` when given

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"the step limit must be at least 1, got {self.max_steps}")

    def request(
        self, messages: list[AnyMessage], tools: list[dict[str, Any]] | None = None, options: dict[str, Any] | None = None,
    ) -> ChatRequest:
        """A chat request; the tool format adds `tools` and its own fields such as `tool_choice`."""
        sent = dict(options or {})
        if self.seed is not None:
            sent["seed"] = self.seed
        return ChatRequest(
            model=self.model, messages=messages, max_tokens=self.max_tokens,
            temperature=self.temperature, stream=False, options=sent, tools=tools,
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

    def gate_outcomes(self) -> dict[str, int]:
        """How many calls the gate decided each way; calls stopped before the gate are not counted."""
        found = Counter(c["gate"]["outcome"] for step in self.steps for c in step["tool_calls"] if c.get("gate"))
        return {outcome: found[outcome] for outcome in gates.GATE_OUTCOMES}

    def tool_call_text_replies(self) -> int:
        return sum(1 for step in self.steps if step["tool_call_text"])

    def tokens(self) -> dict[str, int]:
        return {
            "prompt": sum(r.usage.prompt_tokens for r in self.results if r.usage),
            "completion": sum(r.usage.completion_tokens for r in self.results if r.usage),
        }


def holds_tool_call_text(content: str | None) -> bool:
    """A reply that holds tool-call text; read only for a reply with no parsed tool call. The one test both
    the loop (`on_tool_call_text`) and the task set's answer column (`tool_call_text`) use."""
    return content is not None and TOOL_CALL_TAG in content


def describe_on_tool_call_text(mode: str) -> dict[str, Any]:
    """The option as a run record keeps it, always: `mode`, and for `retry` the message it sends."""
    return {"mode": mode, "message": TOOL_CALL_TEXT_RETRY} if mode == "retry" else {"mode": mode}


def recorded_on_tool_call_text(workload: dict[str, Any]) -> str:
    """The mode of a record (an `agent run` or a task set); one without the field is from before the option."""
    return workload.get("on_tool_call_text", {}).get("mode", UNNAMED_ON_TOOL_CALL_TEXT)


def recorded_tool_call_text_replies(results: dict[str, Any]) -> int:
    """How many replies of an `agent run` held tool-call text. A record from before the option has no count:
    its replies are read from its steps with the same test, a reply with no tool call that holds the tag."""
    if "tool_call_text_replies" in results:
        return results["tool_call_text_replies"]
    return sum(1 for step in results["steps"] if not step["tool_calls"] and holds_tool_call_text(step.get("content")))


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
    """How a printed step names a call and its arguments, with nothing in them that could control the terminal."""
    name = gates.visible(call.name) if call.problem is None else "(malformed call)"
    return f"{name} {gates.visible(call.arguments)}"


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return gates.visible(flat if len(flat) <= limit else flat[: limit - 3] + "...")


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
        on_tool_call_text: str = DEFAULT_ON_TOOL_CALL_TEXT,
    ) -> None:
        if on_tool_call_text not in ON_TOOL_CALL_TEXT:
            raise ValueError(f"unknown on_tool_call_text {on_tool_call_text!r} (expected one of {', '.join(ON_TOOL_CALL_TEXT)})")
        self.on_tool_call_text = on_tool_call_text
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
            record: dict[str, Any] = {"step": step, "request": request_result(result), "content": result.content,
                                      "tool_calls": [], "tool_call_text": False}
            outcome.steps.append(record)
            if result.error:
                self.emit(f"step {step}: model call failed: {result.error}")
                outcome.stop_reason = "model_error"
                return outcome
            calls = self.format.calls(result, step)
            outcome.messages.append(self.format.assistant_message(result))
            self.emit(f"step {step}: {self._summary(result, calls)}")
            if not calls and holds_tool_call_text(result.content):
                record["tool_call_text"] = True
                action = self._tool_call_text(step, root)
                if action == "retry":
                    outcome.messages.append({"role": "user", "content": TOOL_CALL_TEXT_RETRY})
                    continue
                if action == "step_limit":
                    outcome.stop_reason = "step_limit"
                    return outcome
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
                    self.emit(f"  -> {_label(c)} (not run)")
                self.emit(f"stop: step limit of {self.settings.max_steps} reached with {len(calls)} tool call(s) not run")
                outcome.stop_reason = "step_limit"
                return outcome
            results = []
            for index, tool_call in enumerate(calls, start=1):
                entry = await self._run_tool(tool_call, CallPlace(tool_call.id, step, index, len(calls)), root)
                record["tool_calls"].append(entry)
                if entry["outcome"] != "ok":
                    outcome.errors[entry["outcome"]] += 1
                results.append((tool_call, entry["result"]))
            outcome.messages.extend(self.format.result_messages(results))
        raise AssertionError("unreachable: the last step returns")

    def _tool_call_text(self, step: int, root: Span) -> str:
        """What happens to a reply that holds tool-call text: `answer`, `retry`, or `step_limit` (retry at the last step)."""
        action = self.on_tool_call_text
        if action == "retry" and step == self.settings.max_steps:
            action = "step_limit"
        with self.tracer.span("agent.tool_call_text", root, {
            "agent.step": step, "agent.on_tool_call_text": self.on_tool_call_text, "agent.tool_call_text.action": action,
        }):
            pass
        if action == "retry":
            self.emit("  tool-call text the server did not parse: no tool was run; asked the model to send it again")
        elif action == "step_limit":
            self.emit(f"stop: step limit of {self.settings.max_steps} reached on tool-call text the server did not parse")
        return action

    def _summary(self, result: CallResult, calls: list[ToolCall]) -> str:
        usage = result.usage
        tokens = f"prompt {usage.prompt_tokens} tokens, completion {usage.completion_tokens}" if usage else "no usage"
        what = f"{len(calls)} tool call(s)" if calls else (
            "tool-call text" if holds_tool_call_text(result.content) else "answer")
        return f"{what} ({tokens}, finish_reason={result.finish_reason})"

    async def _run_tool(self, tool_call: ToolCall, place: CallPlace, root: Span) -> dict[str, Any]:
        attributes = {
            "agent.step": place.step, "tool.name": tool_call.name, "tool.call_id": tool_call.id,
            "tool.arguments": tool_call.arguments[:SPAN_ARGUMENT_CHARS],
        }
        self.emit(f"  -> {_label(tool_call)}")
        with self.tracer.span("agent.tool_call", root, attributes) as span:
            done = await self._execute(tool_call, place, span)
            span.attributes.update({
                "tool.outcome": done.kind, "tool.is_error": done.kind != "ok", "tool.executed": done.executed,
                "tool.result_chars": len(done.text),
            })
            if done.kind != "ok":
                span.status = "error"
        shown = _one_line(done.text, PRINTED_RESULT_CHARS)
        self.emit(f"     <- {len(done.text)} chars: {shown}" if done.kind == "ok" else f"     <- {done.kind}: {shown}")
        decision = done.decision
        return {
            "id": tool_call.id, "name": tool_call.name, "arguments": tool_call.arguments,
            "outcome": done.kind, "result": done.text, "result_chars": len(done.text),
            "gate": gates.describe_decision(decision) if decision is not None else None,
            "executed": done.executed,
            "duration_ms": _ms(span),
            "approval_ms": decision.waited_ms if isinstance(decision, gates.Asked) else None,
            "execution_ms": done.execution_ms,
            "span_id": span.span_id,
        }

    async def _execute(self, tool_call: ToolCall, place: CallPlace, span: Span) -> "_Done":
        """What happened to a call: its outcome kind, the text the model gets back, and the gate's decision."""
        if tool_call.problem is not None:
            return _Done("malformed_call", f"Error: {tool_call.problem}")
        tool = self.tools.get(tool_call.name)
        if tool is None:
            return _Done("unknown_tool", f"Error: there is no tool named {tool_call.name!r}. Available tools: {sorted(self.tools)}.")
        try:
            arguments = json.loads(tool_call.arguments) if tool_call.arguments.strip() else {}
        except json.JSONDecodeError as error:
            return _Done("invalid_json", f"Error: the arguments are not valid JSON ({error}). Send a JSON object.")
        if not isinstance(arguments, dict):
            return _Done("invalid_arguments", f"Error: the arguments must be a JSON object, not {type(arguments).__name__}.")
        problems = jsonschema.errors(arguments, tool.get("inputSchema", {}), "arguments")
        if problems:
            return _Done("invalid_arguments", f"Error: invalid arguments for {tool_call.name}: " + "; ".join(problems))
        decision = await self.gate.check(tool_call.name, arguments, place, self.tracer, span)
        span.attributes["gate.outcome"] = decision.outcome
        if not isinstance(decision, gates.Unchecked):
            span.attributes["policy.action"] = gates.action(decision)
            span.attributes["policy.rule"] = decision.rule
        if isinstance(decision, gates.SharedReply):
            span.attributes["gate.calls_in_reply"] = decision.calls
        if isinstance(decision, gates.Asked) and decision.repeat_of is not None:
            span.attributes["gate.repeat_of"] = decision.repeat_of
        if not gates.runs(decision):
            kind, text = gates.blocked(decision, self.gate.feedback)
            return _Done(kind, text, decision)
        # The arguments sent are the object the gate checked (and an approver was shown).
        with self.tracer.span("mcp.tools_call", span, {"tool.name": tool_call.name}) as sending:
            kind, text = await self._send(tool_call.name, arguments)
            sending.attributes["tool.outcome"] = kind
        return _Done(kind, text, decision, executed=True, execution_ms=_ms(sending))

    async def _send(self, name: str, arguments: dict[str, Any]) -> tuple[str, str]:
        try:
            result = await self.mcp.call_tool(
                name, arguments, meta={RUN_ID_META: self.run_id}, timeout=self.settings.tool_timeout_s,
            )
        except McpTimeout:
            return "timeout", f"Error: {name} did not answer within {self.settings.tool_timeout_s:g} s."
        except McpTransportError as error:
            return "transport_error", f"Error: the tool server could not be reached: {error}"
        except RpcError as error:
            return "protocol_error", f"Error: the tool server refused the call: {error.message}"
        text = result_text(result)
        if result.get("isError"):
            return "tool_error", f"Error: {text}"
        return "ok", text


@dataclass(frozen=True)
class _Done:
    kind: str
    text: str
    decision: gates.GateDecision | None = None  # None when the call stopped before the gate
    executed: bool = False  # sent to the MCP server
    execution_ms: float | None = None


def _ms(span: Span) -> float | None:
    return (span.end_ns - span.start_ns) / 1e6 if span.end_ns is not None else None


def time_ms(tracer: Tracer, root: Span) -> dict[str, float]:
    """The run's time split by what it was spent on, from the run's spans (one tracer per run)."""
    def total(name: str) -> float:
        return round(sum(_ms(span) or 0.0 for span in tracer.spans if span.name == name), 3)
    return {
        "run": round(_ms(root) or 0.0, 3),
        "model": total("chat.completions"),
        "approval": total("agent.approval"),
        "tool_execution": total("mcp.tools_call"),
    }
