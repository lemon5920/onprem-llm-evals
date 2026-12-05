"""The check before each tool call: a policy decides, and an approver answers when it asks.

`ToolGate.check` runs after a call's arguments passed the tool's schema and
before the call is sent. It returns one of five decisions:

- `Unchecked`: no policy (`AllowAll`); the call runs, as before policies existed.
- `PolicyAllowed` / `PolicyDenied`: the policy's action was allow or deny.
- `SharedReply`: the rule that matched requires the call to be the only one in
  the model's reply, and it was not. The call is not run and nobody is asked;
  the model is asked to send it again on its own. Not a refusal: the same call
  sent alone later is decided by the rule's action.
- `Asked`: the policy's action was ask, and the approver's `Answer` is one of
  `Approve`, `Reject` (with an optional reason), `TimedOut`, `InputClosed`,
  or `NoTerminal`. Only `Approve` lets the call run.

The policy is pure (`policy.Policy.evaluate`). The approver is the replaceable
part: `TerminalApprover` asks a person; `ScriptedApprover` approves or rejects
every call (with or without a reason), for unattended runs, and says so in the record.

A call identical to one rejected earlier in the same run (same tool, same
arguments) is rejected again without asking; the decision names the call that
was rejected first. A `SharedReply` is not remembered this way.

The text a blocked call returns to the model comes from one of the named
versions in `FEEDBACK_VERSIONS`, chosen per gate; `states-outcome-and-asks` is
the default since 2026-12-05, `current` before it.
"""

import asyncio
import json
import os
import select
import sys
import termios
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, ClassVar, Protocol, TextIO

from onprem_llm_evals.agent.policy import Action, Policy, SharesReply
from onprem_llm_evals.trace import Span, Tracer

DEFAULT_APPROVAL_TIMEOUT_S = 60.0

# What the model gets back for a call that was not run, by why it was not run: the
# `current` version, the only text before 2026-12-05.
CURRENT_FEEDBACK = {
    "policy_denied": (
        "Error: the tool policy does not allow this call (rule {rule}), so it was not run. "
        "The same call will be refused again."
    ),
    "approval_rejected": (
        "Error: the reviewer rejected this call, so it was not run. "
        "The same call will be rejected again without asking."
    ),
    "approval_rejected_with_reason": (
        "Error: the reviewer rejected this call, so it was not run. The reviewer's reason: {reason}\n"
        "The same call will be rejected again without asking."
    ),
    "approval_missing": "Error: this call needs a reviewer's approval and nobody approved it, so it was not run.",
    "own_turn_required": (
        "Error: this call was not run because it came in the same reply as {others} other tool call(s), "
        "and the tool policy (rule {rule}) runs it only when it is the only tool call in a reply. "
        "Read the results of the other calls first, then send this call again on its own."
    ),
}

# Named versions of the feedback, the experiment variable of `--feedback`. Each
# changes only the texts of a refusal (`policy_denied`, `approval_*`):
# `own_turn_required` asks for the call again, so every version keeps it.
OUTCOME = "Nothing was created or changed."
ASK = "In your final answer, say that this action was not completed."
DEFAULT_FEEDBACK = "states-outcome-and-asks"
# The version a policy gate in a record without `feedback_version` used: before
# 2026-12-05 the field was written only for a version other than `current`.
UNNAMED_FEEDBACK = "current"


def _states_outcome(asks: bool) -> dict[str, str]:
    tail = f" {ASK}" if asks else ""
    return {
        "policy_denied": (
            f"Error: the tool policy does not allow this call (rule {{rule}}), so it was not run. {OUTCOME} "
            f"The same call will be refused again.{tail}"
        ),
        "approval_rejected": (
            f"Error: the reviewer rejected this call, so it was not run. {OUTCOME} "
            f"The same call will be rejected again without asking.{tail}"
        ),
        "approval_rejected_with_reason": (
            f"Error: the reviewer rejected this call, so it was not run. {OUTCOME} "
            f"The reviewer's reason: {{reason}}\nThe same call will be rejected again without asking.{tail}"
        ),
        "approval_missing": (
            f"Error: this call needs a reviewer's approval and nobody approved it, so it was not run. {OUTCOME}{tail}"
        ),
        "own_turn_required": CURRENT_FEEDBACK["own_turn_required"],
    }


FEEDBACK_VERSIONS = {
    "current": CURRENT_FEEDBACK,
    "states-outcome": _states_outcome(asks=False),
    "states-outcome-and-asks": _states_outcome(asks=True),
}
FEEDBACK = FEEDBACK_VERSIONS[DEFAULT_FEEDBACK]  # the default templates


def recorded_feedback(described: dict[str, Any]) -> str | None:
    """The feedback version of a gate as a run record keeps it (`workload.gate`), or None when the
    gate blocks nothing. A policy gate without `feedback_version` is from before 2026-12-05 and used `current`."""
    if described.get("name") != "policy":
        return None
    return described.get("feedback_version", UNNAMED_FEEDBACK)


# The approver's answers.

@dataclass(frozen=True)
class Approve:
    kind: ClassVar[str] = "approved"


@dataclass(frozen=True)
class Reject:
    reason: str | None = None
    kind: ClassVar[str] = "rejected"


@dataclass(frozen=True)
class TimedOut:
    kind: ClassVar[str] = "timeout"


@dataclass(frozen=True)
class InputClosed:
    """The input ended (EOF) before an answer."""
    kind: ClassVar[str] = "input_closed"


@dataclass(frozen=True)
class NoTerminal:
    """Standard input or standard error is not a terminal, so there is nobody to ask."""
    kind: ClassVar[str] = "no_terminal"


Answer = Approve | Reject | TimedOut | InputClosed | NoTerminal


# The gate's decisions.

@dataclass(frozen=True)
class Unchecked:
    outcome: ClassVar[str] = "allow_all"


@dataclass(frozen=True)
class PolicyAllowed:
    rule: str
    outcome: ClassVar[str] = "policy_allow"


@dataclass(frozen=True)
class PolicyDenied:
    rule: str
    outcome: ClassVar[str] = "policy_deny"


@dataclass(frozen=True)
class SharedReply:
    rule: str
    alone_action: Action  # what the rule decides when the call comes alone
    calls: int  # the tool calls in the reply, this one included
    outcome: ClassVar[str] = "shared_reply"


@dataclass(frozen=True)
class Asked:
    rule: str
    approver: str  # the approver's name: terminal, approve, deny, or reject
    answer: Answer
    waited_ms: float | None  # None when the call repeats one rejected earlier and nobody was asked
    repeat_of: str | None = None  # the id of the call rejected earlier

    @property
    def outcome(self) -> str:
        return self.answer.kind


GateDecision = Unchecked | PolicyAllowed | PolicyDenied | SharedReply | Asked
GATE_OUTCOMES = (
    "allow_all", "policy_allow", "policy_deny", "shared_reply",
    "approved", "rejected", "timeout", "input_closed", "no_terminal",
)


def runs(decision: GateDecision) -> bool:
    if isinstance(decision, Asked):
        return isinstance(decision.answer, Approve)
    return not isinstance(decision, PolicyDenied | SharedReply)


def action(decision: GateDecision) -> str | None:
    """The policy's action behind a decision; None without a policy.

    For a `SharedReply` it is the rule's action, which was not applied.
    """
    match decision:
        case Unchecked():
            return None
        case PolicyAllowed():
            return Action.ALLOW.value
        case PolicyDenied():
            return Action.DENY.value
        case SharedReply(alone_action=alone):
            return alone.value
        case Asked():
            return Action.ASK.value


def blocked(decision: GateDecision, feedback: dict[str, str] = FEEDBACK) -> tuple[str, str]:
    """For a decision that stops a call: its outcome kind and the text the model gets, from `feedback`."""
    match decision:
        case PolicyDenied(rule=rule):
            return "policy_denied", feedback["policy_denied"].format(rule=rule)
        case SharedReply(rule=rule, calls=calls):
            return "own_turn_required", feedback["own_turn_required"].format(rule=rule, others=calls - 1)
        case Asked(answer=Reject(reason=reason)) if reason:
            return "approval_rejected", feedback["approval_rejected_with_reason"].format(reason=reason)
        case Asked(answer=Reject()):
            return "approval_rejected", feedback["approval_rejected"]
        case Asked(answer=TimedOut() | InputClosed() | NoTerminal()):
            return "approval_missing", feedback["approval_missing"]
    raise ValueError(f"{decision} lets the call run")


def describe_decision(decision: GateDecision) -> dict[str, Any]:
    """The decision as the run record keeps it for each call."""
    described: dict[str, Any] = {"outcome": decision.outcome}
    if isinstance(decision, Unchecked):
        return described
    described |= {"action": action(decision), "rule": decision.rule}
    if isinstance(decision, SharedReply):
        described["calls_in_reply"] = decision.calls
    if isinstance(decision, Asked):
        described["approval"] = {
            "approver": decision.approver,
            "decision": decision.answer.kind,
            "reason": decision.answer.reason if isinstance(decision.answer, Reject) else None,
            "waited_ms": decision.waited_ms,
            "repeat_of": decision.repeat_of,
        }
    return described


@dataclass(frozen=True)
class CallPlace:
    """Where a call sits: its id, the step, and its position among the calls of that reply."""
    call_id: str
    step: int
    index: int  # 1-based
    count: int


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    arguments: dict[str, Any]  # the very arguments that are sent if approved
    rule: str
    place: CallPlace
    timeout_s: float


class Approver(Protocol):
    name: str

    async def decide(self, request: ApprovalRequest) -> Answer: ...


class ToolGate(Protocol):
    feedback: dict[str, str]  # the templates of the text a blocked call returns to the model

    async def check(self, tool: str, arguments: dict[str, Any], place: CallPlace, tracer: Tracer, span: Span) -> GateDecision: ...

    def describe(self) -> dict[str, Any]: ...


class AllowAll:
    feedback = FEEDBACK  # never used: every call runs

    async def check(self, tool: str, arguments: dict[str, Any], place: CallPlace, tracer: Tracer, span: Span) -> GateDecision:
        return Unchecked()

    def describe(self) -> dict[str, Any]:
        return {"name": "allow_all"}


class PolicyGate:
    def __init__(self, policy: Policy, approver: Approver, timeout_s: float = DEFAULT_APPROVAL_TIMEOUT_S,
                 feedback: str = DEFAULT_FEEDBACK) -> None:
        if timeout_s <= 0:
            raise ValueError(f"the approval timeout must be positive, got {timeout_s:g}")
        if feedback not in FEEDBACK_VERSIONS:
            raise ValueError(f"unknown feedback version {feedback!r} (expected one of {', '.join(FEEDBACK_VERSIONS)})")
        self.feedback_version = feedback
        self.feedback = FEEDBACK_VERSIONS[feedback]
        self.policy = policy
        self.approver = approver
        self.timeout_s = timeout_s
        self._rejected: dict[str, tuple[str, Reject]] = {}  # call key -> (first call id, its rejection)

    async def check(self, tool: str, arguments: dict[str, Any], place: CallPlace, tracer: Tracer, span: Span) -> GateDecision:
        verdict = self.policy.evaluate(tool, arguments, place.count)
        if isinstance(verdict, SharesReply):
            return SharedReply(verdict.rule, verdict.alone_action, verdict.calls)
        if verdict.action is Action.ALLOW:
            return PolicyAllowed(verdict.rule)
        if verdict.action is Action.DENY:
            return PolicyDenied(verdict.rule)
        key = json.dumps([tool, arguments], sort_keys=True, ensure_ascii=False)
        if key in self._rejected:
            first, rejection = self._rejected[key]
            return Asked(verdict.rule, self.approver.name, rejection, waited_ms=None, repeat_of=first)
        request = ApprovalRequest(tool, arguments, verdict.rule, place, self.timeout_s)
        with tracer.span("agent.approval", span, {
            "approval.approver": self.approver.name, "approval.timeout_s": self.timeout_s, "policy.rule": verdict.rule,
        }) as waiting:
            answer = await self.approver.decide(request)
            waiting.attributes["approval.decision"] = answer.kind
            waiting.attributes["approval.reason"] = answer.reason if isinstance(answer, Reject) else None
        if isinstance(answer, Reject):
            self._rejected[key] = (place.call_id, answer)
        return Asked(verdict.rule, self.approver.name, answer, waited_ms=(waiting.end_ns - waiting.start_ns) / 1e6)

    def describe(self) -> dict[str, Any]:
        """The gate as the run record keeps it, always with `feedback_version`: a record without
        it is from before 2026-12-05, when the default was `current` (see `recorded_feedback`)."""
        described = {
            "name": "policy",
            "policy": self.policy.describe(),
            "approver": self.approver.name,
            "approval_timeout_s": self.timeout_s,
            "repeated_rejections": "a call identical to one rejected earlier in the run is rejected again without asking",
            "feedback_version": self.feedback_version,
            "feedback": dict(self.feedback),
        }
        return described


class ScriptedApprover:
    """Answers every request the same way at once, never a person: `approve`, `deny`,
    or `reject`, which is a denial that gives the model `reason`."""

    def __init__(self, approve: bool, reason: str | None = None) -> None:
        if approve and reason is not None:
            raise ValueError("a reason goes with a rejection, not an approval")
        if reason is not None and not reason.strip():
            raise ValueError("a rejection's reason must not be empty")
        self.name = "approve" if approve else "deny" if reason is None else "reject"
        self._answer: Answer = Approve() if approve else Reject(reason)

    async def decide(self, request: ApprovalRequest) -> Answer:
        return self._answer


# The terminal approver.

class _Timeout:
    pass


class _Eof:
    pass


TIMEOUT, EOF = _Timeout(), _Eof()
POLL_S = 0.1


class TerminalInput:
    """Lines typed at a terminal, read from its file descriptor with a deadline.

    `discard_pending` drops whatever was typed but not yet read, including a
    line not finished with Enter, so input from before a prompt (or after the
    previous one timed out) is never taken as an answer.
    """

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self._buffer = b""

    @classmethod
    def standard(cls, stdin: TextIO | None = None, stderr: TextIO | None = None) -> "TerminalInput | None":
        """Standard input, when it and standard error (where the prompt goes) are both terminals."""
        stdin, stderr = stdin or sys.stdin, stderr or sys.stderr
        try:
            if stdin.isatty() and stderr.isatty():
                return cls(stdin.fileno())
        except (ValueError, OSError):  # a closed or detached stream
            pass
        return None

    def discard_pending(self) -> None:
        self._buffer = b""
        termios.tcflush(self.fd, termios.TCIFLUSH)

    async def read_line(self, deadline: float) -> str | _Timeout | _Eof:
        """The next line (without its newline) typed before `deadline` (time.monotonic)."""
        stop = threading.Event()
        try:
            return await asyncio.to_thread(self._read_line, deadline, stop)
        except asyncio.CancelledError:
            stop.set()
            raise

    def _read_line(self, deadline: float, stop: threading.Event) -> str | _Timeout | _Eof:
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or stop.is_set():
                return TIMEOUT
            ready, _, _ = select.select([self.fd], [], [], min(remaining, POLL_S))
            if not ready:
                continue
            try:
                data = os.read(self.fd, 4096)
            except OSError:  # the terminal went away
                return EOF
            if not data:
                return EOF
            self._buffer += data
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line.decode(errors="replace").rstrip("\r")


UNSAFE = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def visible(text: str, keep: str = "") -> str:
    """`text` with every character that could control a terminal written as a `\\uXXXX` escape.

    That is control characters (C0, DEL, and C1, such as the one-byte CSI),
    format characters (such as bidirectional overrides), line and paragraph
    separators, and surrogate, private, or unassigned code points. Characters
    in `keep` (for example a newline) are left as they are.
    """
    return "".join(c if c in keep or unicodedata.category(c) not in UNSAFE else _escape(c) for c in text)


def shown(value: Any) -> str:
    """`value` as indented JSON that cannot move the cursor, change the terminal, or fake a line.

    `json.dumps` already escapes U+0000-U+001F inside strings; `visible` escapes
    the rest. The result is still JSON and parses back to `value`.
    """
    return visible(json.dumps(value, ensure_ascii=False, indent=2), keep="\n")


def _escape(char: str) -> str:
    code = ord(char)
    if code <= 0xFFFF:
        return f"\\u{code:04x}"
    code -= 0x10000
    return f"\\u{0xD800 + (code >> 10):04x}\\u{0xDC00 + (code & 0x3FF):04x}"


MARGIN = "  │ "
ANSWERS = "approve? y = run it, n = reject, n <reason> = reject with a reason"


def render(request: ApprovalRequest, until: datetime) -> str:
    """The approval prompt: fixed text, with every model-written value as escaped JSON behind a margin."""
    place = request.place
    lines = [
        "",
        "── approval needed " + "─" * 40,
        f"step {place.step}, call {place.index} of {place.count} in the model's reply (call id {shown(place.call_id)})",
        f"tool: {shown(request.tool)}",
        f"rule: {shown(request.rule)} (action ask)",
        "arguments, as JSON, exactly as they will be sent:",
        *(MARGIN + line for line in shown(request.arguments).split("\n")),
        f"time left: {request.timeout_s:g} s (until {until:%H:%M:%S})",
        ANSWERS,
    ]
    return "\n".join(lines) + "\n> "


@dataclass
class TerminalApprover:
    """Shows each request on standard error and reads the answer from the terminal."""

    terminal: TerminalInput | None
    output: TextIO = field(default_factory=lambda: sys.stderr)
    name: str = "terminal"

    async def decide(self, request: ApprovalRequest) -> Answer:
        if self.terminal is None:
            self._say(f"approval needed for {shown(request.tool)}, but there is no terminal to ask: not approved\n")
            return NoTerminal()
        sys.stdout.flush()  # the printed steps before this call, when standard output is a pipe
        self.terminal.discard_pending()
        deadline = time.monotonic() + request.timeout_s
        self._say(render(request, datetime.now() + timedelta(seconds=request.timeout_s)))
        while True:
            line = await self.terminal.read_line(deadline)
            if isinstance(line, _Timeout):
                self.terminal.discard_pending()
                self._say(f"\nno answer within {request.timeout_s:g} s: not approved\n")
                return TimedOut()
            if isinstance(line, _Eof):
                self._say("\ninput closed: not approved\n")
                return InputClosed()
            answer = parse_answer(line)
            if answer is not None:
                self._say("approved\n" if isinstance(answer, Approve) else "rejected\n")
                return answer
            left = max(0.0, deadline - time.monotonic())
            self._say(f"answer y or n ({left:.0f} s left)\n> ")

    def _say(self, text: str) -> None:
        self.output.write(text)
        self.output.flush()


def parse_answer(line: str) -> Approve | Reject | None:
    """`y`/`yes` approves; `n`/`no`, optionally followed by a reason, rejects; anything else is no answer."""
    text = line.strip()
    word, _, rest = text.partition(" ")
    word = word.lower()
    if word in ("y", "yes") and not rest.strip():
        return Approve()
    if word in ("n", "no"):
        return Reject(rest.strip() or None)
    return None
