"""Tool policy: which tool calls run, which need a person's approval, which are refused.

A policy is a TOML file: a required `default` action and an ordered list of
`[[rule]]` tables. Rules are tried top to bottom; the first one that matches a
call decides its action, and a call no rule matches gets the default.

    default = "deny"

    [[rule]]
    id = "tickets-low"
    tools = ["create_ticket"]
    action = "allow"
    when.severity = { in = ["low"] }

A rule names one or more tools. Its optional `when` table holds conditions on
the tool's top-level arguments, all of which must hold: `{ equals = value }`
or `{ in = [values] }`. A condition on an argument the call does not carry does
not hold; tool defaults are not filled in.

Reading is strict: a missing `default`, an unknown action, a repeated rule id,
or an unknown field is refused. Once the MCP server's tools are known, a rule
that names a tool the server does not have, a condition on a parameter the
tool's input schema does not declare, or a condition value the schema would
refuse is refused too, so a typo cannot quietly make a rule match nothing.

`Policy.evaluate` is pure: a tool name and validated arguments in, an action
and the id of the rule that decided it (or `default`) out.
"""

import hashlib
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from onprem_llm_evals.mcp import jsonschema

DEFAULT_RULE = "default"
TOP_FIELDS = ("default", "rule")
RULE_FIELDS = ("id", "tools", "when", "action")
OPERATORS = ("equals", "in")
Scalar = str | int | float | bool


class Action(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class PolicyError(Exception):
    """A policy file that cannot be used; the message names the file, rule, and field."""


@dataclass(frozen=True)
class Verdict:
    action: Action
    rule: str  # the id of the rule that matched, or DEFAULT_RULE


@dataclass(frozen=True)
class Condition:
    parameter: str
    operator: str  # "equals" or "in"
    values: tuple[Scalar, ...]  # one value for "equals"

    def holds(self, arguments: dict[str, Any]) -> bool:
        if self.parameter not in arguments:
            return False
        return any(_same(arguments[self.parameter], value) for value in self.values)

    def describe(self) -> dict[str, Any]:
        return {self.operator: self.values[0] if self.operator == "equals" else list(self.values)}


@dataclass(frozen=True)
class Rule:
    id: str
    tools: tuple[str, ...]
    conditions: tuple[Condition, ...]
    action: Action

    def matches(self, tool: str, arguments: dict[str, Any]) -> bool:
        return tool in self.tools and all(c.holds(arguments) for c in self.conditions)

    def describe(self) -> dict[str, Any]:
        described: dict[str, Any] = {"id": self.id, "tools": list(self.tools), "action": str(self.action)}
        if self.conditions:
            described["when"] = {c.parameter: c.describe() for c in self.conditions}
        return described


@dataclass(frozen=True)
class Policy:
    rules: tuple[Rule, ...]
    default: Action
    path: str
    text: str

    def evaluate(self, tool: str, arguments: dict[str, Any]) -> Verdict:
        for rule in self.rules:
            if rule.matches(tool, arguments):
                return Verdict(rule.action, rule.id)
        return Verdict(self.default, DEFAULT_RULE)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def check_tools(self, definitions: list[dict[str, Any]]) -> None:
        """Refuse a rule that refers to a tool, parameter, or value the server's tools do not have."""
        tools = {d["name"]: d for d in definitions}
        for index, rule in enumerate(self.rules, start=1):
            where = f"{self.path}: rule {index} (id {rule.id!r})"
            for name in rule.tools:
                if name not in tools:
                    raise PolicyError(f"{where}: field 'tools': the MCP server has no tool {name!r} (tools: {sorted(tools)})")
                properties = tools[name].get("inputSchema", {}).get("properties", {})
                for condition in rule.conditions:
                    field = f"when.{condition.parameter}"
                    if condition.parameter not in properties:
                        raise PolicyError(f"{where}: field {field!r}: {name} has no parameter {condition.parameter!r} "
                                          f"(parameters: {sorted(properties)})")
                    for value in condition.values:
                        problems = jsonschema.errors(value, properties[condition.parameter], f"{name}.{condition.parameter}")
                        if problems:
                            raise PolicyError(f"{where}: field {field!r}: {'; '.join(problems)}")

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "text": self.text,
            "default": str(self.default),
            "rules": [rule.describe() for rule in self.rules],
        }


def load(path: Path) -> Policy:
    try:
        text = path.read_text()
    except OSError as error:
        raise PolicyError(f"{path}: cannot read the policy file: {error.strerror or error}") from error
    return parse(text, str(path))


def parse(text: str, path: str = "<policy>") -> Policy:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise PolicyError(f"{path}: not valid TOML: {error}") from error
    _no_unknown(data, TOP_FIELDS, path)
    if "default" not in data:
        raise PolicyError(f"{path}: field 'default': missing; give the action for calls no rule matches")
    default = _action(data["default"], f"{path}: field 'default'")
    tables = data.get("rule", [])
    if not isinstance(tables, list):
        raise PolicyError(f"{path}: field 'rule': must be an array of tables ([[rule]])")
    rules: list[Rule] = []
    for index, table in enumerate(tables, start=1):
        rule = _rule(table, f"{path}: rule {index}")
        if any(rule.id == seen.id for seen in rules):
            raise PolicyError(f"{path}: rule {index} (id {rule.id!r}): field 'id': repeats an earlier rule's id")
        rules.append(rule)
    return Policy(tuple(rules), default, path, text)


def _rule(table: Any, where: str) -> Rule:
    if not isinstance(table, dict):
        raise PolicyError(f"{where}: must be a table")
    rule_id = table.get("id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise PolicyError(f"{where}: field 'id': {'missing' if rule_id is None else 'must be a non-empty string'}")
    where = f"{where} (id {rule_id!r})"
    if rule_id == DEFAULT_RULE:
        raise PolicyError(f"{where}: field 'id': {DEFAULT_RULE!r} names the default action, not a rule")
    _no_unknown(table, RULE_FIELDS, where)

    tools = table.get("tools")
    if tools is None:
        raise PolicyError(f"{where}: field 'tools': missing")
    if not isinstance(tools, list) or not tools or not all(isinstance(t, str) and t for t in tools):
        raise PolicyError(f"{where}: field 'tools': must be a non-empty array of tool names")
    if len(set(tools)) != len(tools):
        raise PolicyError(f"{where}: field 'tools': names a tool twice")

    if "action" not in table:
        raise PolicyError(f"{where}: field 'action': missing")
    action = _action(table["action"], f"{where}: field 'action'")

    when = table.get("when", {})
    if not isinstance(when, dict):
        raise PolicyError(f"{where}: field 'when': must be a table of parameter conditions")
    conditions = tuple(_condition(name, spec, where) for name, spec in when.items())
    return Rule(rule_id, tuple(tools), conditions, action)


def _condition(parameter: str, spec: Any, where: str) -> Condition:
    field = f"when.{parameter}"
    if not isinstance(spec, dict):
        raise PolicyError(f"{where}: field {field!r}: must be {{ equals = value }} or {{ in = [values] }}")
    unknown = sorted(set(spec) - set(OPERATORS))
    if unknown:
        raise PolicyError(f"{where}: field {f'{field}.{unknown[0]}'!r}: unknown field (known fields: {', '.join(OPERATORS)})")
    if len(spec) != 1:
        raise PolicyError(f"{where}: field {field!r}: give exactly one of {', '.join(OPERATORS)}")
    ((operator, value),) = spec.items()
    if operator == "equals":
        values = [value]
    elif not isinstance(value, list) or not value:
        raise PolicyError(f"{where}: field {f'{field}.in'!r}: must be a non-empty array")
    else:
        values = value
    for item in values:
        if not isinstance(item, Scalar):
            raise PolicyError(f"{where}: field {f'{field}.{operator}'!r}: {item!r} is not a string, number, or boolean")
    return Condition(parameter, operator, tuple(values))


def _action(value: Any, where: str) -> Action:
    try:
        return Action(value)
    except ValueError:
        raise PolicyError(f"{where}: unknown action {value!r} (expected one of {', '.join(a.value for a in Action)})") from None


def _no_unknown(table: dict[str, Any], known: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise PolicyError(f"{where}: field {unknown[0]!r}: unknown field (known fields: {', '.join(known)})")


def _same(argument: Any, value: Scalar) -> bool:
    """Equal as JSON values: a boolean is never a number, an integer equals the same float."""
    if isinstance(argument, bool) or isinstance(value, bool):
        return isinstance(argument, bool) and isinstance(value, bool) and argument == value
    if isinstance(argument, int | float) and isinstance(value, int | float):
        return argument == value
    return type(argument) is type(value) and argument == value
