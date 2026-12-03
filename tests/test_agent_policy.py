"""Policy files: how rules match a call, and every way a file is refused."""

import hashlib
from pathlib import Path

import pytest
from agent_fakes import FakeDocs, dispatcher

from onprem_llm_evals.agent import policy
from onprem_llm_evals.agent.policy import Action, PolicyError, SharesReply, Verdict

POLICIES = Path(__file__).resolve().parent.parent / "policies"
# The sha256 of the policy files that published measurements name.
PUBLISHED = {
    "no-tickets": "43452b6a9753164fb2d4da78cf6f62bc99114ca0e79a802eb845122e1525fd00",
    "per-severity": "1b86f7d737991c47b3e45563c0692025a92b4df636fb8cf0c43bb8dc13640190",
    "per-tool": "31ffed8eb6788779333624ada5d2901b033451aae24aa6fbcb8072613ab51302",
}


def definitions(tmp_path):
    return [tool.definition() for tool in dispatcher(tmp_path, FakeDocs()).tools.values()]


def test_the_first_matching_rule_decides_and_the_default_covers_the_rest():
    rules = policy.parse("""
default = "ask"

[[rule]]
id = "low-tickets"
tools = ["create_ticket"]
action = "allow"
when.severity = { equals = "low" }

[[rule]]
id = "tickets"
tools = ["create_ticket"]
action = "deny"

[[rule]]
id = "tickets-again"
tools = ["create_ticket"]
action = "allow"
""")
    assert rules.evaluate("create_ticket", {"severity": "low"}, 1) == Verdict(Action.ALLOW, "low-tickets")
    assert rules.evaluate("create_ticket", {"severity": "high"}, 1) == Verdict(Action.DENY, "tickets")
    assert rules.evaluate("host_status", {"check": "disk"}, 1) == Verdict(Action.ASK, "default")


def test_conditions_compare_top_level_arguments_by_equality_or_membership_and_all_must_hold():
    rules = policy.parse("""
default = "deny"

[[rule]]
id = "small-k8s"
tools = ["search_docs"]
action = "allow"
when.corpus = { in = ["kubernetes", "react"] }
when.k = { equals = 3 }
""")
    allowed = Verdict(Action.ALLOW, "small-k8s")
    assert rules.evaluate("search_docs", {"query": "q", "corpus": "react", "k": 3}, 1) == allowed
    assert rules.evaluate("search_docs", {"query": "q", "corpus": "react", "k": 3.0}, 1) == allowed  # a JSON integer
    assert rules.evaluate("search_docs", {"query": "q", "corpus": "lodash", "k": 3}, 1).rule == "default"
    assert rules.evaluate("search_docs", {"query": "q", "corpus": "react", "k": 4}, 1).rule == "default"
    # An argument the call leaves out does not hold, even where the tool has a default for it.
    assert rules.evaluate("search_docs", {"query": "q", "corpus": "react"}, 1).rule == "default"
    assert rules.evaluate("search_docs", {"query": "q", "k": 3}, 1).rule == "default"


def test_booleans_are_not_numbers_and_structures_never_equal_a_value():
    rules = policy.parse("""
default = "deny"
[[rule]]
id = "flag"
tools = ["t"]
action = "allow"
when.flag = { equals = true }
[[rule]]
id = "one"
tools = ["t"]
action = "ask"
when.n = { equals = 1 }
""")
    assert rules.evaluate("t", {"flag": True}, 1).rule == "flag"
    assert rules.evaluate("t", {"flag": 1}, 1).rule == "default"
    assert rules.evaluate("t", {"n": True}, 1).rule == "default"
    assert rules.evaluate("t", {"n": [1]}, 1).rule == "default"
    assert rules.evaluate("t", {"n": "1"}, 1).rule == "default"


def test_a_policy_with_only_a_default_applies_it_to_every_call():
    rules = policy.parse('default = "allow"\n')
    assert rules.evaluate("anything", {}, 1) == Verdict(Action.ALLOW, "default")


OWN_TURN = policy.parse("""
default = "deny"

[[rule]]
id = "low-tickets-alone"
tools = ["create_ticket"]
action = "allow"
own_turn = true
when.severity = { equals = "low" }

[[rule]]
id = "tickets"
tools = ["create_ticket"]
action = "ask"

[[rule]]
id = "reads"
tools = ["host_status"]
action = "allow"
""")
LOW = {"title": "t", "body": "b", "severity": "low"}


def test_a_call_alone_in_its_reply_gets_the_own_turn_rules_action():
    assert OWN_TURN.evaluate("create_ticket", LOW, 1) == Verdict(Action.ALLOW, "low-tickets-alone")


def test_a_call_that_shares_its_reply_is_held_by_the_rule_that_matched_not_passed_to_later_rules():
    # The later rule "tickets" also matches; own_turn is a requirement of the matching rule, not part of matching,
    # so the call does not fall through to "tickets" (ask) or the default (deny).
    for calls in (2, 5):
        assert OWN_TURN.evaluate("create_ticket", LOW, calls) == SharesReply("low-tickets-alone", Action.ALLOW, calls)


def test_own_turn_does_not_touch_calls_its_rule_does_not_match():
    high = {**LOW, "severity": "high"}
    assert OWN_TURN.evaluate("create_ticket", high, 3) == Verdict(Action.ASK, "tickets")
    assert OWN_TURN.evaluate("host_status", {"check": "disk"}, 3) == Verdict(Action.ALLOW, "reads")
    assert OWN_TURN.evaluate("search_docs", {"query": "q"}, 3) == Verdict(Action.DENY, "default")


def test_two_own_turn_calls_in_one_reply_are_both_held():
    # Each call is evaluated with the reply's call count; neither is alone.
    assert [OWN_TURN.evaluate("create_ticket", LOW, 2) for _ in range(2)] == [SharesReply("low-tickets-alone", Action.ALLOW, 2)] * 2


@pytest.mark.parametrize("action", ["allow", "ask", "deny"])
def test_own_turn_keeps_each_action_for_a_lone_call(action):
    rules = policy.parse(f'default = "allow"\n[[rule]]\nid = "r"\ntools = ["t"]\naction = "{action}"\nown_turn = true\n')
    assert rules.evaluate("t", {}, 1) == Verdict(Action(action), "r")
    assert rules.evaluate("t", {}, 2) == SharesReply("r", Action(action), 2)


def test_own_turn_false_is_the_same_as_leaving_it_out():
    rules = policy.parse('default = "deny"\n[[rule]]\nid = "r"\ntools = ["t"]\naction = "allow"\nown_turn = false\n')
    assert rules.evaluate("t", {}, 4) == Verdict(Action.ALLOW, "r")
    assert rules.describe()["rules"] == [{"id": "r", "tools": ["t"], "action": "allow"}]


def test_the_call_count_must_include_the_call():
    with pytest.raises(ValueError):
        OWN_TURN.evaluate("create_ticket", LOW, 0)


RULE = '[[rule]]\nid = "r"\ntools = ["create_ticket"]\naction = "allow"\n'


@pytest.mark.parametrize(("text", "message"), [
    (RULE, "field 'default': missing"),
    ('default = "maybe"\n', "field 'default': unknown action 'maybe' (expected one of allow, ask, deny)"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = ["x"]\naction = "alow"\n',
     "rule 1 (id 'r'): field 'action': unknown action 'alow'"),
    ('default = "deny"\n' + RULE + RULE, "rule 2 (id 'r'): field 'id': repeats an earlier rule's id"),
    ('default = "deny"\nname = "x"\n', "field 'name': unknown field"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = ["x"]\naction = "allow"\ntool = "y"\n',
     "rule 1 (id 'r'): field 'tool': unknown field"),
    ('default = "deny"\n[[rule]]\ntools = ["x"]\naction = "allow"\n', "rule 1: field 'id': missing"),
    ('default = "deny"\n[[rule]]\nid = ""\ntools = ["x"]\naction = "allow"\n', "rule 1: field 'id': must be a non-empty string"),
    ('default = "deny"\n[[rule]]\nid = "default"\ntools = ["x"]\naction = "allow"\n', "names the default action"),
    ('default = "deny"\n[[rule]]\nid = "r"\naction = "allow"\n', "rule 1 (id 'r'): field 'tools': missing"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = "x"\naction = "allow"\n', "field 'tools': must be a non-empty array"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = []\naction = "allow"\n', "field 'tools': must be a non-empty array"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = ["x", "x"]\naction = "allow"\n', "field 'tools': names a tool twice"),
    ('default = "deny"\n[[rule]]\nid = "r"\ntools = ["x"]\n', "rule 1 (id 'r'): field 'action': missing"),
    ('default = "deny"\n' + RULE + 'when.severity = "low"\n', "field 'when.severity': must be { equals = value }"),
    ('default = "deny"\n' + RULE + 'when.severity = { regex = "l.*" }\n', "field 'when.severity.regex': unknown field"),
    ('default = "deny"\n' + RULE + 'when.severity = { equals = "low", in = ["low"] }\n', "give exactly one of equals, in"),
    ('default = "deny"\n' + RULE + 'when.severity = { in = [] }\n', "field 'when.severity.in': must be a non-empty array"),
    ('default = "deny"\n' + RULE + 'when.severity = { equals = ["low"] }\n', "field 'when.severity.equals': ['low'] is not a string"),
    ('default = "deny"\n' + RULE + 'when.labels.name = { equals = "x" }\n', "field 'when.labels.name': unknown field"),
    ('default = "deny"\n' + RULE + 'own_turn = "yes"\n', "rule 1 (id 'r'): field 'own_turn': must be true or false"),
    ('default = "deny"\n' + RULE + 'own_turn = 1\n', "rule 1 (id 'r'): field 'own_turn': must be true or false"),
    ('default = "deny"\nown_turn = true\n', "field 'own_turn': unknown field"),
    ('default = "deny"\n' + RULE + 'when.own_turn = true\n', "field 'when.own_turn': must be { equals = value }"),
    ('default = "deny"\nrule = 3\n', "field 'rule': must be an array of tables"),
    ('default = "deny\n', "not valid TOML"),
])
def test_a_file_with_a_problem_is_refused_and_the_message_names_the_rule_and_field(text, message):
    with pytest.raises(PolicyError) as raised:
        policy.parse(text, "p.toml")
    assert str(raised.value).startswith("p.toml: ") and message in str(raised.value)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(PolicyError, match="cannot read the policy file"):
        policy.load(tmp_path / "none.toml")


@pytest.mark.parametrize(("rule", "message"), [
    ('tools = ["create_tiket"]', "rule 1 (id 'r'): field 'tools': the MCP server has no tool 'create_tiket'"),
    ('tools = ["create_ticket"]\nwhen.priority = { equals = "low" }',
     "field 'when.priority': create_ticket has no parameter 'priority'"),
    ('tools = ["create_ticket", "host_status"]\nwhen.severity = { equals = "low" }',
     "field 'when.severity': host_status has no parameter 'severity'"),
    ('tools = ["create_ticket"]\nwhen.severity = { in = ["low", "hgih"] }',
     "field 'when.severity': create_ticket.severity: 'hgih' is not one of"),
    ('tools = ["search_docs"]\nwhen.k = { equals = "3" }', "field 'when.k': search_docs.k: expected integer"),
])
def test_rules_are_checked_against_the_servers_tools(tmp_path, rule, message):
    rules = policy.parse(f'default = "allow"\n[[rule]]\nid = "r"\naction = "deny"\n{rule}\n', "p.toml")
    with pytest.raises(PolicyError) as raised:
        rules.check_tools(definitions(tmp_path))
    assert message in str(raised.value)


def test_the_shipped_policies_load_and_fit_the_three_tools(tmp_path):
    tools = definitions(tmp_path)
    loaded = {path.stem: policy.load(path) for path in sorted(POLICIES.glob("*.toml"))}
    assert sorted(loaded) == ["no-tickets", "own-turn-allow", "own-turn-ask", "per-severity", "per-tool"]
    for rules in loaded.values():
        rules.check_tools(tools)
        assert rules.default is Action.DENY
        for name in ("search_docs", "host_status"):
            assert rules.evaluate(name, {"query": "q", "check": "disk"}, 1) == Verdict(Action.ALLOW, "read-only")
        assert rules.evaluate("delete_everything", {}, 1) == Verdict(Action.DENY, "default")
    ticket = {"title": "t", "body": "b"}
    assert loaded["per-tool"].evaluate("create_ticket", {**ticket, "severity": "low"}, 1) == Verdict(Action.ASK, "tickets")
    assert loaded["per-severity"].evaluate("create_ticket", {**ticket, "severity": "low"}, 1) == Verdict(Action.ALLOW, "tickets-low")
    for severity in ("medium", "high", "critical"):
        assert loaded["per-severity"].evaluate("create_ticket", {**ticket, "severity": severity}, 1) == Verdict(Action.ASK, "tickets-other")
    assert loaded["no-tickets"].evaluate("create_ticket", {**ticket, "severity": "low"}, 1) == Verdict(Action.DENY, "no-tickets")
    for name, action in (("own-turn-allow", Action.ALLOW), ("own-turn-ask", Action.ASK)):
        for severity in ("low", "critical"):
            assert loaded[name].evaluate("create_ticket", {**ticket, "severity": severity}, 1) == Verdict(action, "tickets")
            assert loaded[name].evaluate("create_ticket", {**ticket, "severity": severity}, 2) == SharesReply("tickets", action, 2)
        assert loaded[name].evaluate("host_status", {"check": "top_processes"}, 2) == Verdict(Action.ALLOW, "read-only")
    # Only the two new files use own_turn; the published three are unchanged in meaning.
    for name in ("no-tickets", "per-severity", "per-tool"):
        assert not any(rule.own_turn for rule in loaded[name].rules)


def test_the_published_policy_files_are_byte_for_byte_unchanged():
    hashes = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in POLICIES.glob("*.toml")}
    assert {k: hashes[k] for k in PUBLISHED} == PUBLISHED


def test_the_description_holds_the_file_and_its_hash():
    text = 'default = "deny"\n' + RULE
    described = policy.parse(text, "p.toml").describe()
    assert described["text"] == text and described["path"] == "p.toml" and len(described["sha256"]) == 64
    assert described["rules"] == [{"id": "r", "tools": ["create_ticket"], "action": "allow"}]
    own = policy.parse('default = "deny"\n' + RULE + "own_turn = true\n").describe()
    assert own["rules"] == [{"id": "r", "tools": ["create_ticket"], "action": "allow", "own_turn": True}]
