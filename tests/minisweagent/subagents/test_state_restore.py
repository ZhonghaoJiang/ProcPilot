"""Parsing and conversation tests for the separate decision and restore phases."""

import copy
import json
from types import SimpleNamespace

import pytest

from minisweagent.exceptions import FormatError
from minisweagent.subagents.goal_maintainer.tools import parse_goal_maintainer_toolcall_actions
from minisweagent.subagents.patch_reviewer.tools import parse_patch_reviewer_toolcall_actions
from minisweagent.subagents.state_restore import (
    STATE_RESTORE_PHASE_ACK,
    parse_state_restore_phase_actions,
    run_state_restore_phase,
)
from minisweagent.subagents.traj_reducer.tools import parse_edit_traj_toolcall_actions

TEMPLATE = "error: {{error}}"


def assert_format_error_contains(exc_info: pytest.ExceptionInfo, expected: str) -> None:
    assert expected in exc_info.value.messages[0]["content"]


def make_tool_call(name: str, arguments: dict, call_id: str = "call_1") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def make_restore_call(command: object = "git checkout -- a.py", call_id: str = "call_restore") -> SimpleNamespace:
    return make_tool_call("restore_state", {"command": command}, call_id=call_id)


def make_raw_restore_call(arguments: object, call_id: str = "call_restore") -> SimpleNamespace:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name="restore_state", arguments=json.dumps(arguments)))


def make_no_restore_call(call_id: str = "call_skip") -> SimpleNamespace:
    return make_tool_call("no_restore_needed", {"rationale": "read-only"}, call_id=call_id)


def make_redirect_call(delete_step_ids: list[str], **extra_args) -> SimpleNamespace:
    return make_tool_call(
        "redirect_back",
        {
            "delete_step_ids": delete_step_ids,
            "goal": "Edit the source code to resolve the issue",
            "recovery_action": "echo recover",
            "recovery_thought": "Let me re-check the failing module.",
            "rationale": "drifted",
            **extra_args,
        },
    )


def make_reject_call(delete_step_ids: list[str], **extra_args) -> SimpleNamespace:
    return make_tool_call(
        "reject_patch",
        {
            "delete_step_ids": delete_step_ids,
            "recovery_action": "echo recover",
            "recovery_thought": "Let me re-run the verification.",
            "rationale": "bad patch",
            **extra_args,
        },
    )


def make_drop_call(delete_step_ids: list[str], **extra_args) -> SimpleNamespace:
    return make_tool_call(
        "drop_steps", {"delete_step_ids": delete_step_ids, "rationale": "redundant", **extra_args}
    )


def test_goal_maintainer_redirect_parses_recovery_action():
    actions = parse_goal_maintainer_toolcall_actions([make_redirect_call(["step_1"])], format_error_template=TEMPLATE)

    assert len(actions) == 1
    action = actions[0]
    assert action["operation"] == "redirect"
    assert action["recovery_action"] == "echo recover"
    assert "state_restore_command" not in action


def test_goal_maintainer_redirect_requires_recovery_action():
    with pytest.raises(FormatError):
        parse_goal_maintainer_toolcall_actions(
            [make_redirect_call(["step_1"], recovery_action="")], format_error_template=TEMPLATE
        )


def test_patch_reviewer_reject_parses_recovery_action():
    actions = parse_patch_reviewer_toolcall_actions([make_reject_call(["step_1"])], format_error_template=TEMPLATE)

    assert actions[0]["operation"] == "reject"
    assert actions[0]["recovery_action"] == "echo recover"
    assert "state_restore_command" not in actions[0]


def test_patch_reviewer_reject_without_deleted_steps_allows_empty_recovery_action():
    actions = parse_patch_reviewer_toolcall_actions(
        [make_reject_call([], recovery_action="")],
        format_error_template=TEMPLATE,
    )

    assert actions[0]["operation"] == "reject"
    assert actions[0]["delete_step_ids"] == []
    assert actions[0]["recovery_action"] == ""


def test_patch_reviewer_deleted_steps_require_recovery_action():
    with pytest.raises(FormatError):
        parse_patch_reviewer_toolcall_actions(
            [make_reject_call(["step_1"], recovery_action="")],
            format_error_template=TEMPLATE,
        )


def test_goal_maintainer_redirect_parses_recovery_thought():
    actions = parse_goal_maintainer_toolcall_actions([make_redirect_call(["step_1"])], format_error_template=TEMPLATE)

    assert actions[0]["recovery_thought"] == "Let me re-check the failing module."


def test_goal_maintainer_redirect_requires_recovery_thought():
    with pytest.raises(FormatError):
        parse_goal_maintainer_toolcall_actions(
            [make_redirect_call(["step_1"], recovery_thought="")], format_error_template=TEMPLATE
        )


def test_patch_reviewer_reject_parses_recovery_thought():
    actions = parse_patch_reviewer_toolcall_actions([make_reject_call(["step_1"])], format_error_template=TEMPLATE)

    assert actions[0]["recovery_thought"] == "Let me re-run the verification."


def test_patch_reviewer_reject_with_recovery_action_requires_recovery_thought():
    with pytest.raises(FormatError):
        parse_patch_reviewer_toolcall_actions(
            [make_reject_call(["step_1"], recovery_thought="")], format_error_template=TEMPLATE
        )


def test_patch_reviewer_reject_without_recovery_action_allows_empty_recovery_thought():
    actions = parse_patch_reviewer_toolcall_actions(
        [make_reject_call([], recovery_action="", recovery_thought="")],
        format_error_template=TEMPLATE,
    )

    assert actions[0]["recovery_action"] == ""
    assert actions[0]["recovery_thought"] == ""


def test_traj_reducer_drop_parses_without_restore_command():
    actions = parse_edit_traj_toolcall_actions([make_drop_call(["step_0"])], format_error_template=TEMPLATE)

    assert actions[0]["operation"] == "delete_steps"
    assert actions[0]["delete_step_ids"] == ["step_0"]
    assert "state_restore_command" not in actions[0]


@pytest.mark.parametrize(
    "parser",
    [parse_goal_maintainer_toolcall_actions, parse_patch_reviewer_toolcall_actions, parse_edit_traj_toolcall_actions],
)
def test_decision_parsers_reject_restore_state_tool(parser):
    with pytest.raises(FormatError) as exc_info:
        parser([make_restore_call()], format_error_template=TEMPLATE)
    assert_format_error_contains(exc_info, "Unknown tool 'restore_state'")


def test_goal_maintainer_rejects_extra_tool_call():
    with pytest.raises(FormatError) as exc_info:
        parse_goal_maintainer_toolcall_actions(
            [make_redirect_call(["step_1"]), make_restore_call()], format_error_template=TEMPLATE
        )
    assert_format_error_contains(exc_info, "Expected exactly one")


def test_state_restore_phase_parses_restore_command():
    actions = parse_state_restore_phase_actions([make_restore_call()], format_error_template=TEMPLATE)

    assert actions == [
        {
            "tool": "state_restore_phase",
            "operation": "restore",
            "command": "git checkout -- a.py",
            "tool_call_id": "call_restore",
        }
    ]


def test_state_restore_phase_parses_no_restore():
    actions = parse_state_restore_phase_actions([make_no_restore_call()], format_error_template=TEMPLATE)

    assert actions[0]["operation"] == "skip"
    assert actions[0]["command"] == ""


def test_state_restore_phase_requires_exactly_one_call():
    with pytest.raises(FormatError) as no_call:
        parse_state_restore_phase_actions([], format_error_template=TEMPLATE)
    assert_format_error_contains(no_call, "No tool calls")

    with pytest.raises(FormatError) as two_calls:
        parse_state_restore_phase_actions(
            [make_restore_call(), make_no_restore_call()], format_error_template=TEMPLATE
        )
    assert_format_error_contains(two_calls, "Expected exactly one")


def test_state_restore_phase_command_must_not_submit():
    with pytest.raises(FormatError) as exc_info:
        parse_state_restore_phase_actions(
            [make_restore_call("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")], format_error_template=TEMPLATE
        )
    assert_format_error_contains(exc_info, "must not submit")


def test_state_restore_phase_command_must_be_non_empty():
    with pytest.raises(FormatError) as exc_info:
        parse_state_restore_phase_actions([make_restore_call("   ")], format_error_template=TEMPLATE)
    assert_format_error_contains(exc_info, "must be non-empty")


def test_state_restore_phase_command_must_be_a_string():
    with pytest.raises(FormatError) as exc_info:
        parse_state_restore_phase_actions(
            [make_restore_call(["git checkout -- a.py"])], format_error_template=TEMPLATE
        )
    assert_format_error_contains(exc_info, "must be a string")


def test_state_restore_phase_arguments_must_be_object():
    with pytest.raises(FormatError) as exc_info:
        parse_state_restore_phase_actions(
            [make_raw_restore_call(["git checkout -- a.py"])], format_error_template=TEMPLATE
        )
    assert_format_error_contains(exc_info, "arguments must be an object")


def test_state_restore_phase_rejects_unknown_tool():
    with pytest.raises(FormatError) as exc_info:
        parse_state_restore_phase_actions(
            [make_tool_call("reject_patch", {})], format_error_template=TEMPLATE
        )
    assert_format_error_contains(exc_info, "Unknown tool 'reject_patch'")


class _FakeRestoreModel:
    """Minimal model double that records the conversation it is queried with."""

    def __init__(self, action: dict):
        self.action = action
        self.queried_messages: list[dict] | None = None

    def format_message(self, **kwargs) -> dict:
        return dict(kwargs)

    def query(self, messages: list[dict], *, tool_bundle: str | None = None, **kwargs) -> dict:
        self.queried_messages = copy.deepcopy(messages)
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_restore"}],
            "extra": {"actions": [self.action], "cost": 0.0},
        }


def test_run_state_restore_phase_folds_prompt_into_tool_result_no_user_after_tool():
    # Strict templates reject user after tool, so the prompt must be inside the tool result.
    model = _FakeRestoreModel(
        {"tool": "state_restore_phase", "operation": "restore", "command": "git checkout -- a.py"}
    )
    conversation = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    phase_one_response = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_decision"}],
        "extra": {"actions": [{"tool": "maintain_goal", "tool_call_id": "call_decision"}]},
    }

    result = run_state_restore_phase(model, conversation, phase_one_response, deleted_step_ids=["step_3"])

    assert result["error"] == ""
    assert result["command"] == "git checkout -- a.py"

    sent = model.queried_messages
    roles = [message.get("role") for message in sent]
    assert not any(roles[i] == "tool" and roles[i + 1] == "user" for i in range(len(roles) - 1))
    tool_messages = [message for message in sent if message.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_decision"
    assert STATE_RESTORE_PHASE_ACK in tool_messages[0]["content"]
    assert "Decide exactly one" in tool_messages[0]["content"]
    assert "step_3" in tool_messages[0]["content"]


def test_run_state_restore_phase_uses_user_prompt_when_no_tool_call_to_answer():
    # With no tool call to answer, a user prompt right after the assistant response is legal.
    model = _FakeRestoreModel({"tool": "state_restore_phase", "operation": "skip", "command": ""})
    conversation = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    phase_one_response = {"role": "assistant", "content": "decided", "extra": {"actions": []}}

    result = run_state_restore_phase(model, conversation, phase_one_response, deleted_step_ids=["step_1"])

    assert result["error"] == ""
    sent = model.queried_messages
    roles = [message.get("role") for message in sent]
    assert roles[-1] == "user"
    assert roles[-2] == "assistant"
    assert not any(roles[i] == "tool" and roles[i + 1] == "user" for i in range(len(roles) - 1))
