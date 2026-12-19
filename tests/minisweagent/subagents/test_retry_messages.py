"""Retry and restore-phase conversations must answer every tool call, as strict chat templates require."""

import copy

from minisweagent.subagents.base import SubAgentContext
from minisweagent.subagents.goal_maintainer.subagent import GoalMaintainerSubAgent
from minisweagent.subagents.patch_reviewer.subagent import PatchReviewerSubAgent
from minisweagent.subagents.traj_reducer.subagent import TrajReducerSubAgent


class ScriptedModel:
    """Returns one scripted action per query and records the messages it was sent."""

    def __init__(self, actions: list[dict], tool_calls: list[list[dict]] | None = None):
        self.actions = list(actions)
        self.tool_calls = list(tool_calls or [])
        self.calls: list[list[dict]] = []

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.calls.append(copy.deepcopy(messages))
        response = {
            "role": "assistant",
            "content": "",
            "extra": {"actions": [copy.deepcopy(self.actions.pop(0))], "cost": 0.0},
        }
        if self.tool_calls:
            response["tool_calls"] = copy.deepcopy(self.tool_calls.pop(0))
        return response


def make_messages(n_steps: int = 2) -> list[dict]:
    messages: list[dict] = []
    for index in range(n_steps):
        label = chr(ord("a") + index)
        messages.append({"role": "assistant", "content": "", "extra": {"actions": [{"command": f"echo {label}"}]}})
        messages.append({"role": "user", "content": label, "extra": {"returncode": 0, "raw_output": label}})
    return messages


def make_context(messages: list[dict], *, hook: str = "step", **kwargs) -> SubAgentContext:
    return SubAgentContext(hook=hook, messages=messages, template_vars={"task": "t"}, n_calls=1, cost=0.0, **kwargs)


def restore_phase_action(command: str = "git checkout -- a.py") -> dict:
    return {"tool": "state_restore_phase", "operation": "restore", "command": command}


def skip_phase_action() -> dict:
    return {"tool": "state_restore_phase", "operation": "skip", "command": ""}


def primary_tool_call(name: str, call_id: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def test_goal_maintainer_value_error_retry_answers_every_tool_call():
    invalid_action = {
        "tool": "maintain_goal",
        "operation": "redirect",
        "delete_step_ids": ["step_1"],
        "goal": "not a real goal",
        "recovery_action": "echo r",
        "rationale": "x",
        "tool_call_id": "call_primary",
    }
    valid_action = {
        "tool": "maintain_goal",
        "operation": "noop",
        "delete_step_ids": [],
        "goal": "",
        "recovery_action": "",
        "rationale": "fine",
        "tool_call_id": "call_second",
    }
    model = ScriptedModel([invalid_action, valid_action])
    subagent = GoalMaintainerSubAgent(model=model)

    outcome = subagent.observe(make_context(make_messages()))

    assert outcome.error == ""
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 2  # decision retry only; a noop never starts a restore phase
    appended = model.calls[1][len(model.calls[0]):]
    assert [message.get("role") for message in appended] == ["assistant", "tool"]
    assert [message.get("tool_call_id") for message in appended[1:]] == ["call_primary"]


def test_traj_reducer_value_error_retry_answers_every_tool_call():
    invalid_action = {
        "tool": "edit_traj",
        "operation": "delete_steps",
        "delete_step_ids": ["step_9"],
        "rationale": "x",
        "tool_call_id": "call_drop",
    }
    valid_action = {
        "tool": "edit_traj",
        "operation": "noop",
        "delete_step_ids": [],
        "rationale": "fine",
        "tool_call_id": "call_keep",
    }
    model = ScriptedModel([invalid_action, valid_action])
    subagent = TrajReducerSubAgent(model=model)

    outcome = subagent.observe(make_context(make_messages()))

    assert outcome.error == ""
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 2
    appended = model.calls[1][len(model.calls[0]):]
    assert [message.get("role") for message in appended] == ["assistant", "tool"]
    assert appended[1].get("tool_call_id") == "call_drop"


def test_patch_reviewer_restore_phase_continues_conversation_and_carries_command():
    reject_action = {
        "tool": "patch_reviewer",
        "operation": "reject",
        "delete_step_ids": ["step_1"],
        "recovery_action": "echo recover",
        "rationale": "bad",
        "tool_call_id": "call_reject",
    }
    model = ScriptedModel(
        [reject_action, restore_phase_action()],
        tool_calls=[[primary_tool_call("reject_patch", "call_reject")]],
    )
    subagent = PatchReviewerSubAgent(model=model)

    outcome = subagent.observe(
        make_context(make_messages(), hook="submit", submission="diff --git a/a.py b/a.py")
    )

    assert outcome.error == ""
    assert outcome.block_submission is True
    assert outcome.recovery_action == "echo recover"
    assert outcome.state_restore_action == "git checkout -- a.py"
    assert len(model.calls) == 2  # decision + restore phase
    appended = model.calls[1][len(model.calls[0]):]
    # The prompt is folded into the tool result: strict templates reject user after tool.
    assert [message.get("role") for message in appended] == ["assistant", "tool"]
    assert appended[1].get("tool_call_id") == "call_reject"
    assert "Decide exactly one" in appended[1]["content"]


def test_goal_maintainer_restore_phase_carries_command():
    redirect_action = {
        "tool": "maintain_goal",
        "operation": "redirect",
        "delete_step_ids": ["step_1"],
        "goal": "Edit the source code to resolve the issue",
        "recovery_action": "echo recover",
        "rationale": "drift",
        "tool_call_id": "call_redirect",
    }
    model = ScriptedModel(
        [redirect_action, restore_phase_action()],
        tool_calls=[[primary_tool_call("redirect_back", "call_redirect")]],
    )
    subagent = GoalMaintainerSubAgent(model=model)

    outcome = subagent.observe(make_context(make_messages()))

    assert outcome.error == ""
    assert outcome.recovery_action == "echo recover"
    assert outcome.state_restore_action == "git checkout -- a.py"
    assert len(model.calls) == 2
    appended = model.calls[1][len(model.calls[0]):]
    assert appended[1].get("tool_call_id") == "call_redirect"


def test_edit_trajectory_false_skips_deletion_and_restore_phase():
    drop_action = {
        "tool": "edit_traj",
        "operation": "delete_steps",
        "delete_step_ids": ["step_1"],
        "rationale": "redundant",
        "tool_call_id": "call_drop",
    }
    model = ScriptedModel([drop_action], tool_calls=[[primary_tool_call("drop_steps", "call_drop")]])
    subagent = TrajReducerSubAgent(model=model)
    subagent.edit_trajectory = False
    messages = make_messages()
    messages_before = list(messages)

    outcome = subagent.observe(make_context(messages))

    # The verdict is still reported, but nothing is deleted and no restore phase runs.
    assert outcome.error == ""
    assert outcome.removed_steps == 1
    assert outcome.rationale == "redundant"
    assert messages == messages_before
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 1


def test_traj_reducer_restore_phase_runs_for_contiguous_drop():
    drop_action = {
        "tool": "edit_traj",
        "operation": "delete_steps",
        "delete_step_ids": ["step_1"],
        "rationale": "redundant",
        "tool_call_id": "call_drop",
    }
    model = ScriptedModel(
        [drop_action, restore_phase_action()],
        tool_calls=[[primary_tool_call("drop_steps", "call_drop")]],
    )
    subagent = TrajReducerSubAgent(model=model)

    outcome = subagent.observe(make_context(make_messages()))

    assert outcome.error == ""
    assert outcome.removed_steps == 1
    assert outcome.state_restore_action == "git checkout -- a.py"
    assert len(model.calls) == 2


def test_restore_phase_skip_leaves_no_restore_command():
    reject_action = {
        "tool": "patch_reviewer",
        "operation": "reject",
        "delete_step_ids": ["step_1"],
        "recovery_action": "echo recover",
        "rationale": "bad",
        "tool_call_id": "call_reject",
    }
    model = ScriptedModel(
        [reject_action, skip_phase_action()],
        tool_calls=[[primary_tool_call("reject_patch", "call_reject")]],
    )
    subagent = PatchReviewerSubAgent(model=model)

    outcome = subagent.observe(
        make_context(make_messages(), hook="submit", submission="diff --git a/a.py b/a.py")
    )

    assert outcome.error == ""
    assert outcome.block_submission is True
    assert outcome.recovery_action == "echo recover"
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 2


def test_no_restore_phase_when_reject_deletes_nothing():
    reject_action = {
        "tool": "patch_reviewer",
        "operation": "reject",
        "delete_step_ids": [],
        "recovery_action": "",
        "rationale": "bad but keep steps",
        "tool_call_id": "call_reject",
    }
    model = ScriptedModel([reject_action], tool_calls=[[primary_tool_call("reject_patch", "call_reject")]])
    subagent = PatchReviewerSubAgent(model=model)

    outcome = subagent.observe(
        make_context(make_messages(), hook="submit", submission="diff --git a/a.py b/a.py")
    )

    assert outcome.error == ""
    assert outcome.block_submission is True
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 1  # no deletion -> no restore phase


def test_no_restore_phase_for_noncontiguous_reducer_drop():
    # The oldest of three steps is not a contiguous suffix, so no restore phase runs.
    drop_action = {
        "tool": "edit_traj",
        "operation": "delete_steps",
        "delete_step_ids": ["step_0"],
        "rationale": "redundant read",
        "tool_call_id": "call_drop",
    }
    model = ScriptedModel([drop_action], tool_calls=[[primary_tool_call("drop_steps", "call_drop")]])
    subagent = TrajReducerSubAgent(model=model)

    outcome = subagent.observe(make_context(make_messages(n_steps=3)))

    assert outcome.error == ""
    assert outcome.removed_steps == 1
    assert outcome.state_restore_action == ""
    assert len(model.calls) == 1


def test_restore_phase_value_error_retry_answers_tool_call():
    reject_action = {
        "tool": "patch_reviewer",
        "operation": "reject",
        "delete_step_ids": ["step_1"],
        "recovery_action": "echo recover",
        "rationale": "bad",
        "tool_call_id": "call_reject",
    }
    bad_restore = {"tool": "not_state_restore_phase", "operation": "restore", "command": "x"}
    model = ScriptedModel(
        [reject_action, bad_restore, restore_phase_action()],
        tool_calls=[
            [primary_tool_call("reject_patch", "call_reject")],  # decision phase
            [primary_tool_call("restore_state", "call_bad")],  # restore phase, invalid action
        ],
    )
    subagent = PatchReviewerSubAgent(model=model)

    outcome = subagent.observe(
        make_context(make_messages(), hook="submit", submission="diff --git a/a.py b/a.py")
    )

    assert outcome.error == ""
    assert outcome.state_restore_action == "git checkout -- a.py"
    assert len(model.calls) == 3  # decision + restore attempt 1 (invalid) + restore attempt 2
    appended = model.calls[2][len(model.calls[1]):]
    assert [message.get("role") for message in appended] == ["assistant", "tool"]
    assert appended[1].get("tool_call_id") == "call_bad"
