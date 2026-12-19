from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, Field

from minisweagent.agents.procPilot import ProcPilotAgent
from minisweagent.exceptions import Submitted
from minisweagent.models.multi_tool_litellm_model import get_tool_bundle
from minisweagent.subagents import (
    LLMSubAgent,
    SubAgent,
    SubAgentContext,
    SubAgentHook,
    SubAgentOutcome,
    build_subagents,
)


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(model_name="fake-main")

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        return [
            {
                "role": "user",
                "content": output.get("output", ""),
                "extra": {
                    "raw_output": output.get("output", ""),
                    "returncode": output.get("returncode"),
                    "exception_info": output.get("exception_info", ""),
                },
            }
            for output in outputs
        ]

    def get_template_vars(self, **kwargs) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}


class FakeEnvironment:
    def __init__(self):
        self.commands: list[str] = []

    def execute(self, action: dict, cwd: str = "") -> dict:
        command = action["command"]
        self.commands.append(command)
        if command == "submit":
            raise Submitted(
                {
                    "role": "exit",
                    "content": "not a patch",
                    "extra": {"exit_status": "Submitted", "submission": "not a patch"},
                }
            )
        if command == "fail restore":
            return {"output": "restore failed", "returncode": 1, "exception_info": ""}
        return {"output": command, "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs) -> dict:
        return {}

    def serialize(self) -> dict:
        return {}


class ConfigurableSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(extra={"marker": self.config["marker"], "hook": context.hook})


class RecordingSubAgent(SubAgent):
    def __init__(self, events: list[tuple[str, str]], **kwargs):
        super().__init__(**kwargs)
        self.events = events

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        self.events.append((self.name, context.hook))
        return SubAgentOutcome(rationale=f"observed {context.hook}")


class DropLatestStepSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        del context.messages[-2:]
        return SubAgentOutcome(removed_steps=1, removed_messages=2)


class RedundantStepSubAgent(SubAgent):
    """Mirrors traj_reducer: deletes the latest step and explains why."""

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        if self.edit_trajectory:
            del context.messages[-2:]
        return SubAgentOutcome(removed_steps=1, removed_messages=2, rationale="the last step was redundant")


class MessageCountSubAgent(SubAgent):
    def __init__(self, counts: list[int], **kwargs):
        super().__init__(**kwargs)
        self.counts = counts

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        self.counts.append(len(context.messages))
        return SubAgentOutcome()


class SubmitBlockerSubAgent(SubAgent):
    hooks = (SubAgentHook.SUBMIT,)

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(
            block_submission=True,
            recovery_action="echo recovered",
            rationale="submission needs more work",
        )


class StateRestoreSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        del context.messages[-2:]
        return SubAgentOutcome(
            removed_steps=1,
            removed_messages=2,
            recovery_action="echo recovered",
            state_restore_action="echo restore-state",
            rationale="undo deleted edits",
        )


class SubmitInRestoreSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(
            recovery_action="echo recovered",
            state_restore_action="echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        )


class RestoreOnlySubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(state_restore_action="echo restore-only")


class RedirectSubAgent(SubAgent):
    """Step subagent that injects a recovery command with a rationale (no step deletion)."""

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(
            recovery_action="echo recovered",
            rationale="focus on reproducing the bug first",
        )


class EmptyRationaleRedirectSubAgent(SubAgent):
    """Recovery directive with no rationale -- text-guidance mode has nothing to inject."""

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(recovery_action="echo recovered", rationale="")


class ThoughtfulRedirectSubAgent(SubAgent):
    """Recovery directive that also carries a first-person THOUGHT for the injected step."""

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(
            recovery_action="echo recovered",
            recovery_thought="Let me re-run the reproduction script to confirm the bug.",
            rationale="focus on reproducing the bug first",
        )


class FailingRestoreSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome(
            recovery_action="echo recovered",
            state_restore_action="fail restore",
            rationale="restore before recovery",
        )


class FailingSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        context.messages.clear()
        raise RuntimeError("subagent failed")


class FailingPredicateSubAgent(SubAgent):
    def should_run(self, context: SubAgentContext) -> bool:
        raise RuntimeError("subagent predicate failed")

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        return SubAgentOutcome()


class InvalidOutcomeSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        context.messages.clear()
        return SubAgentOutcome(model_cost=-1)


class ErrorOutcomeSubAgent(SubAgent):
    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        context.messages.clear()
        return SubAgentOutcome(
            error="reported failure",
            recovery_action="echo should-not-run",
            state_restore_action="echo restore-should-not-run",
            removed_steps=1,
            removed_messages=99,
            block_submission=True,
        )


CUSTOM_TOOL = {
    "type": "function",
    "function": {
        "name": "custom_decision",
        "description": "Return a custom subagent decision.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def parse_custom_tool_calls(tool_calls: list, *, format_error_template: str) -> list[dict]:
    return [{"tool": "custom_decision"}]


class CustomLLMSubAgentConfig(BaseModel):
    model: dict[str, Any] = Field(default_factory=dict)


class CustomLLMSubAgent(LLMSubAgent):
    config_class = CustomLLMSubAgentConfig
    default_tool_bundle = "test_custom_subagent"
    tool_bundle_tools = (CUSTOM_TOOL,)
    tool_bundle_parser = parse_custom_tool_calls
    tool_bundle_format_error_template = "Custom tool error: {{error}}"

    def _run(
        self,
        messages: list[dict],
        *,
        submission: str | None = None,
        template_vars: dict | None = None,
    ) -> dict:
        return {}

    def _to_outcome(self, result: dict) -> SubAgentOutcome:
        return SubAgentOutcome()


class PlainLLMSubAgent(LLMSubAgent):
    config_class = CustomLLMSubAgentConfig

    def _run(
        self,
        messages: list[dict],
        *,
        submission: str | None = None,
        template_vars: dict | None = None,
    ) -> dict:
        return {}

    def _to_outcome(self, result: dict) -> SubAgentOutcome:
        return SubAgentOutcome()


class FakeToolCallModel(FakeModel):
    """FakeModel whose observations are ``tool``-role messages, like a real tool-call model."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_name="fake-toolcall")

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        messages = []
        for action, output in zip(actions, outputs):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": action.get("tool_call_id", "call_x"),
                    "content": output.get("output", ""),
                    "extra": {"raw_output": output.get("output", ""), "returncode": output.get("returncode")},
                }
            )
        return messages


def make_agent(
    *,
    subagents: list[dict | SubAgent],
    disabled_subagents: list[str] | None = None,
    recovery_injection_mode: str = "command",
    state_restore_enabled: bool = True,
    model=None,
) -> tuple[ProcPilotAgent, FakeEnvironment]:
    env = FakeEnvironment()
    agent = ProcPilotAgent(
        model if model is not None else FakeModel(),
        env,
        system_template="system",
        instance_template="task",
        subagents=subagents,
        disabled_subagents=disabled_subagents or [],
        recovery_injection_mode=recovery_injection_mode,
        state_restore_enabled=state_restore_enabled,
    )
    return agent, env


def test_build_subagents_supports_dotted_paths_and_duplicate_names():
    dotted_path = f"{__name__}.ConfigurableSubAgent"
    subagents = build_subagents(
        [
            {"type": dotted_path, "name": "custom", "marker": "first"},
            {"type": dotted_path, "name": "custom", "marker": "second"},
            {"type": dotted_path, "name": "custom", "marker": "third"},
        ]
    )

    assert [subagent.name for subagent in subagents] == ["custom", "custom_2", "custom_3"]
    assert [subagent.config["marker"] for subagent in subagents] == ["first", "second", "third"]


def test_builtin_subagent_short_name_is_loaded_by_the_factory():
    subagents = build_subagents([{"type": "traj_reducer", "enabled": False}])

    assert [type(subagent).__name__ for subagent in subagents] == ["TrajReducerSubAgent"]


def test_shared_model_defaults_apply_only_to_llm_subagents():
    configurable_path = f"{__name__}.ConfigurableSubAgent"
    plain_llm_path = f"{__name__}.PlainLLMSubAgent"
    subagents = build_subagents(
        [
            {"type": configurable_path, "marker": "heuristic"},
            {"type": plain_llm_path},
        ],
        shared_model_config={"model_name": "fake-model"},
    )

    assert subagents[0].config == {"marker": "heuristic"}
    assert subagents[1].model.config.model_name == "fake-model"
    assert type(subagents[1].model).__name__ == "LitellmModel"


def test_procpilot_preserves_mixed_subagent_order_and_suffixes_duplicate_names():
    dotted_path = f"{__name__}.ConfigurableSubAgent"
    agent, _ = make_agent(
        subagents=[
            {"type": dotted_path, "name": "custom", "marker": "first"},
            ConfigurableSubAgent(config={"marker": "second"}, name="custom"),
            {"type": dotted_path, "name": "custom", "marker": "third"},
        ]
    )

    assert [subagent.name for subagent in agent.subagents] == ["custom", "custom_2", "custom_3"]
    assert [subagent.config["marker"] for subagent in agent.subagents] == ["first", "second", "third"]


def test_llm_subagent_can_declare_its_own_tool_bundle():
    subagent = CustomLLMSubAgent(config={"model": {"model_name": "fake-model"}})

    bundle = get_tool_bundle("test_custom_subagent")
    assert subagent.model.config.tool_bundle == "test_custom_subagent"
    assert bundle.tools == (CUSTOM_TOOL,)
    assert bundle.parser is parse_custom_tool_calls


def test_procpilot_runs_any_number_of_step_subagents_and_collects_stats():
    events: list[tuple[str, str]] = []
    agent, env = make_agent(
        subagents=[
            RecordingSubAgent(events, name="first"),
            RecordingSubAgent(events, name="second"),
            RecordingSubAgent(events, name="third"),
        ]
    )
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step"]
    assert events == [
        ("first", SubAgentHook.STEP),
        ("second", SubAgentHook.STEP),
        ("third", SubAgentHook.STEP),
    ]
    assert {name: stats["runs"] for name, stats in agent.subagent_stats.items()} == {
        "first": 1,
        "second": 1,
        "third": 1,
    }
    assert agent.serialize()["info"]["subagent_order"] == ["first", "second", "third"]


def test_later_subagents_observe_earlier_trajectory_repairs():
    counts: list[int] = []
    agent, _ = make_agent(
        subagents=[
            DropLatestStepSubAgent(name="drop_latest"),
            MessageCountSubAgent(counts, name="count_messages"),
        ]
    )
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [{"role": "system", "content": "system"}, message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert counts == [1]
    assert agent.messages == [{"role": "system", "content": "system"}]
    assert agent.subagent_stats["drop_latest"]["removed_steps"] == 1


def test_failing_subagent_does_not_prevent_later_subagents_from_running():
    events: list[tuple[str, str]] = []
    agent, env = make_agent(
        subagents=[
            FailingPredicateSubAgent(name="failing_predicate"),
            FailingSubAgent(name="failing"),
            InvalidOutcomeSubAgent(name="invalid_outcome"),
            ErrorOutcomeSubAgent(name="error_outcome"),
            RecordingSubAgent(events, name="recording"),
        ]
    )
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert events == [("recording", SubAgentHook.STEP)]
    assert agent.subagent_stats["failing_predicate"]["failed_runs"] == 1
    assert agent.subagent_stats["failing"]["failed_runs"] == 1
    assert agent.subagent_stats["invalid_outcome"]["failed_runs"] == 1
    assert agent.subagent_stats["error_outcome"]["failed_runs"] == 1
    assert agent.subagent_stats["error_outcome"]["removed_steps"] == 0
    assert agent.subagent_stats["error_outcome"]["removed_messages"] == 0
    assert agent.subagent_stats["error_outcome"]["blocked_submissions"] == 0
    assert agent.subagent_stats["recording"]["runs"] == 1
    assert "echo should-not-run" not in env.commands
    assert "echo restore-should-not-run" not in env.commands
    assert agent.messages


def test_submit_subagent_can_block_submission_and_inject_recovery_action():
    events: list[tuple[str, str]] = []
    blocker = SubmitBlockerSubAgent(name="blocker")
    observer = RecordingSubAgent(events, name="observer", hooks=[SubAgentHook.SUBMIT])
    agent, env = make_agent(subagents=[blocker, observer])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "submit"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["submit", "echo recovered"]
    assert not any(item.get("role") == "exit" for item in agent.messages)
    assert events == [("observer", SubAgentHook.SUBMIT)]
    assert agent.subagent_stats["blocker"]["blocked_submissions"] == 1
    assert agent.subagent_stats["blocker"]["injected_actions"] == 1


def test_step_subagent_state_restore_runs_silently_before_recovery():
    agent, env = make_agent(subagents=[StateRestoreSubAgent(name="restorer")])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [{"role": "system", "content": "system"}, message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "echo restore-state", "echo recovered"]
    # The restore command runs in the environment only; the trajectory must not mention it.
    assert not any("restore-state" in str(item) for item in agent.messages)
    interventions = [
        item["extra"]["intervention"] for item in agent.messages if item.get("extra", {}).get("intervention")
    ]
    assert [intervention["kind"] for intervention in interventions] == ["recovery"]
    assert interventions[0]["subagent"] == "restorer"
    assert agent.subagent_stats["restorer"]["executed_restore_actions"] == 1
    assert agent.subagent_stats["restorer"]["injected_actions"] == 1
    assert agent.subagent_traces["restorer"][-1]["state_restore_execution"]["command"] == "echo restore-state"


def test_recovery_command_injection_surfaces_recovery_thought_as_step_thought():
    agent, env = make_agent(subagents=[ThoughtfulRedirectSubAgent(name="thinker")])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "echo recovered"]
    injected = [
        item for item in agent.messages if item.get("extra", {}).get("intervention", {}).get("kind") == "recovery"
    ]
    assert len(injected) == 1
    thought = "Let me re-run the reproduction script to confirm the bug."
    # The THOUGHT is visible to the main agent; the rationale is kept only as provenance.
    assert injected[0]["content"].startswith(thought)
    assert "echo recovered" in injected[0]["content"]
    assert injected[0]["extra"]["intervention"]["recovery_thought"] == thought
    assert injected[0]["extra"]["intervention"]["rationale"] == "focus on reproducing the bug first"
    assert "focus on reproducing the bug first" not in injected[0]["content"]
    assert agent.subagent_stats["thinker"]["injected_actions"] == 1


def test_state_restore_command_must_not_submit():
    agent, env = make_agent(subagents=[SubmitInRestoreSubAgent(name="bad_restorer")])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    # The whole intervention is rejected: neither the restore nor the recovery command runs.
    assert env.commands == ["echo step"]
    assert agent.subagent_stats["bad_restorer"]["failed_runs"] == 1
    assert agent.subagent_stats["bad_restorer"]["injected_actions"] == 0
    assert agent.subagent_stats["bad_restorer"]["executed_restore_actions"] == 0


def test_state_restore_without_recovery_action_executes_silently():
    agent, env = make_agent(subagents=[RestoreOnlySubAgent(name="restore_only")])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "echo restore-only"]
    # Nothing is inserted into the trajectory.
    assert not any(item.get("extra", {}).get("intervention") for item in agent.messages)
    assert not any("restore-only" in str(item) for item in agent.messages)
    assert agent.subagent_stats["restore_only"]["executed_restore_actions"] == 1
    assert agent.subagent_stats["restore_only"]["injected_actions"] == 0


def test_failed_state_restore_returncode_blocks_recovery_action():
    agent, env = make_agent(subagents=[FailingRestoreSubAgent(name="bad_restore")])
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "fail restore"]
    assert agent.subagent_stats["bad_restore"]["executed_restore_actions"] == 1
    assert agent.subagent_stats["bad_restore"]["failed_runs"] == 1
    assert agent.subagent_stats["bad_restore"]["injected_actions"] == 0
    assert "return code 1" in agent.subagent_stats["bad_restore"]["last_error"]
    assert agent.subagent_traces["bad_restore"][-1]["state_restore_execution"]["returncode"] == 1


def test_recovery_text_mode_injects_guidance_without_executing_command():
    agent, env = make_agent(subagents=[RedirectSubAgent(name="redirector")], recovery_injection_mode="text")
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step"]
    assert "echo recovered" not in env.commands
    guidance = [item for item in agent.messages if item.get("extra", {}).get("intervention", {}).get("kind") == "recovery_text"]
    assert len(guidance) == 1
    assert guidance[0]["role"] == "user"
    assert "focus on reproducing the bug first" in guidance[0]["content"]
    assert guidance[0]["extra"]["intervention"]["subagent"] == "redirector"
    assert "echo recovered" not in guidance[0]["content"]
    assert agent.subagent_stats["redirector"]["injected_actions"] == 1
    # Strict chat templates reject consecutive user messages, so guidance is merged into the observation.
    roles = [item.get("role") for item in agent.messages]
    assert not any(roles[i] == roles[i + 1] == "user" for i in range(len(roles) - 1))
    assert len(agent.messages) == 2  # action + merged observation


def test_recovery_text_mode_merges_into_tool_observation_for_toolcall_models():
    agent, env = make_agent(
        subagents=[RedirectSubAgent(name="redirector")],
        recovery_injection_mode="text",
        model=FakeToolCallModel(),
    )
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_1"}],
        "extra": {"actions": [{"command": "echo step", "tool_call_id": "call_1"}]},
    }
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step"]
    # Guidance is merged into the tool observation instead of adding a user turn.
    assert len(agent.messages) == 2
    assert not any(item.get("role") == "user" and item.get("extra", {}).get("intervention") for item in agent.messages)
    tool_messages = [item for item in agent.messages if item.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "focus on reproducing the bug first" in tool_messages[0]["content"]
    assert tool_messages[0]["extra"]["intervention"]["kind"] == "recovery_text"
    assert agent.subagent_stats["redirector"]["injected_actions"] == 1


def test_recovery_text_mode_skips_injection_when_rationale_empty():
    agent, env = make_agent(
        subagents=[EmptyRationaleRedirectSubAgent(name="empty")], recovery_injection_mode="text"
    )
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step"]
    assert not any(item.get("extra", {}).get("intervention") for item in agent.messages)
    assert agent.subagent_stats["empty"]["injected_actions"] == 0


def test_recovery_text_mode_disables_trajectory_edits_and_appends_rationale():
    agent, env = make_agent(subagents=[RedundantStepSubAgent(name="reducer")], recovery_injection_mode="text")
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert agent.subagents[0].edit_trajectory is False
    # Nothing is deleted; the deletion verdict becomes guidance.
    assert len(agent.messages) == 2
    assert "the last step was redundant" in agent.messages[-1]["content"]
    assert agent.subagent_stats["reducer"]["removed_steps"] == 0
    assert agent.subagent_stats["reducer"]["injected_actions"] == 1


def test_command_mode_keeps_trajectory_edits_enabled():
    agent, _ = make_agent(subagents=[RedundantStepSubAgent(name="reducer")])

    assert agent.subagents[0].edit_trajectory is True


def test_recovery_text_mode_blocked_submission_gets_guidance_only():
    agent, env = make_agent(subagents=[SubmitBlockerSubAgent(name="blocker")], recovery_injection_mode="text")
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}, {"command": "submit"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "submit"]
    assert not any(item.get("role") == "exit" for item in agent.messages)
    assert "submission needs more work" in agent.messages[-1]["content"]
    assert agent.subagent_stats["blocker"]["blocked_submissions"] == 1
    assert agent.subagent_stats["blocker"]["injected_actions"] == 1


def test_recovery_text_mode_adds_nothing_without_a_defect():
    agent, env = make_agent(subagents=[RecordingSubAgent([], name="quiet")], recovery_injection_mode="text")
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert agent.messages[-1]["content"] == "echo step"
    assert agent.subagent_stats["quiet"]["injected_actions"] == 0


def test_state_restore_disabled_skips_execution_but_still_injects_recovery():
    agent, env = make_agent(subagents=[StateRestoreSubAgent(name="restorer")], state_restore_enabled=False)
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [{"role": "system", "content": "system"}, message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step", "echo recovered"]
    assert "echo restore-state" not in env.commands
    assert agent.subagent_stats["restorer"]["executed_restore_actions"] == 0
    assert agent.subagent_stats["restorer"]["skipped_restore_actions"] == 1
    assert agent.subagent_stats["restorer"]["injected_actions"] == 1
    skipped = agent.subagent_traces["restorer"][-1]["state_restore_skipped"]
    assert skipped["command"] == "echo restore-state"
    assert "state_restore_enabled" in skipped["reason"]
    assert "state_restore_execution" not in agent.subagent_traces["restorer"][-1]


def test_state_restore_disabled_with_restore_only_subagent_is_a_noop():
    # Like traj_reducer, which returns a restore command but no recovery.
    agent, env = make_agent(subagents=[RestoreOnlySubAgent(name="restore_only")], state_restore_enabled=False)
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert env.commands == ["echo step"]
    assert "echo restore-only" not in env.commands
    assert agent.subagent_stats["restore_only"]["executed_restore_actions"] == 0
    assert agent.subagent_stats["restore_only"]["skipped_restore_actions"] == 1
    assert agent.subagent_stats["restore_only"]["injected_actions"] == 0
    assert agent.subagent_traces["restore_only"][-1]["state_restore_skipped"]["command"] == "echo restore-only"


def test_build_app_sets_ablation_overrides():
    from minisweagent.run.benchmarks import procpilot_swebench

    try:
        returned_app = procpilot_swebench.build_app({"agent": {"recovery_injection_mode": "text"}})
        assert returned_app is procpilot_swebench.app
        assert procpilot_swebench._ABLATION_CONFIG_OVERRIDES == {"agent": {"recovery_injection_mode": "text"}}
    finally:
        # Reset the module-level state for other tests.
        procpilot_swebench.build_app(None)


def test_subagents_can_be_disabled_by_name():
    events: list[tuple[str, str]] = []
    agent, _ = make_agent(
        subagents=[
            RecordingSubAgent(events, name="enabled"),
            RecordingSubAgent(events, name="disabled"),
        ],
        disabled_subagents=["disabled"],
    )
    message = {"role": "assistant", "content": "", "extra": {"actions": [{"command": "echo step"}]}}
    agent.messages = [message]
    agent.n_calls = 1

    agent.execute_actions(message)

    assert events == [("enabled", SubAgentHook.STEP)]
    assert agent.subagent_stats["disabled"]["runs"] == 0
