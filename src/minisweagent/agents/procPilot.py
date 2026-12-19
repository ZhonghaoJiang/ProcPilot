"""PROCPILOT main agent with pluggable trajectory-aware subagents."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from jinja2 import StrictUndefined, Template
from pydantic import Field

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import Submitted
from minisweagent.prompts import load_prompts
from minisweagent.subagents import (
    SubAgent,
    SubAgentContext,
    SubAgentHook,
    SubAgentOutcome,
    build_subagents,
    ensure_unique_subagent_names,
)
from minisweagent.utils.trajectory import is_observation_message

DEFAULT_RECOVERY_TEXT_TEMPLATE = load_prompts("text_guidance")["recovery_text_template"]


class ProcPilotAgentConfig(AgentConfig):
    """Configuration for the subagent-driven PROCPILOT main agent."""

    subagents: list[dict[str, Any]] = Field(default_factory=list)
    """Open-ended declarative subagent specs."""
    subagent_model: dict[str, Any] = Field(default_factory=dict)
    """Model defaults merged into every declaratively configured LLM subagent."""
    disabled_subagents: list[str] = Field(default_factory=list)
    """Subagent names or registered types to disable after construction."""
    recovery_injection_mode: Literal["command", "text"] = "command"
    """``"command"`` executes the recovery as an agent step; ``"text"`` (ablation) only shows the rationale."""
    recovery_text_template: str = DEFAULT_RECOVERY_TEXT_TEMPLATE
    """Guidance template for text mode; receives ``rationale`` and ``recovery_command``."""
    state_restore_enabled: bool = True
    """Whether to execute ``state_restore_action``; ``False`` (ablation) only records the decision."""


class ProcPilotAgent(DefaultAgent):
    """Bash-only main agent that exposes its trajectory to any number of subagents."""

    def __init__(
        self,
        *args,
        subagents: list[dict | SubAgent] | None = None,
        subagent_models: dict[str, Any] | None = None,
        config_class: type = ProcPilotAgentConfig,
        **kwargs,
    ):
        provided_subagents = subagents is not None
        specs: list[dict] = []
        subagent_order: list[int | SubAgent] = []
        for subagent in subagents or []:
            if isinstance(subagent, SubAgent):
                subagent_order.append(subagent)
            elif isinstance(subagent, dict):
                subagent_order.append(len(specs))
                specs.append(copy.deepcopy(subagent))
            else:
                raise TypeError(
                    "ProcPilotAgent subagents must be declarative dict specs or SubAgent instances; "
                    f"got {type(subagent).__name__}."
                )

        if provided_subagents:
            kwargs["subagents"] = specs
        super().__init__(*args, config_class=config_class, **kwargs)

        disabled_subagents = set(self.config.disabled_subagents)
        configured_specs = copy.deepcopy(self.config.subagents)
        if not provided_subagents:
            subagent_order = list(range(len(configured_specs)))
        for spec in configured_specs:
            spec_name = spec.get("name") or spec.get("type", "").split(".")[-1]
            if spec_name in disabled_subagents or spec.get("type") in disabled_subagents:
                spec["enabled"] = False

        configured_subagents = build_subagents(
            configured_specs,
            models=subagent_models,
            shared_model_config=self._shared_subagent_model_config(),
            ensure_unique_names=False,
        )
        ordered_subagents = [
            configured_subagents[item] if isinstance(item, int) else item
            for item in subagent_order
        ]
        self.subagents = ensure_unique_subagent_names(ordered_subagents)
        for subagent in self.subagents:
            if subagent.name in disabled_subagents or subagent.type_name in disabled_subagents:
                subagent.enabled = False
            if self.config.recovery_injection_mode == "text":
                subagent.edit_trajectory = False
        self._subagent_cost = 0.0
        self.subagent_stats: dict[str, dict] = {}
        self.subagent_traces: dict[str, list[dict]] = {}
        self.raw_messages: list[dict] = []
        self._reset_subagent_state()

    def _shared_subagent_model_config(self) -> dict:
        config = copy.deepcopy(self.config.subagent_model)
        if not config.get("model_name"):
            model_name = getattr(getattr(self.model, "config", None), "model_name", None)
            if model_name:
                config["model_name"] = model_name
        return config

    @staticmethod
    def _fresh_subagent_stats() -> dict:
        return {
            "runs": 0,
            "model_calls": 0,
            "model_cost": 0.0,
            "removed_steps": 0,
            "removed_messages": 0,
            "failed_runs": 0,
            "injected_actions": 0,
            "executed_restore_actions": 0,
            "skipped_restore_actions": 0,
            "blocked_submissions": 0,
            "last_rationale": "",
            "last_error": "",
            "last_extra": {},
        }

    def _reset_subagent_state(self) -> None:
        self._subagent_cost = 0.0
        self.subagent_stats = {subagent.name: self._fresh_subagent_stats() for subagent in self.subagents}
        self.subagent_traces = {subagent.name: [] for subagent in self.subagents}

    def run(self, task: str = "", **kwargs) -> dict:
        self._reset_subagent_state()
        self.raw_messages = []
        return super().run(task, **kwargs)

    def add_messages(self, *messages: dict) -> list[dict]:
        added = super().add_messages(*messages)
        self.raw_messages.extend(copy.deepcopy(added))
        return added

    def query(self) -> dict:
        self._normalize_message_history()
        # Subagent spend is reported but does not consume the main agent's cost limit.
        self.cost -= self._subagent_cost
        try:
            return super().query()
        finally:
            self.cost += self._subagent_cost

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute bash-only actions, then expose the completed step to subagents."""
        actions = message.get("extra", {}).get("actions", [])
        self._validate_bash_actions(actions)
        outputs = []
        for action in actions:
            try:
                outputs.append(self.env.execute(action))
            except Submitted as submitted:
                return self._handle_submission_attempt(message, submitted, outputs)

        observations = self.add_messages(
            *self.model.format_observation_messages(message, outputs, self.get_template_vars())
        )
        self._run_step_subagents()
        return observations

    def _make_subagent_context(self, hook: str, *, submission: str | None = None) -> SubAgentContext:
        return SubAgentContext(
            hook=hook,
            messages=self.messages,
            template_vars=self.get_template_vars(),
            n_calls=self.n_calls,
            cost=self.cost,
            submission=submission,
        )

    def _run_subagent(self, subagent: SubAgent, context: SubAgentContext) -> SubAgentOutcome | None:
        messages_before = copy.deepcopy(context.messages)
        try:
            if not subagent.should_run(context):
                context.messages[:] = messages_before
                return None
            outcome = subagent.observe(context)
            if not isinstance(outcome, SubAgentOutcome):
                raise TypeError(
                    f"Subagent {subagent.name!r} returned {type(outcome).__name__}; expected SubAgentOutcome."
                )
            outcome.validate()
            if outcome.error:
                context.messages[:] = messages_before
            else:
                # Edits may not be reported in removed_messages, so always normalize.
                self._normalize_message_history()
            self._record_subagent_outcome(subagent, context, outcome)
            return outcome
        except Exception as e:  # one subagent must not break the main trajectory
            context.messages[:] = messages_before
            self.logger.warning("Subagent %r failed: %s", subagent.name, e, exc_info=True)
            outcome = SubAgentOutcome(error=str(e), trace={"error": str(e)})
            self._record_subagent_outcome(subagent, context, outcome)
            return outcome

    def _record_subagent_outcome(
        self,
        subagent: SubAgent,
        context: SubAgentContext,
        outcome: SubAgentOutcome,
    ) -> None:
        """Aggregate one validated outcome into stats and trace data."""
        trace = copy.deepcopy(outcome.trace)
        extra = copy.deepcopy(outcome.extra)
        # In text mode subagents do not edit the trajectory, so nothing is actually removed.
        no_removal = outcome.error or self.config.recovery_injection_mode == "text"
        removed_steps = 0 if no_removal else outcome.removed_steps
        removed_messages = 0 if no_removal else outcome.removed_messages
        block_submission = False if outcome.error else outcome.block_submission
        stats = self.subagent_stats[subagent.name]
        self.subagent_traces[subagent.name].append(
            {
                "hook": context.hook,
                "n_calls": context.n_calls,
                "outcome": {
                    "removed_steps": removed_steps,
                    "removed_messages": removed_messages,
                    "model_cost": outcome.model_cost,
                    "model_called": outcome.model_called,
                    "error": outcome.error,
                    "rationale": outcome.rationale,
                    "recovery_action": outcome.recovery_action,
                    "state_restore_action": outcome.state_restore_action,
                    "insert_at": outcome.insert_at,
                    "block_submission": block_submission,
                    "extra": extra,
                },
                "trace": trace,
            }
        )
        self.cost += outcome.model_cost
        self._subagent_cost += outcome.model_cost
        stats["runs"] += 1
        stats["model_calls"] += int(outcome.model_called)
        stats["model_cost"] += outcome.model_cost
        stats["removed_steps"] += removed_steps
        stats["removed_messages"] += removed_messages
        stats["last_rationale"] = outcome.rationale
        stats["last_error"] = outcome.error
        stats["last_extra"] = extra
        if outcome.error:
            stats["failed_runs"] += 1
        if block_submission:
            stats["blocked_submissions"] += 1

    def _dispatch_subagents(
        self,
        hook: str,
        *,
        submission: str | None = None,
    ) -> Iterator[tuple[SubAgent, SubAgentOutcome]]:
        """Run all enabled subagents for one hook in configured order."""
        for subagent in self.subagents:
            context = self._make_subagent_context(hook, submission=submission)
            outcome = self._run_subagent(subagent, context)
            if outcome is None:
                continue
            yield subagent, outcome

    def _apply_subagent_recovery(self, subagent: SubAgent, outcome: SubAgentOutcome) -> None:
        """Silently run the state-restore command, then inject the recovery step.

        The restore never enters the main trajectory. If it fails, the recovery is skipped.
        """
        restore_command = outcome.state_restore_action.strip()
        recovery_command = outcome.recovery_action.strip()
        if not restore_command and not recovery_command:
            return
        if any("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command for command in (restore_command, recovery_command)):
            error = "Subagent recovery and state-restore actions must not submit the task."
            self.logger.warning("Subagent %r steered actions rejected: %s", subagent.name, error)
            self.subagent_stats[subagent.name]["failed_runs"] += 1
            self.subagent_stats[subagent.name]["last_error"] = error
            return
        if restore_command:
            if not self.config.state_restore_enabled:
                self._record_state_restore_skip(subagent, restore_command)
                self.subagent_stats[subagent.name]["skipped_restore_actions"] += 1
            else:
                try:
                    restore_output = self.env.execute({"command": restore_command})
                except Exception as e:
                    self.logger.warning("Subagent %r state-restore action failed: %s", subagent.name, e, exc_info=True)
                    self.subagent_stats[subagent.name]["failed_runs"] += 1
                    self.subagent_stats[subagent.name]["last_error"] = str(e)
                    return
                self._record_state_restore_execution(subagent, restore_command, restore_output)
                self.subagent_stats[subagent.name]["executed_restore_actions"] += 1
                returncode = restore_output.get("returncode")
                if returncode not in (0, None):
                    error = f"Subagent state-restore action failed with return code {returncode}."
                    self.logger.warning("Subagent %r state-restore action failed: %s", subagent.name, error)
                    self.subagent_stats[subagent.name]["failed_runs"] += 1
                    self.subagent_stats[subagent.name]["last_error"] = error
                    return
        if not recovery_command:
            return
        messages_before = copy.deepcopy(self.messages)
        try:
            injected = self._apply_recovery_directive(subagent, outcome, recovery_command)
        except Exception as e:
            self.messages[:] = messages_before
            self.logger.warning("Subagent %r recovery action failed: %s", subagent.name, e, exc_info=True)
            self.subagent_stats[subagent.name]["failed_runs"] += 1
            self.subagent_stats[subagent.name]["last_error"] = str(e)
            return
        if injected:
            self.subagent_stats[subagent.name]["injected_actions"] += 1

    def _apply_recovery_directive(self, subagent: SubAgent, outcome: SubAgentOutcome, recovery_command: str) -> bool:
        """Inject ``recovery_command`` as an executed bash step."""
        self._inject_recovery_action(
            recovery_command,
            insert_at=outcome.insert_at,
            subagent=subagent,
            rationale=outcome.rationale,
            thought=outcome.recovery_thought,
        )
        return True

    def _inject_recovery_text(
        self, rationale: str, *, insert_at: int | None, subagent: SubAgent, recovery_command: str
    ) -> bool:
        """Add the rationale to the trajectory as guidance text; return whether anything was added.

        Guidance is merged into a preceding observation/``user`` turn because strict chat templates (e.g. Qwen)
        reject consecutive ``user`` messages.
        """
        if not (rationale or "").strip():
            self.logger.debug(
                "Subagent %r text-guidance injection skipped: no rationale to surface.", subagent.name
            )
            return False
        guidance = (
            Template(self.config.recovery_text_template, undefined=StrictUndefined)
            .render(rationale=rationale, recovery_command=recovery_command)
            .strip()
        )
        if not guidance:
            self.logger.debug(
                "Subagent %r text-guidance injection skipped: rendered guidance is empty.", subagent.name
            )
            return False
        insert_at = len(self.messages) if insert_at is None else max(0, min(insert_at, len(self.messages)))
        preceding = self.messages[insert_at - 1] if insert_at >= 1 else None
        if preceding is not None and (is_observation_message(preceding) or preceding.get("role") == "user"):
            self._merge_recovery_text_into_message(preceding, guidance, rationale=rationale, subagent=subagent)
        else:
            guidance_message = self._build_recovery_text_message(guidance, rationale=rationale, subagent=subagent)
            self._insert_messages(insert_at, guidance_message)
        self._normalize_message_history()
        return True

    def _merge_recovery_text_into_message(
        self, message: dict, guidance: str, *, rationale: str, subagent: SubAgent
    ) -> None:
        """Append guidance to an existing message in place."""
        existing = message.get("content")
        if isinstance(existing, list):
            # Multimodal content
            message["content"] = [*existing, {"type": "text", "text": guidance}]
        else:
            existing_str = existing if isinstance(existing, str) else ""
            separator = "\n\n" if existing_str.strip() else ""
            message["content"] = f"{existing_str}{separator}{guidance}"
        message.setdefault("extra", {})["intervention"] = self._recovery_text_intervention(rationale, subagent)

    def _build_recovery_text_message(self, guidance: str, *, rationale: str, subagent: SubAgent) -> dict:
        """Build a standalone ``user`` guidance message."""
        intervention = self._recovery_text_intervention(rationale, subagent)
        message = self.model.format_message(role="user", content=guidance, extra={"intervention": intervention})
        message.setdefault("extra", {})["intervention"] = intervention
        return message

    @staticmethod
    def _recovery_text_intervention(rationale: str, subagent: SubAgent) -> dict:
        return {
            "subagent": subagent.name,
            "subagent_type": subagent.type_name,
            "kind": "recovery_text",
            "rationale": rationale,
        }

    def _record_state_restore_skip(self, subagent: SubAgent, command: str) -> None:
        """Record a restore command that the ablation did not execute."""
        traces = self.subagent_traces[subagent.name]
        if traces:
            traces[-1]["state_restore_skipped"] = {
                "command": command,
                "reason": "state_restore_enabled=False",
            }

    def _record_state_restore_execution(self, subagent: SubAgent, command: str, output: dict) -> None:
        """Record the restore result in the subagent trace; the main trajectory never shows it."""
        traces = self.subagent_traces[subagent.name]
        if traces:
            traces[-1]["state_restore_execution"] = {
                "command": command,
                "returncode": output.get("returncode"),
                "output": output.get("output", ""),
                "exception_info": output.get("exception_info", ""),
            }

    def _apply_text_guidance(self, subagent: SubAgent, outcome: SubAgentOutcome) -> None:
        """Text mode: when the judge found a defect, append its rationale as guidance; edit nothing."""
        found_defect = (
            outcome.removed_steps or outcome.removed_messages or outcome.recovery_action or outcome.block_submission
        )
        if found_defect and self._inject_recovery_text(
            outcome.rationale, insert_at=None, subagent=subagent, recovery_command=outcome.recovery_action
        ):
            self.subagent_stats[subagent.name]["injected_actions"] += 1

    def _run_step_subagents(self) -> None:
        for subagent, outcome in self._dispatch_subagents(SubAgentHook.STEP):
            if outcome.error:
                continue
            if self.config.recovery_injection_mode == "text":
                self._apply_text_guidance(subagent, outcome)
            elif outcome.recovery_action or outcome.state_restore_action:
                self._apply_subagent_recovery(subagent, outcome)

    def _handle_submission_attempt(self, message: dict, submitted: Submitted, outputs: list[dict]) -> list[dict]:
        executed_count = len(outputs)
        original_message = copy.deepcopy(message)
        observation_messages = self._finalize_interrupted_action_message(message, executed_count, outputs)
        submitted_message = submitted.messages[0]
        submission = submitted_message.get("extra", {}).get("submission", "")

        submission_blocked = False
        for subagent, outcome in self._dispatch_subagents(SubAgentHook.SUBMIT, submission=submission):
            if not outcome.error and outcome.block_submission:
                submission_blocked = True
                if self.config.recovery_injection_mode == "text":
                    self._apply_text_guidance(subagent, outcome)
                elif outcome.recovery_action or outcome.state_restore_action:
                    self._apply_subagent_recovery(subagent, outcome)
        if submission_blocked:
            return observation_messages

        self._restore_submitted_action_message(original_message, executed_count)
        self.add_messages(*submitted.messages)
        self._normalize_message_history()
        return observation_messages

    def serialize(self, *extra_dicts) -> dict:
        self._normalize_message_history()
        return super().serialize(
            {
                "info": {
                    "subagents": self.subagent_stats,
                    "subagent_order": [subagent.name for subagent in self.subagents],
                }
            },
            *extra_dicts,
        )

    def save(self, path: Path | None, *extra_dicts) -> dict:
        data = super().save(path, *extra_dicts)
        if path:
            self._save_raw_main_trajectory(
                path.with_name(f"{path.stem}.raw_main_agent.json"),
                parent_path=path,
                extra_dicts=extra_dicts,
            )
            for index, subagent in enumerate(self.subagents, start=1):
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", subagent.name).strip("._") or "subagent"
                self._save_subagent_trajectory(
                    path.with_name(f"{path.stem}.subagent_{index:02d}.{safe_name}.json"),
                    name=subagent.name,
                    stats=self.subagent_stats[subagent.name],
                    traces=self.subagent_traces[subagent.name],
                    parent_path=path,
                )
        return data

    def _save_subagent_trajectory(
        self,
        path: Path,
        *,
        name: str,
        stats: dict,
        traces: list[dict],
        parent_path: Path,
    ) -> None:
        payload = {
            "info": {
                "subagent": name,
                "parent_trajectory": str(parent_path),
                "stats": stats,
            },
            "runs": traces,
        }
        path.write_text(json.dumps(payload, indent=2))

    def _save_raw_main_trajectory(self, path: Path, *, parent_path: Path, extra_dicts: tuple[dict, ...]) -> None:
        payload = super().serialize(
            {
                "info": {
                    "trajectory_role": "raw_main_agent",
                    "cleaned_trajectory": str(parent_path),
                }
            },
            *extra_dicts,
        )
        payload["messages"] = copy.deepcopy(self.raw_messages)
        path.write_text(json.dumps(payload, indent=2))

    def _finalize_interrupted_action_message(self, message: dict, executed_count: int, outputs: list[dict]) -> list[dict]:
        """Normalize an assistant action message interrupted by submission."""
        if executed_count == 0:
            if self.messages and self.messages[-1] is message:
                self.messages.pop()
            return []

        executed_message = self._trim_message_to_executed_actions(message, executed_count)
        observation_messages = self.model.format_observation_messages(executed_message, outputs, self.get_template_vars())
        self.add_messages(*observation_messages)
        self._normalize_message_history()
        return observation_messages

    def _trim_message_to_executed_actions(self, message: dict, executed_count: int) -> dict:
        trimmed_message = copy.deepcopy(message)
        trimmed_actions = list(trimmed_message.get("extra", {}).get("actions", []))[:executed_count]
        trimmed_message.setdefault("extra", {})["actions"] = trimmed_actions
        if isinstance(trimmed_message.get("tool_calls"), list):
            trimmed_message["tool_calls"] = trimmed_message["tool_calls"][:executed_count]
        return trimmed_message

    def _restore_submitted_action_message(self, original_message: dict, executed_count: int) -> None:
        restored_message = self._trim_message_to_executed_actions(original_message, executed_count + 1)
        if executed_count <= 0:
            self.messages.append(restored_message)
            return

        action_index = len(self.messages) - executed_count - 1
        if 0 <= action_index < len(self.messages):
            self.messages[action_index] = restored_message
        else:
            self.messages.append(restored_message)

    def _inject_recovery_action(
        self, command: str, *, insert_at: int | None, subagent: SubAgent, rationale: str, thought: str = ""
    ) -> None:
        # Clamp: a custom subagent may return an out-of-range index.
        insert_at = len(self.messages) if insert_at is None else max(0, min(insert_at, len(self.messages)))
        recovery_message = self._build_recovery_action_message(
            command, rationale=rationale, subagent=subagent, thought=thought
        )
        self._insert_messages(insert_at, recovery_message)
        action = recovery_message["extra"]["actions"][0]
        recovery_output = self.env.execute(action)
        recovery_observations = self.model.format_observation_messages(
            recovery_message, [recovery_output], self.get_template_vars()
        )
        self._insert_messages(insert_at + 1, *recovery_observations)
        self._normalize_message_history()

    def _build_recovery_action_message(
        self, command: str, *, rationale: str, subagent: SubAgent, thought: str = ""
    ) -> dict:
        """Build the injected recovery turn in the main model's native action format.

        ``thought`` is visible to the main agent; ``rationale`` is kept only in ``extra.intervention``, which is
        stripped before the request is sent.
        """
        intervention = {
            "subagent": subagent.name,
            "subagent_type": subagent.type_name,
            "kind": "recovery",
            "rationale": rationale,
            "recovery_thought": thought,
        }
        formatter = getattr(self.model, "format_action_message", None)
        if callable(formatter):
            message = formatter(command, thought=thought)
        else:
            message = self.model.format_message(
                role="assistant",
                content=self._format_recovery_content(command, thought=thought),
                extra={"actions": [{"command": command}]},
            )
        extra = message.setdefault("extra", {})
        if not extra.get("actions"):
            extra["actions"] = [{"command": command}]
        extra["intervention"] = intervention
        return message

    @staticmethod
    def _format_recovery_content(command: str, *, thought: str = "") -> str:
        """Render a fenced command for models without ``format_action_message``."""
        fenced = f"```mswea_bash_command\n{command}\n```"
        return f"{thought.strip()}\n\n{fenced}" if thought.strip() else fenced

    def _insert_messages(self, index: int, *messages: dict) -> list[dict]:
        inserted = list(messages)
        self.messages[index:index] = inserted
        return inserted

    def _normalize_message_history(self) -> None:
        normalized_messages = self._sanitize_message_sequence(self.messages)
        if len(normalized_messages) != len(self.messages):
            self.logger.warning(
                "Normalized message history from %s to %s messages to preserve action/observation consistency.",
                len(self.messages),
                len(normalized_messages),
            )
        self.messages[:] = normalized_messages

    def _sanitize_message_sequence(self, messages: list[dict]) -> list[dict]:
        sanitized: list[dict] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            if self._is_tool_call_action_message(message):
                step_messages, consumed = self._sanitize_tool_call_step(messages, index)
                sanitized.extend(step_messages)
                index += consumed
                continue
            if self._is_retry_tool_call_message(message):
                retry_messages, consumed = self._sanitize_retry_tool_call_sequence(messages, index)
                sanitized.extend(retry_messages)
                index += consumed
                continue
            if self._is_plain_action_message(message):
                step_messages, consumed = self._sanitize_plain_action_step(messages, index)
                sanitized.extend(step_messages)
                index += consumed
                continue
            if is_observation_message(message):
                index += 1
                continue
            sanitized.append(message)
            index += 1
        return sanitized

    def _sanitize_tool_call_step(self, messages: list[dict], start: int) -> tuple[list[dict], int]:
        message = messages[start]
        actions = list(message.get("extra", {}).get("actions", []))
        tool_calls = list(message.get("tool_calls") or [])
        usable_count = min(len(actions), len(tool_calls))
        if usable_count <= 0:
            return [], 1

        expected_tool_call_ids: list[str] = []
        for action, tool_call in zip(actions[:usable_count], tool_calls[:usable_count]):
            tool_call_id = action.get("tool_call_id") or self._extract_tool_call_id(tool_call)
            if not tool_call_id:
                return [], 1
            expected_tool_call_ids.append(tool_call_id)

        matched_observations: list[dict] = []
        cursor = start + 1
        for tool_call_id in expected_tool_call_ids:
            if cursor >= len(messages):
                break
            observation = messages[cursor]
            if observation.get("role") != "tool" or observation.get("tool_call_id") != tool_call_id:
                break
            matched_observations.append(observation)
            cursor += 1

        completed_count = len(matched_observations)
        preserve_submitted_action = self._has_trailing_submitted_action(messages, cursor, usable_count, completed_count)
        if completed_count <= 0 and not preserve_submitted_action:
            return [], 1

        kept_count = completed_count + 1 if preserve_submitted_action else completed_count
        trimmed_message = self._trim_action_message(message, actions[:kept_count], tool_calls[:kept_count])
        return [trimmed_message, *matched_observations], 1 + completed_count

    def _sanitize_retry_tool_call_sequence(self, messages: list[dict], start: int) -> tuple[list[dict], int]:
        message = copy.deepcopy(messages[start])
        tool_calls = list(message.get("tool_calls") or [])
        expected_tool_call_ids = {
            tool_call_id for tool_call in tool_calls if (tool_call_id := self._extract_tool_call_id(tool_call))
        }

        matched_feedback: list[dict] = []
        cursor = start + 1
        while cursor < len(messages):
            feedback = messages[cursor]
            if feedback.get("role") != "tool":
                break
            feedback_tool_call_id = str(feedback.get("tool_call_id") or "")
            if expected_tool_call_ids and feedback_tool_call_id not in expected_tool_call_ids:
                break
            matched_feedback.append(copy.deepcopy(feedback))
            cursor += 1

        return [message, *matched_feedback], 1 + len(matched_feedback)

    def _sanitize_plain_action_step(self, messages: list[dict], start: int) -> tuple[list[dict], int]:
        message = messages[start]
        actions = list(message.get("extra", {}).get("actions", []))
        if not actions:
            return [], 1

        observations: list[dict] = []
        cursor = start + 1
        while cursor < len(messages) and is_observation_message(messages[cursor]):
            observation = messages[cursor]
            if observation.get("role") == "tool":
                break
            observations.append(observation)
            cursor += 1

        completed_count = min(len(actions), len(observations))
        preserve_submitted_action = self._has_trailing_submitted_action(messages, cursor, len(actions), completed_count)
        if completed_count <= 0 and not preserve_submitted_action:
            return [], 1

        kept_count = completed_count + 1 if preserve_submitted_action else completed_count
        trimmed_message = self._trim_action_message(message, actions[:kept_count], None)
        return [trimmed_message, *observations[:completed_count]], 1 + completed_count

    def _has_trailing_submitted_action(
        self,
        messages: list[dict],
        next_index: int,
        total_actions: int,
        completed_count: int,
    ) -> bool:
        return (
            completed_count < total_actions
            and next_index < len(messages)
            and messages[next_index].get("role") == "exit"
            and messages[next_index].get("extra", {}).get("exit_status") == "Submitted"
        )

    def _trim_action_message(self, message: dict, actions: list[dict], tool_calls: list[dict] | None) -> dict:
        trimmed_message = copy.deepcopy(message)
        trimmed_message.setdefault("extra", {})["actions"] = actions
        if tool_calls is None:
            trimmed_message.pop("tool_calls", None)
        elif isinstance(trimmed_message.get("tool_calls"), list):
            trimmed_message["tool_calls"] = tool_calls
        return trimmed_message

    def _extract_tool_call_id(self, tool_call: dict) -> str:
        if isinstance(tool_call, dict):
            return str(tool_call.get("id") or "")
        return str(getattr(tool_call, "id", "") or "")

    def _is_tool_call_action_message(self, message: dict) -> bool:
        return bool(message.get("extra", {}).get("actions")) and bool(message.get("tool_calls"))

    def _is_retry_tool_call_message(self, message: dict) -> bool:
        return message.get("role") == "assistant" and bool(message.get("tool_calls")) and not message.get(
            "extra", {}
        ).get("actions")

    def _is_plain_action_message(self, message: dict) -> bool:
        return bool(message.get("extra", {}).get("actions")) and not message.get("tool_calls")

    def _validate_bash_actions(self, actions: list[dict]) -> None:
        for action in actions:
            command = action.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ValueError("ProcPilotAgent only supports bash command actions with a non-empty `command`.")

            tool_name = action.get("tool") or action.get("name")
            if tool_name not in (None, "", "bash"):
                raise ValueError(f"ProcPilotAgent only supports the `bash` tool, got {tool_name!r}.")
