"""LLM-driven goal maintenance for ProcPilotAgent."""

import copy
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from minisweagent.exceptions import FormatError
from minisweagent.prompts import bind_format_error_template, load_prompts, render_template
from minisweagent.subagents.base import LLMSubAgent, SubAgentHook, SubAgentOutcome, register_subagent
from minisweagent.subagents.goal_maintainer.tools import (
    GOAL_MAINTAINER_REDIRECT_TOOL_NAME,
    GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME,
    MAINTAIN_GOAL_NOOP_TOOL,
    MAINTAIN_GOAL_REDIRECT_TOOL,
    parse_goal_maintainer_toolcall_actions,
)
from minisweagent.subagents.state_restore import run_state_restore_phase
from minisweagent.utils.trajectory import collect_completed_steps

logger = logging.getLogger("goal_maintainer")

PROMPTS = load_prompts("goal_maintainer")
TOOL_NAMES = {
    "stay_on_track_tool": GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME,
    "redirect_tool": GOAL_MAINTAINER_REDIRECT_TOOL_NAME,
}


class GoalMaintainerConfig(BaseModel):
    last_k_steps: int = 5
    max_attempts: int = 3
    max_message_chars: int = 3000
    goals: list[str] = Field(default_factory=lambda: list(PROMPTS["default_goals"]))
    system_template: str = PROMPTS["system_template"]
    instance_template: str = PROMPTS["instance_template"]
    retry_tool_template: str = PROMPTS["retry_tool_template"]
    retry_feedback_template: str = PROMPTS["retry_feedback_template"]
    model: dict[str, Any] = Field(default_factory=dict)


@register_subagent("goal_maintainer")
class GoalMaintainerSubAgent(LLMSubAgent):
    """An LLM subagent that keeps the main agent aligned with the issue-fixing workflow (per step)."""

    config_class = GoalMaintainerConfig
    default_tool_bundle = "goal_maintainer"
    tool_bundle_tools = (MAINTAIN_GOAL_NOOP_TOOL, MAINTAIN_GOAL_REDIRECT_TOOL)
    tool_bundle_parser = parse_goal_maintainer_toolcall_actions
    tool_bundle_format_error_template = bind_format_error_template(PROMPTS["format_error_template"], **TOOL_NAMES)
    hooks = (SubAgentHook.STEP,)

    def _run(
        self, messages: list[dict], *, submission: str | None = None, template_vars: dict | None = None
    ) -> dict[str, Any]:
        result = {
            "removed_steps": 0,
            "removed_messages": 0,
            "model_cost": 0.0,
            "model_called": False,
            "redirected": False,
            "goal": "",
            "recovery_action": "",
            "recovery_thought": "",
            "state_restore_command": "",
            "rationale": "",
            "insert_at": None,
            "error": "",
            "trace": {
                "messages": [],
                "response": None,
                "action": None,
                "applied": None,
                "error": "",
                "attempts": [],
            },
        }
        if self.config.last_k_steps <= 0 or self.model is None:
            return result

        steps = collect_completed_steps(messages)
        if not steps:
            return result

        window = steps[-self.config.last_k_steps :]
        reducer_messages = self._build_messages(window, template_vars=template_vars or {})
        result["trace"]["messages"] = copy.deepcopy(reducer_messages)
        subagent_messages = copy.deepcopy(reducer_messages)

        try:
            for attempt_idx in range(self.config.max_attempts):
                attempt_record = {"attempt": attempt_idx + 1, "messages": copy.deepcopy(subagent_messages)}
                response = None
                try:
                    response = self.model.query(subagent_messages)
                    result["model_called"] = True
                    result["model_cost"] += response.get("extra", {}).get("cost", 0.0)
                    attempt_record["response"] = copy.deepcopy(response)
                    action = self._extract_goal_action(response)
                    attempt_record["action"] = copy.deepcopy(action)
                    applied = self._apply_action(messages, window, action)
                    attempt_record["applied"] = copy.deepcopy(applied)
                    result["trace"]["attempts"].append(attempt_record)
                    result["trace"]["response"] = copy.deepcopy(response)
                    result["trace"]["action"] = copy.deepcopy(action)
                    result["trace"]["applied"] = copy.deepcopy(applied)
                    result |= applied
                    break
                except FormatError as e:
                    attempt_record["error"] = str(e)
                    result["trace"]["attempts"].append(attempt_record)
                    if attempt_idx + 1 >= self.config.max_attempts:
                        raise
                    subagent_messages.extend(copy.deepcopy(e.messages))
                except ValueError as e:
                    attempt_record["error"] = str(e)
                    result["trace"]["attempts"].append(attempt_record)
                    if attempt_idx + 1 >= self.config.max_attempts:
                        raise
                    if response is not None:
                        subagent_messages.append(copy.deepcopy(response))
                        # Strict chat templates (e.g. Qwen) require a tool response for every tool call.
                        retry_messages = self._format_retry_tool_messages(response, str(e))
                        if retry_messages:
                            subagent_messages.extend(retry_messages)
                        else:
                            subagent_messages.append(self._format_retry_feedback(str(e)))
                    else:
                        subagent_messages.append(self._format_retry_feedback(str(e)))
            # Phase two: decide whether the deleted steps also require a repository restore.
            if result["redirected"] and result.get("restore_eligible") and self.edit_trajectory:
                phase_two = run_state_restore_phase(
                    self.model,
                    subagent_messages,
                    response,
                    deleted_step_ids=result.get("delete_step_ids", []),
                    max_attempts=self.config.max_attempts,
                )
                result["model_cost"] += phase_two["model_cost"]
                result["model_called"] = result["model_called"] or phase_two["model_called"]
                result["trace"]["state_restore_phase"] = phase_two["trace"]
                if phase_two["error"]:
                    raise RuntimeError(f"State-restore phase failed: {phase_two['error']}")
                result["state_restore_command"] = phase_two["command"]
        except Exception as e:
            logger.warning("Goal maintainer failed: %s", e, exc_info=True)
            result["error"] = str(e)
            result["trace"]["error"] = str(e)
        return result

    def _build_messages(self, window: list[dict], *, template_vars: dict) -> list[dict]:
        steps_payload = [self._serialize_step(step, index) for index, step in enumerate(window)]
        payload_vars = {
            "goals": self.config.goals,
            "steps": steps_payload,
            "steps_json": json.dumps(steps_payload, ensure_ascii=True, indent=2),
            **TOOL_NAMES,
            **template_vars,
        }
        system = render_template(self.config.system_template, **payload_vars)
        instance = render_template(self.config.instance_template, **payload_vars)
        return [
            self.model.format_message(role="system", content=system),
            self.model.format_message(role="user", content=instance),
        ]

    def _serialize_step(self, step: dict, window_index: int) -> dict:
        step_messages = step["messages"]
        action_message = step_messages[0]
        commands = [self._trim_text(action.get("command", "")) for action in action_message.get("extra", {}).get("actions", [])]
        observations = [self._serialize_observation(message) for message in step_messages[1:]]
        step_payload: dict[str, Any] = {"id": f"step_{window_index}"}
        thought = self._trim_text(action_message.get("content", ""))
        if thought:
            step_payload["thought"] = thought
        step_payload["commands"] = commands
        if len(observations) == 1:
            step_payload["observation"] = observations[0]
        else:
            step_payload["observations"] = observations
        return step_payload

    def _serialize_observation(self, message: dict) -> dict:
        extra = message.get("extra", {})
        return {
            "returncode": extra.get("returncode"),
            "output": self._trim_text(extra.get("raw_output", "")),
            "exception_info": self._trim_text(extra.get("exception_info", "")),
        }

    def _extract_goal_action(self, response: dict) -> dict:
        actions = response.get("extra", {}).get("actions", [])
        if len(actions) != 1:
            raise ValueError(f"Goal maintainer expected exactly one action, got {len(actions)}.")
        action = actions[0]
        if action.get("tool") != "maintain_goal":
            raise ValueError(f"Goal maintainer expected `maintain_goal`, got {action.get('tool')!r}.")
        return action

    def _apply_action(self, messages: list[dict], window: list[dict], action: dict) -> dict[str, Any]:
        operation = action.get("operation")
        if operation == "noop":
            return {
                "removed_steps": 0,
                "removed_messages": 0,
                "redirected": False,
                "goal": "",
                "recovery_action": "",
                "recovery_thought": "",
                "rationale": action.get("rationale", ""),
                "insert_at": None,
                "delete_step_ids": [],
                "restore_eligible": False,
            }
        if operation != "redirect":
            raise ValueError(f"Unsupported goal-maintainer operation: {operation!r}.")

        goal = action.get("goal", "")
        recovery_action = action.get("recovery_action", "")
        recovery_thought = action.get("recovery_thought", "")
        rationale = action.get("rationale", "")
        delete_step_ids = action.get("delete_step_ids", [])
        if not recovery_action.strip():
            raise ValueError("Goal maintainer redirects must include a non-empty recovery_action to guide the next steps.")
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in recovery_action:
            raise ValueError("Goal maintainer recovery commands must not submit the task.")

        if goal not in self.config.goals:
            raise ValueError(
                f"Goal maintainer returned invalid goal: {goal!r}. "
                f"`goal` must exactly match one of: {self.config.goals!r}."
            )

        step_by_id = {f"step_{index}": step for index, step in enumerate(window)}
        if any(step_id not in step_by_id for step_id in delete_step_ids):
            raise ValueError(f"Invalid delete_step_ids for goal-maintainer window: {delete_step_ids!r}.")
        if delete_step_ids:
            delete_indices = sorted(int(step_id.removeprefix("step_")) for step_id in delete_step_ids)
            expected_suffix = list(range(delete_indices[0], len(window)))
            if delete_indices != expected_suffix:
                raise ValueError(
                    "Goal maintainer may only delete a contiguous suffix of the current window."
                )

        insert_at = len(messages)
        remove_indices = set()
        for step_id in delete_step_ids:
            step = step_by_id[step_id]
            insert_at = min(insert_at, step["start"])
            remove_indices.update(range(step["start"], step["end"]))

        kept_messages = [message for index, message in enumerate(messages) if index not in remove_indices]
        removed_messages = len(messages) - len(kept_messages)
        if self.edit_trajectory:
            messages[:] = kept_messages
        return {
            "removed_steps": len(delete_step_ids),
            "removed_messages": removed_messages,
            "redirected": True,
            "goal": goal,
            "recovery_action": recovery_action,
            "recovery_thought": recovery_thought,
            "rationale": rationale,
            "insert_at": insert_at if delete_step_ids else len(messages),
            # Validated above as a contiguous suffix, so any deletion is restorable.
            "delete_step_ids": delete_step_ids,
            "restore_eligible": bool(delete_step_ids),
        }

    def _trim_text(self, text: object) -> str:
        text_str = str(text or "")
        limit = self.config.max_message_chars
        if len(text_str) <= limit:
            return text_str
        head = limit // 2
        tail = limit - head
        elided = len(text_str) - limit
        return f"{text_str[:head]}\n...[{elided} characters elided]...\n{text_str[-tail:]}"

    def _format_retry_feedback(self, error_text: str) -> dict:
        return self.model.format_message(
            role="user",
            content=render_template(self.config.retry_feedback_template, error=error_text, **TOOL_NAMES),
        )

    def _format_retry_tool_messages(self, response: dict, error_text: str) -> list[dict]:
        tool_messages = []
        tool_calls = response.get("tool_calls") or []
        tool_call_ids = [
            tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
            for tool_call in tool_calls
        ]
        if not tool_call_ids:
            tool_call_ids = [action.get("tool_call_id") for action in response.get("extra", {}).get("actions", [])]
        for tool_call_id in tool_call_ids:
            if not tool_call_id:
                continue
            tool_messages.append(
                self.model.format_message(
                    role="tool",
                    tool_call_id=tool_call_id,
                    content=render_template(self.config.retry_tool_template, error=error_text, **TOOL_NAMES),
                )
            )
        return tool_messages

    def _to_outcome(self, result: dict) -> SubAgentOutcome:
        return SubAgentOutcome(
            removed_steps=result["removed_steps"],
            removed_messages=result["removed_messages"],
            model_cost=result["model_cost"],
            model_called=result["model_called"],
            error=result["error"],
            rationale=result["rationale"],
            recovery_action=result["recovery_action"] if result["redirected"] else "",
            recovery_thought=result["recovery_thought"] if result["redirected"] else "",
            state_restore_action=result["state_restore_command"] if result["redirected"] else "",
            insert_at=result["insert_at"],
            trace=result.get("trace", {}),
            extra={"redirected": result["redirected"], "goal": result["goal"]},
        )
