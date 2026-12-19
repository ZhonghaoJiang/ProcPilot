"""LLM-driven final submission guard for ProcPilotAgent."""

import copy
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from minisweagent.exceptions import FormatError
from minisweagent.prompts import bind_format_error_template, load_prompts, render_template
from minisweagent.subagents.base import LLMSubAgent, SubAgentHook, SubAgentOutcome, register_subagent
from minisweagent.subagents.patch_reviewer.tools import (
    PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME,
    PATCH_REVIEWER_ACCEPT_TOOL,
    PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME,
    PATCH_REVIEWER_REJECT_TOOL,
    parse_patch_reviewer_toolcall_actions,
)
from minisweagent.subagents.state_restore import run_state_restore_phase
from minisweagent.utils.trajectory import collect_completed_steps

logger = logging.getLogger("patch_reviewer")

PROMPTS = load_prompts("patch_reviewer")
TOOL_NAMES = {
    "accept_tool": PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME,
    "reject_tool": PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME,
}


class PatchReviewerConfig(BaseModel):
    last_k_steps: int = 5
    max_attempts: int = 3
    max_message_chars: int = 3000
    max_submission_chars: int = 4000
    system_template: str = PROMPTS["system_template"]
    instance_template: str = PROMPTS["instance_template"]
    retry_tool_template: str = PROMPTS["retry_tool_template"]
    retry_feedback_template: str = PROMPTS["retry_feedback_template"]
    model: dict[str, Any] = Field(default_factory=dict)


@register_subagent("patch_reviewer")
class PatchReviewerSubAgent(LLMSubAgent):
    """An LLM subagent that reviews the attempted final submission and can block it (on submit)."""

    config_class = PatchReviewerConfig
    default_tool_bundle = "patch_reviewer"
    tool_bundle_tools = (PATCH_REVIEWER_ACCEPT_TOOL, PATCH_REVIEWER_REJECT_TOOL)
    tool_bundle_parser = parse_patch_reviewer_toolcall_actions
    tool_bundle_format_error_template = bind_format_error_template(PROMPTS["format_error_template"], **TOOL_NAMES)
    hooks = (SubAgentHook.SUBMIT,)

    def _run(
        self,
        messages: list[dict],
        *,
        submission: str | None = None,
        template_vars: dict | None = None,
    ) -> dict[str, Any]:
        submission = submission or ""
        result = {
            "removed_steps": 0,
            "removed_messages": 0,
            "model_cost": 0.0,
            "model_called": False,
            "accepted": False,
            "rejected": False,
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
        if self.model is None:
            return result

        steps = collect_completed_steps(messages)
        window = steps[-self.config.last_k_steps :] if self.config.last_k_steps > 0 else []
        review_messages = self._build_messages(window, submission=submission, template_vars=template_vars or {})
        result["trace"]["messages"] = copy.deepcopy(review_messages)
        subagent_messages = copy.deepcopy(review_messages)

        try:
            for attempt_idx in range(self.config.max_attempts):
                attempt_record = {"attempt": attempt_idx + 1, "messages": copy.deepcopy(subagent_messages)}
                response = None
                try:
                    response = self.model.query(subagent_messages)
                    result["model_called"] = True
                    result["model_cost"] += response.get("extra", {}).get("cost", 0.0)
                    attempt_record["response"] = copy.deepcopy(response)
                    action = self._extract_action(response)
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
                        retry_messages = self._format_retry_tool_messages(response, str(e))
                        if retry_messages:
                            subagent_messages.extend(retry_messages)
                        else:
                            subagent_messages.append(self._format_retry_feedback(str(e)))
            # Phase two: decide whether the deleted steps also require a repository restore.
            if result["rejected"] and result.get("restore_eligible") and self.edit_trajectory:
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
            logger.warning("Submit guard failed: %s", e, exc_info=True)
            result["error"] = str(e)
            result["trace"]["error"] = str(e)
        return result

    def _build_messages(self, window: list[dict], *, submission: str, template_vars: dict) -> list[dict]:
        steps_payload = [self._serialize_step(step, index) for index, step in enumerate(window)]
        payload_vars = {
            "steps": steps_payload,
            "steps_json": json.dumps(steps_payload, ensure_ascii=True, indent=2),
            "final_submission": self._trim_submission(submission),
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

    def _extract_action(self, response: dict) -> dict:
        actions = response.get("extra", {}).get("actions", [])
        if len(actions) != 1:
            raise ValueError(f"Submit guard expected exactly one action, got {len(actions)}.")
        action = actions[0]
        if action.get("tool") != "patch_reviewer":
            raise ValueError(f"Submit guard expected `patch_reviewer`, got {action.get('tool')!r}.")
        return action

    def _apply_action(self, messages: list[dict], window: list[dict], action: dict) -> dict[str, Any]:
        operation = action.get("operation")
        if operation == "accept":
            return {
                "removed_steps": 0,
                "removed_messages": 0,
                "accepted": True,
                "rejected": False,
                "recovery_action": "",
                "recovery_thought": "",
                "rationale": action.get("rationale", ""),
                "insert_at": None,
                "delete_step_ids": [],
                "restore_eligible": False,
            }
        if operation != "reject":
            raise ValueError(f"Unsupported patch-reviewer operation: {operation!r}.")

        recovery_action = action.get("recovery_action", "")
        recovery_thought = action.get("recovery_thought", "")
        rationale = action.get("rationale", "")
        delete_step_ids = action.get("delete_step_ids", [])
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in recovery_action:
            raise ValueError("Submit guard recovery commands must not submit the task.")
        if delete_step_ids and not recovery_action.strip():
            raise ValueError(
                "Submit guard rejects that delete steps must include a non-empty recovery_action "
                "to guide the next steps."
            )

        step_by_id = {f"step_{index}": step for index, step in enumerate(window)}
        if any(step_id not in step_by_id for step_id in delete_step_ids):
            raise ValueError(f"Invalid delete_step_ids for patch-reviewer window: {delete_step_ids!r}.")
        if delete_step_ids:
            delete_indices = sorted(int(step_id.removeprefix("step_")) for step_id in delete_step_ids)
            expected_suffix = list(range(delete_indices[0], len(window)))
            if delete_indices != expected_suffix:
                raise ValueError("Submit guard may only delete a contiguous suffix of the current window.")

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
            "accepted": False,
            "rejected": True,
            "recovery_action": recovery_action,
            "recovery_thought": recovery_thought,
            "rationale": rationale,
            "insert_at": insert_at if delete_step_ids else len(messages),
            # Validated above as a contiguous suffix, so any deletion is restorable.
            "delete_step_ids": delete_step_ids,
            "restore_eligible": bool(delete_step_ids),
        }

    def _trim_submission(self, submission: str) -> str:
        if len(submission) <= self.config.max_submission_chars:
            return submission
        return submission[: self.config.max_submission_chars] + "\n...[truncated]..."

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
            block_submission=result["rejected"],
            recovery_action=result["recovery_action"] if result["rejected"] else "",
            recovery_thought=result["recovery_thought"] if result["rejected"] else "",
            state_restore_action=result["state_restore_command"] if result["rejected"] else "",
            insert_at=result["insert_at"],
            trace=result.get("trace", {}),
            extra={"accepted": result["accepted"], "rejected": result["rejected"]},
        )
