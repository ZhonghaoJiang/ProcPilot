"""Restore phase shared by step-deleting subagents.

After a subagent deletes a contiguous suffix of steps, the same conversation continues with the tools below
to decide whether the repository must be restored. The host runs the command silently before any recovery.
"""

import copy
import json

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError
from minisweagent.prompts import bind_format_error_template, load_prompts, render_template

STATE_RESTORE_TOOL_NAME = "restore_state"
STATE_RESTORE_COMMAND_FIELD = "command"
NO_STATE_RESTORE_TOOL_NAME = "no_restore_needed"

PROMPTS = load_prompts("state_restore")
TOOL_NAMES = {"restore_state_tool": STATE_RESTORE_TOOL_NAME, "no_restore_tool": NO_STATE_RESTORE_TOOL_NAME}

# Tool bundle that subagent models switch to for the restore phase.
STATE_RESTORE_PHASE_BUNDLE_NAME = "state_restore_phase"

STATE_RESTORE_PHASE_TOOL_GROUP = "state_restore_phase"

STATE_RESTORE_TOOL = {
    "type": "function",
    "function": {
        "name": STATE_RESTORE_TOOL_NAME,
        "description": (
            "Restore the repository to match the trajectory after steps were deleted. Use it only "
            "when the deleted steps changed repository files and one silent bash command is needed "
            "to undo exactly those changes before recovery."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                STATE_RESTORE_COMMAND_FIELD: {
                    "type": "string",
                    "description": (
                        "One bash command that undoes exactly the repository changes made by the "
                        "deleted steps. It runs silently before any visible recovery command."
                    ),
                },
            },
            "required": [STATE_RESTORE_COMMAND_FIELD],
        },
    },
}

NO_STATE_RESTORE_TOOL = {
    "type": "function",
    "function": {
        "name": NO_STATE_RESTORE_TOOL_NAME,
        "description": (
            "Declare that no repository restoration is needed because the deleted steps only read "
            "or searched the repository and changed no files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why no restoration is needed.",
                },
            },
            "required": [],
        },
    },
}

STATE_RESTORE_PHASE_FORMAT_ERROR_TEMPLATE = bind_format_error_template(PROMPTS["format_error_template"], **TOOL_NAMES)

# Answers the decision tool call, as strict chat templates require.
STATE_RESTORE_PHASE_ACK = PROMPTS["ack"]

STATE_RESTORE_PHASE_PROMPT_TEMPLATE = PROMPTS["prompt_template"]


def parse_state_restore_tool_args(args: dict) -> str:
    """Validate ``restore_state`` arguments; raises ValueError with a plain message."""
    if not isinstance(args, dict):
        raise ValueError(f"`{STATE_RESTORE_TOOL_NAME}` arguments must be an object.")
    command = args.get(STATE_RESTORE_COMMAND_FIELD) or ""
    if not isinstance(command, str):
        raise ValueError(f"`{STATE_RESTORE_COMMAND_FIELD}` must be a string for `{STATE_RESTORE_TOOL_NAME}`.")
    command = command.strip()
    if not command:
        raise ValueError(f"`{STATE_RESTORE_COMMAND_FIELD}` must be non-empty for `{STATE_RESTORE_TOOL_NAME}`.")
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command:
        raise ValueError(f"`{STATE_RESTORE_TOOL_NAME}` commands must not submit the task.")
    return command


def parse_state_restore_phase_actions(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Parse the single restore-phase tool call into an action with ``operation`` "restore" or "skip"."""
    if not tool_calls:
        raise _phase_format_error(
            "No tool calls found in the response. Call exactly one of "
            f"`{STATE_RESTORE_TOOL_NAME}` or `{NO_STATE_RESTORE_TOOL_NAME}`.",
            format_error_template=format_error_template,
        )
    if len(tool_calls) != 1:
        raise _phase_format_error(
            f"Expected exactly one restore-phase tool call, got {len(tool_calls)}.",
            format_error_template=format_error_template,
        )

    tool_call = tool_calls[0]
    name = tool_call.function.name
    args: dict = {}
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception as e:
        raise _phase_format_error(
            f"Error parsing tool call arguments: {e}.", format_error_template=format_error_template
        )

    if name == STATE_RESTORE_TOOL_NAME:
        try:
            command = parse_state_restore_tool_args(args)
        except ValueError as e:
            raise _phase_format_error(str(e), format_error_template=format_error_template) from e
        action = {"tool": STATE_RESTORE_PHASE_TOOL_GROUP, "operation": "restore", "command": command}
    elif name == NO_STATE_RESTORE_TOOL_NAME:
        action = {"tool": STATE_RESTORE_PHASE_TOOL_GROUP, "operation": "skip", "command": ""}
    else:
        raise _phase_format_error(
            f"Unknown tool '{name}'. Call exactly one of "
            f"`{STATE_RESTORE_TOOL_NAME}` or `{NO_STATE_RESTORE_TOOL_NAME}`.",
            format_error_template=format_error_template,
        )
    if tool_call.id:
        action["tool_call_id"] = tool_call.id
    return [action]


def register_state_restore_phase_bundle() -> None:
    """Register the restore-phase bundle; done lazily so importing this module does not import litellm."""
    from minisweagent.models.multi_tool_litellm_model import register_tool_bundle

    register_tool_bundle(
        STATE_RESTORE_PHASE_BUNDLE_NAME,
        tools=(STATE_RESTORE_TOOL, NO_STATE_RESTORE_TOOL),
        parser=parse_state_restore_phase_actions,
        format_error_template=STATE_RESTORE_PHASE_FORMAT_ERROR_TEMPLATE,
    )


def run_state_restore_phase(
    model,
    conversation: list[dict],
    phase_one_response: dict,
    *,
    deleted_step_ids: list[str],
    max_attempts: int = 3,
) -> dict:
    """Continue the decision conversation to decide whether the repository must be restored.

    Returns ``{"command", "model_cost", "model_called", "error", "trace"}``; ``command`` is empty when no restore
    is needed. On a non-empty ``error`` the caller must fail the intervention so the deletion is rolled back.
    """
    register_state_restore_phase_bundle()
    result = {
        "command": "",
        "model_cost": 0.0,
        "model_called": False,
        "error": "",
        "trace": {"messages": [], "response": None, "action": None, "error": "", "attempts": []},
    }

    subagent_messages = copy.deepcopy(conversation)
    subagent_messages.append(copy.deepcopy(phase_one_response))
    subagent_messages.extend(_phase_two_prompt_messages(model, phase_one_response, deleted_step_ids))
    result["trace"]["messages"] = copy.deepcopy(subagent_messages)

    try:
        for attempt_idx in range(max_attempts):
            attempt_record = {"attempt": attempt_idx + 1, "messages": copy.deepcopy(subagent_messages)}
            response = None
            try:
                response = model.query(subagent_messages, tool_bundle=STATE_RESTORE_PHASE_BUNDLE_NAME)
                result["model_called"] = True
                result["model_cost"] += response.get("extra", {}).get("cost", 0.0)
                attempt_record["response"] = copy.deepcopy(response)
                action = _extract_phase_action(response)
                attempt_record["action"] = copy.deepcopy(action)
                result["command"] = action.get("command", "")
                result["trace"]["response"] = copy.deepcopy(response)
                result["trace"]["action"] = copy.deepcopy(action)
                result["trace"]["attempts"].append(attempt_record)
                break
            except FormatError as e:
                attempt_record["error"] = str(e)
                result["trace"]["attempts"].append(attempt_record)
                if attempt_idx + 1 >= max_attempts:
                    raise
                subagent_messages.extend(copy.deepcopy(e.messages))
            except ValueError as e:
                attempt_record["error"] = str(e)
                result["trace"]["attempts"].append(attempt_record)
                if attempt_idx + 1 >= max_attempts:
                    raise
                if response is not None:
                    subagent_messages.append(copy.deepcopy(response))
                    retry_messages = _phase_two_retry_tool_messages(model, response, str(e))
                    if retry_messages:
                        subagent_messages.extend(retry_messages)
                    else:
                        subagent_messages.append(_phase_two_retry_feedback(model, str(e)))
                else:
                    subagent_messages.append(_phase_two_retry_feedback(model, str(e)))
    except Exception as e:
        result["error"] = str(e)
        result["trace"]["error"] = str(e)
    return result


def _render_phase_prompt(deleted_step_ids: list[str]) -> str:
    deleted_steps = ", ".join(deleted_step_ids) if deleted_step_ids else "the deleted steps"
    return render_template(STATE_RESTORE_PHASE_PROMPT_TEMPLATE, deleted_steps=deleted_steps, **TOOL_NAMES)


def _extract_phase_action(response: dict) -> dict:
    actions = response.get("extra", {}).get("actions", [])
    if len(actions) != 1:
        raise ValueError(f"State-restore phase expected exactly one action, got {len(actions)}.")
    action = actions[0]
    if action.get("tool") != STATE_RESTORE_PHASE_TOOL_GROUP:
        raise ValueError(f"State-restore phase expected `{STATE_RESTORE_PHASE_TOOL_GROUP}`, got {action.get('tool')!r}.")
    return action


def _response_tool_call_ids(response: dict) -> list[str]:
    tool_calls = response.get("tool_calls") or []
    ids = [
        tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
        for tool_call in tool_calls
    ]
    if not any(ids):
        ids = [action.get("tool_call_id") for action in response.get("extra", {}).get("actions", [])]
    return [tool_call_id for tool_call_id in ids if tool_call_id]


def _phase_two_prompt_messages(model, response: dict, deleted_step_ids: list[str]) -> list[dict]:
    """Build the messages that carry the restore prompt.

    The prompt goes into the last ``tool`` result because strict chat templates reject ``user`` after ``tool``.
    With no tool call to answer, it is sent as a ``user`` message.
    """
    phase_prompt = _render_phase_prompt(deleted_step_ids)
    tool_call_ids = _response_tool_call_ids(response)
    if not tool_call_ids:
        return [model.format_message(role="user", content=phase_prompt)]
    messages = []
    for index, tool_call_id in enumerate(tool_call_ids):
        is_last = index == len(tool_call_ids) - 1
        content = f"{STATE_RESTORE_PHASE_ACK}\n\n{phase_prompt}" if is_last else STATE_RESTORE_PHASE_ACK
        messages.append(model.format_message(role="tool", tool_call_id=tool_call_id, content=content))
    return messages


def _phase_two_retry_tool_messages(model, response: dict, error_text: str) -> list[dict]:
    return [
        model.format_message(
            role="tool",
            tool_call_id=tool_call_id,
            content=render_template(PROMPTS["retry_tool_template"], error=error_text, **TOOL_NAMES),
        )
        for tool_call_id in _response_tool_call_ids(response)
    ]


def _phase_two_retry_feedback(model, error_text: str) -> dict:
    return model.format_message(
        role="user",
        content=render_template(PROMPTS["retry_feedback_template"], error=error_text, **TOOL_NAMES),
    )


def _phase_format_error(error_text: str, *, format_error_template: str) -> FormatError:
    content = Template(format_error_template, undefined=StrictUndefined).render(error=error_text, actions=[])
    return FormatError({"role": "user", "content": content, "extra": {"interrupt_type": "FormatError"}})


__all__ = [
    "STATE_RESTORE_COMMAND_FIELD",
    "STATE_RESTORE_TOOL",
    "STATE_RESTORE_TOOL_NAME",
    "NO_STATE_RESTORE_TOOL",
    "NO_STATE_RESTORE_TOOL_NAME",
    "STATE_RESTORE_PHASE_BUNDLE_NAME",
    "STATE_RESTORE_PHASE_TOOL_GROUP",
    "STATE_RESTORE_PHASE_FORMAT_ERROR_TEMPLATE",
    "parse_state_restore_tool_args",
    "parse_state_restore_phase_actions",
    "register_state_restore_phase_bundle",
    "run_state_restore_phase",
]
