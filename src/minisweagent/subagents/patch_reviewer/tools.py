"""Tool schema and parsers for patch-reviewer actions."""

import json

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError

PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME = "accept_patch"
PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME = "reject_patch"

PATCH_REVIEWER_ACCEPT_TOOL = {
    "type": "function",
    "function": {
        "name": PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME,
        "description": "Use this when the attempted final submission is a valid patch and should be accepted.",
        "parameters": {
            "type": "object",
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why the submission should be accepted.",
                },
            },
            "required": ["rationale"],
        },
    },
}

PATCH_REVIEWER_REJECT_TOOL = {
    "type": "function",
    "function": {
        "name": PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME,
        "description": (
            "Use this when the attempted final submission should be rejected. "
            "Optionally delete an off-track suffix from the recent window. "
            "If any step is deleted, provide one recovery bash command."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delete_step_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Window-local step ids to delete if the latest suffix should be rolled back.",
                },
                "recovery_action": {
                    "type": "string",
                    "description": (
                        "Optional: a single bash command that helps the main agent produce a valid patch "
                        "submission. Required when delete_step_ids is non-empty; may be empty only when "
                        "rejecting without deleting steps."
                    ),
                },
                "recovery_thought": {
                    "type": "string",
                    "description": (
                        "First-person reasoning for `recovery_action`, in the main agent's own voice, used as the "
                        "THOUGHT of the injected step. Required when `recovery_action` is non-empty."
                    ),
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why the submission should be rejected.",
                },
            },
            "required": ["delete_step_ids", "recovery_action", "recovery_thought", "rationale"],
        },
    },
}


def parse_patch_reviewer_toolcall_actions(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Parse the single decision tool call (accept / reject)."""
    if not tool_calls:
        raise _format_error(
            "No tool calls found in the response. Every patch-reviewer response must call exactly one of "
            f"`{PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME}` or `{PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}`.",
            format_error_template=format_error_template,
        )
    if len(tool_calls) != 1:
        raise _format_error(
            f"Expected exactly one patch-reviewer tool call, got {len(tool_calls)}.",
            format_error_template=format_error_template,
        )

    tool_call = tool_calls[0]
    error_msg = ""
    args = {}
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception as e:
        error_msg = f"Error parsing tool call arguments: {e}."
    if tool_call.function.name not in {PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME, PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}:
        error_msg += f" Unknown tool '{tool_call.function.name}'."
    if error_msg:
        raise _format_error(error_msg.strip(), format_error_template=format_error_template)
    return [
        _normalize_action(
            args,
            tool_name=tool_call.function.name,
            tool_call_id=tool_call.id,
            format_error_template=format_error_template,
        )
    ]


def _normalize_action(args: dict, *, tool_name: str, tool_call_id: str | None, format_error_template: str) -> dict:
    if tool_name == PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME:
        rationale = args.get("rationale", "")
        if not isinstance(rationale, str):
            raise _format_error(
                f"`rationale` must be a string for `{PATCH_REVIEWER_ACCEPT_PATCH_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        action = {
            "tool": "patch_reviewer",
            "operation": "accept",
            "delete_step_ids": [],
            "recovery_action": "",
            "rationale": rationale.strip(),
        }
    else:
        delete_step_ids = args.get("delete_step_ids", [])
        recovery_action = args.get("recovery_action", "")
        recovery_thought = args.get("recovery_thought", "")
        rationale = args.get("rationale", "")
        if not isinstance(delete_step_ids, list) or not all(isinstance(step_id, str) and step_id for step_id in delete_step_ids):
            raise _format_error(
                f"`delete_step_ids` must be a list of non-empty strings for `{PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        if not isinstance(recovery_action, str) or not isinstance(recovery_thought, str) or not isinstance(rationale, str):
            raise _format_error(
                f"`recovery_action`, `recovery_thought`, and `rationale` must be strings for "
                f"`{PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        if delete_step_ids and not recovery_action.strip():
            raise _format_error(
                f"`recovery_action` must be non-empty for `{PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}` "
                "when `delete_step_ids` is non-empty; deleting steps must also inject a recovery command.",
                format_error_template=format_error_template,
            )
        if recovery_action.strip() and not recovery_thought.strip():
            raise _format_error(
                f"`recovery_thought` must be non-empty for `{PATCH_REVIEWER_REJECT_PATCH_TOOL_NAME}` whenever "
                "`recovery_action` is provided; the injected recovery step needs a first-person THOUGHT in the "
                "main agent's voice.",
                format_error_template=format_error_template,
            )
        action = {
            "tool": "patch_reviewer",
            "operation": "reject",
            "delete_step_ids": sorted(set(delete_step_ids)),
            "recovery_action": recovery_action.strip(),
            "recovery_thought": recovery_thought.strip(),
            "rationale": rationale.strip(),
        }
    if tool_call_id:
        action["tool_call_id"] = tool_call_id
    return action


def _format_error(error_text: str, *, format_error_template: str) -> FormatError:
    content = Template(format_error_template, undefined=StrictUndefined).render(error=error_text, actions=[])
    return FormatError({"role": "user", "content": content, "extra": {"interrupt_type": "FormatError"}})
