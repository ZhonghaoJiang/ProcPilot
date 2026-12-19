"""Tool schema and parsers for trajectory-editing actions."""

import json

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError

TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME = "keep_steps"
TRAJ_REDUCER_DROP_STEPS_TOOL_NAME = "drop_steps"

EDIT_TRAJ_NOOP_TOOL = {
    "type": "function",
    "function": {
        "name": TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME,
        "description": "Use this when no trajectory compaction is needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why the trajectory should stay as-is.",
                },
            },
            "required": ["rationale"],
        },
    },
}

EDIT_TRAJ_DELETE_TOOL = {
    "type": "function",
    "function": {
        "name": TRAJ_REDUCER_DROP_STEPS_TOOL_NAME,
        "description": "Use this when older steps in the recent window are redundant and should be deleted.",
        "parameters": {
            "type": "object",
            "properties": {
                "delete_step_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Window-local step ids to delete because they are redundant.",
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of the compaction decision.",
                },
            },
            "required": ["delete_step_ids", "rationale"],
        },
    },
}

EDIT_TRAJ_NOOP_TOOL_RESPONSE_API = {
    "type": "function",
    "name": TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME,
    "description": EDIT_TRAJ_NOOP_TOOL["function"]["description"],
    "parameters": EDIT_TRAJ_NOOP_TOOL["function"]["parameters"],
}

EDIT_TRAJ_DELETE_TOOL_RESPONSE_API = {
    "type": "function",
    "name": TRAJ_REDUCER_DROP_STEPS_TOOL_NAME,
    "description": EDIT_TRAJ_DELETE_TOOL["function"]["description"],
    "parameters": EDIT_TRAJ_DELETE_TOOL["function"]["parameters"],
}


def parse_edit_traj_toolcall_actions(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Parse the single decision tool call (keep_steps / drop_steps) from chat-completions responses."""
    if not tool_calls:
        raise _format_error(
            "No tool calls found in the response. Every reducer response must call exactly one of "
            f"`{TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME}` or `{TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}`.",
            format_error_template=format_error_template,
        )
    if len(tool_calls) != 1:
        raise _format_error(
            f"Expected exactly one reducer tool call, got {len(tool_calls)}.",
            format_error_template=format_error_template,
        )

    tool_call = tool_calls[0]
    error_msg = ""
    args = {}
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception as e:
        error_msg = f"Error parsing tool call arguments: {e}."
    if tool_call.function.name not in {TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME, TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}:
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


def parse_edit_traj_toolcall_actions_response(output: list, *, format_error_template: str) -> list[dict]:
    """Parse the decision tool call (keep_steps / drop_steps) from Responses API output."""
    tool_calls = []
    for item in output:
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if item_type == "function_call":
            tool_calls.append(
                item.model_dump() if hasattr(item, "model_dump") else dict(item) if not isinstance(item, dict) else item
            )

    if not tool_calls:
        raise _format_error(
            "No tool calls found in the response. Every reducer response must call exactly one of "
            f"`{TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME}` or `{TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}`.",
            format_error_template=format_error_template,
            response_api=True,
        )
    if len(tool_calls) != 1:
        raise _format_error(
            f"Expected exactly one reducer tool call, got {len(tool_calls)}.",
            format_error_template=format_error_template,
            response_api=True,
        )

    tool_call = tool_calls[0]
    error_msg = ""
    args = {}
    try:
        args = json.loads(tool_call.get("arguments", "{}"))
    except Exception as e:
        error_msg = f"Error parsing tool call arguments: {e}."
    tool_name = tool_call.get("name")
    if tool_name not in {TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME, TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}:
        error_msg += f" Unknown tool '{tool_name}'."
    if error_msg:
        raise _format_error(error_msg.strip(), format_error_template=format_error_template, response_api=True)
    return [
        _normalize_action(
            args,
            tool_name=tool_name,
            tool_call_id=tool_call.get("call_id") or tool_call.get("id"),
            format_error_template=format_error_template,
            response_api=True,
        )
    ]


def _normalize_action(
    args: dict,
    *,
    tool_name: str,
    tool_call_id: str | None,
    format_error_template: str,
    response_api: bool = False,
) -> dict:
    if tool_name == TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME:
        rationale = args.get("rationale", "")
        if not isinstance(rationale, str):
            raise _format_error(
                f"`rationale` must be a string for `{TRAJ_REDUCER_KEEP_STEPS_TOOL_NAME}`.",
                format_error_template=format_error_template,
                response_api=response_api,
            )
        action = {
            "tool": "edit_traj",
            "operation": "noop",
            "delete_step_ids": [],
            "rationale": rationale.strip(),
        }
    else:
        delete_step_ids = args.get("delete_step_ids", [])
        rationale = args.get("rationale", "")
        if not isinstance(delete_step_ids, list) or not all(isinstance(i, str) and i for i in delete_step_ids):
            raise _format_error(
                f"`delete_step_ids` must be a list of non-empty strings for `{TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}`.",
                format_error_template=format_error_template,
                response_api=response_api,
            )
        if not isinstance(rationale, str):
            raise _format_error(
                f"`rationale` must be a string for `{TRAJ_REDUCER_DROP_STEPS_TOOL_NAME}`.",
                format_error_template=format_error_template,
                response_api=response_api,
            )
        action = {
            "tool": "edit_traj",
            "operation": "delete_steps",
            "delete_step_ids": sorted(set(delete_step_ids)),
            "rationale": rationale.strip(),
        }
    if tool_call_id:
        action["tool_call_id"] = tool_call_id
    return action


def _format_error(error_text: str, *, format_error_template: str, response_api: bool = False) -> FormatError:
    content = Template(format_error_template, undefined=StrictUndefined).render(error=error_text, actions=[])
    if response_api:
        return FormatError(
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": content}],
                "extra": {"interrupt_type": "FormatError"},
            }
        )
    return FormatError({"role": "user", "content": content, "extra": {"interrupt_type": "FormatError"}})
