"""Tool schema and parsers for goal-maintaining actions."""

import json

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError

GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME = "stay_on_track"
GOAL_MAINTAINER_REDIRECT_TOOL_NAME = "redirect_back"

MAINTAIN_GOAL_NOOP_TOOL = {
    "type": "function",
    "function": {
        "name": GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME,
        "description": "Use this when the recent trajectory is still aligned and no intervention is needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why the recent trajectory is still on track.",
                },
            },
            "required": ["rationale"],
        },
    },
}

MAINTAIN_GOAL_REDIRECT_TOOL = {
    "type": "function",
    "function": {
        "name": GOAL_MAINTAINER_REDIRECT_TOOL_NAME,
        "description": (
            "Use this when the latest suffix of the trajectory has drifted off track. "
            "Delete the off-track suffix and provide one corrective bash action."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delete_step_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Window-local step ids to delete because they are off track.",
                },
                "goal": {
                    "type": "string",
                    "description": "The goal to return to. Must match one allowed goal exactly.",
                },
                "recovery_action": {
                    "type": "string",
                    "description": "A single bash command that pulls the main agent back toward the selected goal.",
                },
                "recovery_thought": {
                    "type": "string",
                    "description": (
                        "First-person reasoning for `recovery_action`, in the main agent's own voice, used as the "
                        "THOUGHT of the injected step."
                    ),
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief explanation of why the recent suffix is off track.",
                },
            },
            "required": ["delete_step_ids", "goal", "recovery_action", "recovery_thought", "rationale"],
        },
    },
}


def parse_goal_maintainer_toolcall_actions(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Parse the single decision tool call (stay_on_track / redirect_back)."""
    if not tool_calls:
        raise _format_error(
            "No tool calls found in the response. Every goal-maintainer response must call exactly one of "
            f"`{GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME}` or `{GOAL_MAINTAINER_REDIRECT_TOOL_NAME}`.",
            format_error_template=format_error_template,
        )
    if len(tool_calls) != 1:
        raise _format_error(
            f"Expected exactly one goal-maintainer tool call, got {len(tool_calls)}.",
            format_error_template=format_error_template,
        )

    tool_call = tool_calls[0]
    error_msg = ""
    args = {}
    try:
        args = json.loads(tool_call.function.arguments)
    except Exception as e:
        error_msg = f"Error parsing tool call arguments: {e}."
    if tool_call.function.name not in {GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME, GOAL_MAINTAINER_REDIRECT_TOOL_NAME}:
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
    if tool_name == GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME:
        rationale = args.get("rationale", "")
        if not isinstance(rationale, str):
            raise _format_error(
                f"`rationale` must be a string for `{GOAL_MAINTAINER_STAY_ON_TRACK_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        action = {
            "tool": "maintain_goal",
            "operation": "noop",
            "delete_step_ids": [],
            "goal": "",
            "recovery_action": "",
            "rationale": rationale.strip(),
        }
    else:
        delete_step_ids = args.get("delete_step_ids", [])
        goal = args.get("goal", "")
        recovery_action = args.get("recovery_action", "")
        recovery_thought = args.get("recovery_thought", "")
        rationale = args.get("rationale", "")
        if not isinstance(delete_step_ids, list) or not all(isinstance(step_id, str) and step_id for step_id in delete_step_ids):
            raise _format_error(
                f"`delete_step_ids` must be a list of non-empty strings for `{GOAL_MAINTAINER_REDIRECT_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        if (
            not isinstance(goal, str)
            or not isinstance(recovery_action, str)
            or not isinstance(recovery_thought, str)
            or not isinstance(rationale, str)
        ):
            raise _format_error(
                f"`goal`, `recovery_action`, `recovery_thought`, and `rationale` must all be strings for "
                f"`{GOAL_MAINTAINER_REDIRECT_TOOL_NAME}`.",
                format_error_template=format_error_template,
            )
        if not goal.strip() or not recovery_action.strip() or not recovery_thought.strip():
            raise _format_error(
                f"`goal`, `recovery_action`, and `recovery_thought` must be non-empty for "
                f"`{GOAL_MAINTAINER_REDIRECT_TOOL_NAME}`; every redirect must include one corrective bash command "
                "and a first-person THOUGHT (in the main agent's voice) that motivates it.",
                format_error_template=format_error_template,
            )
        action = {
            "tool": "maintain_goal",
            "operation": "redirect",
            "delete_step_ids": sorted(set(delete_step_ids)),
            "goal": goal.strip(),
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
