"""Parse actions & format observations without toolcalls.
This was the method used for mini-swe-agent v1.0 and the original SWE-agent.
As of mini-swe-agent v2.0, we strongly recommend to use toolcalls instead.
"""

import re
import time

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError
from minisweagent.models.utils.openai_multimodal import expand_multimodal_content


def parse_regex_actions(content: str, *, action_regex: str, format_error_template: str) -> list[dict]:
    """Parse actions from text content using regex. Raises FormatError if not exactly one action."""
    actions = [a.strip() for a in re.findall(action_regex, content, re.DOTALL)]
    if len(actions) != 1:
        error_msg = f"Expected exactly 1 action, found {len(actions)}."
        raise FormatError(
            {
                "role": "user",
                "content": Template(format_error_template, undefined=StrictUndefined).render(
                    actions=actions, error=error_msg
                ),
                "extra": {
                    "interrupt_type": "FormatError",
                    "n_actions": len(actions),
                    "model_response": content,
                },
            }
        )
    return [{"command": action} for action in actions]


def format_observation_messages(
    outputs: list[dict],
    *,
    observation_template: str,
    template_vars: dict | None = None,
    multimodal_regex: str = "",
) -> list[dict]:
    """Format execution outputs into user observation messages."""
    results = []
    for output in outputs:
        content = Template(observation_template, undefined=StrictUndefined).render(
            output=output, **(template_vars or {})
        )
        msg: dict = {
            "role": "user",
            "content": content,
            "extra": {
                "raw_output": output.get("output", ""),
                "returncode": output.get("returncode"),
                "timestamp": time.time(),
                "exception_info": output.get("exception_info"),
                **output.get("extra", {}),
            },
        }
        if multimodal_regex:
            msg = expand_multimodal_content(msg, pattern=multimodal_regex)
        results.append(msg)
    return results


def render_action_text(command: str, *, action_regex: str) -> str:
    """Wrap ``command`` in the literal text that ``action_regex`` parses back to it.

    Falls back to a fenced block when the pattern cannot be inverted.
    """
    prefix, suffix = _split_capture_group(action_regex)
    if prefix is None:
        return f"```mswea_bash_command\n{command}\n```"
    return f"{_regex_fragment_to_literal(prefix)}{command}{_regex_fragment_to_literal(suffix)}"


def _split_capture_group(pattern: str) -> tuple[str | None, str | None]:
    """Split ``pattern`` around its first top-level capturing group into (prefix, suffix)."""
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        if char == "(" and pattern[index : index + 2] != "(?":
            depth = 1
            cursor = index + 1
            while cursor < len(pattern) and depth:
                cursor_char = pattern[cursor]
                if cursor_char == "\\":
                    cursor += 2
                    continue
                if cursor_char == "(":
                    depth += 1
                elif cursor_char == ")":
                    depth -= 1
                cursor += 1
            return (pattern[:index], pattern[cursor:]) if depth == 0 else (None, None)
        index += 1
    return None, None


def _regex_fragment_to_literal(fragment: str) -> str:
    """Best-effort conversion of a simple regex fragment into representative literal text."""
    text = fragment.replace(r"\s*\n", "\n").replace(r"\n\s*", "\n")
    text = text.replace(r"\s*", "").replace(r"\s+", " ")
    for escaped, literal in ((r"\n", "\n"), (r"\t", "\t"), (r"\r", "\r")):
        text = text.replace(escaped, literal)
    return re.sub(r"\\(.)", r"\1", text)
