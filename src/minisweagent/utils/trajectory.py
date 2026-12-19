"""Helpers for extracting action/observation steps from agent trajectories."""


def is_action_message(message: dict) -> bool:
    """A completed step starts with a model message that contains parsed actions."""
    return bool(message.get("extra", {}).get("actions"))


def is_observation_message(message: dict) -> bool:
    """Observations are execution results attached after an action."""
    extra = message.get("extra", {})
    return "returncode" in extra or message.get("role") == "tool" or message.get("type") == "function_call_output"


def collect_completed_steps(messages: list[dict]) -> list[dict]:
    """Collect action + immediate observation spans from the full message history."""
    steps = []
    index = 0
    while index < len(messages):
        if not is_action_message(messages[index]):
            index += 1
            continue

        start = index
        end = index + 1
        while end < len(messages) and is_observation_message(messages[end]):
            end += 1

        if end - start > 1:
            steps.append({"start": start, "end": end, "messages": messages[start:end]})
        index = end
    return steps
