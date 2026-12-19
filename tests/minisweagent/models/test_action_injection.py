"""Injected recovery actions must match each main model's native action format."""

from types import SimpleNamespace

from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from minisweagent.models.utils.actions_text import parse_regex_actions, render_action_text
from minisweagent.models.utils.actions_toolcall import parse_toolcall_actions

FENCED_REGEX = r"```mswea_bash_command\s*\n(.*?)\n```"
XML_REGEX = r"<mswea_bash_command>(.*?)</mswea_bash_command>"


def _toolcall_namespace(tool_call: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=tool_call["id"],
        function=SimpleNamespace(name=tool_call["function"]["name"], arguments=tool_call["function"]["arguments"]),
    )


def test_render_action_text_round_trips_fenced():
    content = render_action_text("echo hi && ls", action_regex=FENCED_REGEX)
    assert parse_regex_actions(content, action_regex=FENCED_REGEX, format_error_template="{{error}}") == [
        {"command": "echo hi && ls"}
    ]


def test_render_action_text_round_trips_xml_tag():
    content = render_action_text("pytest -q", action_regex=XML_REGEX)
    assert "<mswea_bash_command>pytest -q</mswea_bash_command>" in content
    assert parse_regex_actions(content, action_regex=XML_REGEX, format_error_template="{{error}}") == [
        {"command": "pytest -q"}
    ]


def test_toolcall_model_injects_native_tool_call():
    model = LitellmModel(model_name="openai/gpt-test")
    message = model.format_action_message("echo hi", thought="re-run the reproduction")

    assert message["role"] == "assistant"
    assert message["content"] == "re-run the reproduction"
    tool_calls = message["tool_calls"]
    assert len(tool_calls) == 1
    # The model's own parser accepts the injected call.
    parsed = parse_toolcall_actions([_toolcall_namespace(tool_calls[0])], format_error_template="{{error}}")
    assert parsed[0]["command"] == "echo hi"
    action = message["extra"]["actions"][0]
    assert action["command"] == "echo hi"
    assert action["tool_call_id"] == tool_calls[0]["id"]
    # The observation is a tool result keyed by the same id.
    obs = model.format_observation_messages(message, [{"output": "ok", "returncode": 0, "exception_info": ""}])
    assert obs[0]["role"] == "tool"
    assert obs[0]["tool_call_id"] == tool_calls[0]["id"]


def test_textbased_model_injects_native_tag_and_user_observation():
    model = LitellmTextbasedModel(model_name="openai/qwen-test", action_regex=XML_REGEX)
    message = model.format_action_message("ls -la", thought="inspect the tree")

    assert message["role"] == "assistant"
    assert message["content"].startswith("inspect the tree")
    assert "<mswea_bash_command>ls -la</mswea_bash_command>" in message["content"]
    assert message["extra"]["actions"] == [{"command": "ls -la"}]
    # The model's own regex recovers the command.
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=message["content"]))])
    assert model._parse_actions(response) == [{"command": "ls -la"}]
    obs = model.format_observation_messages(message, [{"output": "ok", "returncode": 0, "exception_info": ""}])
    assert obs[0]["role"] == "user"


def test_textbased_model_defaults_to_fenced_action():
    model = LitellmTextbasedModel(model_name="openai/qwen-test")  # default fenced action_regex
    message = model.format_action_message("echo done")
    assert "```mswea_bash_command\necho done\n```" in message["content"]
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=message["content"]))])
    assert model._parse_actions(response) == [{"command": "echo done"}]
