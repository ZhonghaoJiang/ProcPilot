"""``query(tool_bundle=...)`` swaps the active bundle for one call only, even if the call raises."""

from types import SimpleNamespace

import pytest

from minisweagent.exceptions import FormatError
from minisweagent.models.multi_tool_litellm_model import MultiToolLitellmModel, register_tool_bundle


def _tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def _parser_for(label: str):
    def parser(tool_calls, *, format_error_template):
        return [{"tool": label, "name": tool_calls[0].function.name}]

    return parser


def _raising_parser(tool_calls, *, format_error_template):
    raise FormatError({"role": "user", "content": "bad call", "extra": {"interrupt_type": "FormatError"}})


register_tool_bundle("swap_primary", tools=(_tool("primary_tool"),), parser=_parser_for("PRIMARY"), format_error_template="primary: {{error}}", replace=True)
register_tool_bundle("swap_secondary", tools=(_tool("secondary_tool"),), parser=_parser_for("SECONDARY"), format_error_template="secondary: {{error}}", replace=True)
register_tool_bundle("swap_raises", tools=(_tool("raises_tool"),), parser=_raising_parser, format_error_template="raises: {{error}}", replace=True)


class _StubMultiTool(MultiToolLitellmModel):
    """A MultiToolLitellmModel whose network call is replaced by a canned response."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sent_tool_names: list[tuple[str, ...]] = []

    def _query(self, messages, **kwargs):
        active = tuple(tool["function"]["name"] for tool in self._bundle_spec.tools)
        self.sent_tool_names.append(active)
        message = SimpleNamespace(
            tool_calls=[SimpleNamespace(id="call_1", function=SimpleNamespace(name=active[0], arguments="{}"))],
        )
        message.model_dump = lambda: {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": active[0], "arguments": "{}"}}],
        }
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        response.model_dump = lambda: {"choices": []}
        return response

    def _calculate_cost(self, response):
        return {"cost": 0.0}


def _make_model() -> _StubMultiTool:
    return _StubMultiTool(model_name="stub/model", tool_bundle="swap_primary")


def test_query_without_override_uses_primary_bundle():
    model = _make_model()

    message = model.query([{"role": "user", "content": "hi"}])

    assert message["extra"]["actions"] == [{"tool": "PRIMARY", "name": "primary_tool"}]
    assert model.sent_tool_names[-1] == ("primary_tool",)


def test_query_override_uses_secondary_bundle_and_restores_primary():
    model = _make_model()
    primary_spec = model._bundle_spec
    primary_template = model.config.format_error_template

    message = model.query([{"role": "user", "content": "hi"}], tool_bundle="swap_secondary")

    assert message["extra"]["actions"] == [{"tool": "SECONDARY", "name": "secondary_tool"}]
    assert model.sent_tool_names[-1] == ("secondary_tool",)
    assert model._bundle_spec is primary_spec
    assert model.config.format_error_template == primary_template


def test_query_restores_primary_bundle_after_override_raises():
    model = _make_model()
    primary_spec = model._bundle_spec
    primary_template = model.config.format_error_template

    with pytest.raises(FormatError):
        model.query([{"role": "user", "content": "hi"}], tool_bundle="swap_raises")

    assert model._bundle_spec is primary_spec
    assert model.config.format_error_template == primary_template
    message = model.query([{"role": "user", "content": "hi"}])
    assert message["extra"]["actions"] == [{"tool": "PRIMARY", "name": "primary_tool"}]


def test_query_with_matching_bundle_name_is_a_noop_swap():
    model = _make_model()
    primary_spec = model._bundle_spec

    message = model.query([{"role": "user", "content": "hi"}], tool_bundle="swap_primary")

    assert message["extra"]["actions"] == [{"tool": "PRIMARY", "name": "primary_tool"}]
    assert model._bundle_spec is primary_spec
