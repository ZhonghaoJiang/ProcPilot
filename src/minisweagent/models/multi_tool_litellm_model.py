"""Generic LiteLLM wrapper for registered bundles of structured tools."""

import copy
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import litellm

from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig

_DEFAULT_FORMAT_ERROR_TEMPLATE = LitellmModelConfig.model_fields["format_error_template"].default


@dataclass(frozen=True)
class ToolBundle:
    """A named set of tool schemas and the parser for their tool calls."""

    tools: tuple[dict[str, Any], ...]
    parser: Callable[..., list[dict]]
    format_error_template: str


TOOL_BUNDLE_REGISTRY: dict[str, ToolBundle] = {}
_TOOL_BUNDLE_REGISTRY_LOCK = threading.RLock()


def register_tool_bundle(
    name: str,
    *,
    tools: Sequence[dict[str, Any]],
    parser: Callable[..., list[dict]],
    format_error_template: str,
    replace: bool = False,
) -> ToolBundle:
    """Register a tool bundle; re-registering an identical bundle is a no-op."""
    name = name.strip()
    if not name:
        raise ValueError("Tool bundle name must be non-empty.")
    if not tools:
        raise ValueError(f"Tool bundle {name!r} must define at least one tool.")
    if not callable(parser):
        raise TypeError(f"Tool bundle {name!r} parser must be callable.")
    if not isinstance(format_error_template, str) or not format_error_template:
        raise ValueError(f"Tool bundle {name!r} format_error_template must be a non-empty string.")

    bundle = ToolBundle(
        tools=tuple(copy.deepcopy(list(tools))),
        parser=parser,
        format_error_template=format_error_template,
    )
    with _TOOL_BUNDLE_REGISTRY_LOCK:
        existing = TOOL_BUNDLE_REGISTRY.get(name)
        if existing == bundle:
            return existing
        if existing is not None and not replace:
            raise ValueError(f"Tool bundle {name!r} is already registered.")
        TOOL_BUNDLE_REGISTRY[name] = bundle
        return bundle


def get_tool_bundle(name: str) -> ToolBundle:
    """Return an isolated copy of a registered tool bundle."""
    with _TOOL_BUNDLE_REGISTRY_LOCK:
        try:
            bundle = TOOL_BUNDLE_REGISTRY[name]
        except KeyError as e:
            supported = ", ".join(sorted(TOOL_BUNDLE_REGISTRY)) or "<none>"
            raise ValueError(f"Unknown multi-tool bundle: {name!r}. Supported: {supported}") from e
        return ToolBundle(
            tools=tuple(copy.deepcopy(bundle.tools)),
            parser=bundle.parser,
            format_error_template=bundle.format_error_template,
        )


class MultiToolLitellmModelConfig(LitellmModelConfig):
    tool_bundle: str
    """Registered tool bundle name to expose to the model."""


class MultiToolLitellmModel(LitellmModel):
    def __init__(self, *, config_class: Callable = MultiToolLitellmModelConfig, **kwargs):
        super().__init__(config_class=config_class, **kwargs)
        self._bundle_spec = get_tool_bundle(self.config.tool_bundle)
        if self.config.format_error_template == _DEFAULT_FORMAT_ERROR_TEMPLATE:
            self.config.format_error_template = self._bundle_spec.format_error_template

    def query(self, messages: list[dict[str, str]], *, tool_bundle: str | None = None, **kwargs) -> dict:
        """Query the model, optionally using another registered tool bundle for this call only."""
        if tool_bundle is None or tool_bundle == self.config.tool_bundle:
            return super().query(messages, **kwargs)
        requested = get_tool_bundle(tool_bundle)
        previous_spec = self._bundle_spec
        previous_template = self.config.format_error_template
        self._bundle_spec = requested
        self.config.format_error_template = requested.format_error_template
        try:
            return super().query(messages, **kwargs)
        finally:
            self._bundle_spec = previous_spec
            self.config.format_error_template = previous_template

    def _query(self, messages: list[dict[str, str]], **kwargs):
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=list(copy.deepcopy(self._bundle_spec.tools)),
                **kwargs,
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e

    def _build_request_kwargs(self, messages: list[dict], kwargs: dict) -> dict:
        request_kwargs = dict(self.config.model_kwargs | kwargs)
        if not messages or messages[-1].get("role") != "assistant":
            # DeepSeek reasoner models reject tool_choice="required" when thinking is enabled, which litellm
            # may do after this point, so use "auto" for all DeepSeek models.
            model_name = self.config.model_name.lower()
            default_tool_choice = "auto" if "deepseek" in model_name else "required"
            request_kwargs.setdefault("tool_choice", default_tool_choice)
        return request_kwargs

    def _parse_actions(self, response) -> list[dict]:
        tool_calls = response.choices[0].message.tool_calls or []
        return self._bundle_spec.parser(tool_calls, format_error_template=self.config.format_error_template)


__all__ = [
    "MultiToolLitellmModel",
    "MultiToolLitellmModelConfig",
    "TOOL_BUNDLE_REGISTRY",
    "ToolBundle",
    "get_tool_bundle",
    "register_tool_bundle",
]
