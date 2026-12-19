"""Pluggable subagent framework for trajectory-aware main agents."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from minisweagent.models import get_model
from minisweagent.utils.serialize import recursive_merge


class SubAgentHook:
    """Hook points exposed by the main agent."""

    STEP = "step"
    """After a completed action/observation step has been appended."""
    SUBMIT = "submit"
    """When the main agent attempts to submit its final answer."""

    ALL = (STEP, SUBMIT)


@dataclass
class SubAgentContext:
    """State exposed to a subagent; ``messages`` is the live list and may be edited in place."""

    hook: str
    messages: list[dict]
    template_vars: dict
    n_calls: int
    cost: float
    submission: str | None = None


@dataclass
class SubAgentOutcome:
    """Result of one :meth:`SubAgent.observe` call; see ``docs/interfaces.md`` for every field.

    - ``error``: if non-empty, edits are rolled back and directives ignored; ``model_cost`` still counts.
    - ``insert_at``: index into the message list after ``observe`` returns; ``None`` appends.
    - ``state_restore_action``: runs silently before ``recovery_action``.
    - ``recovery_thought``: first-person, shown to the main agent; ``rationale`` is the third-person diagnosis.
    """

    removed_steps: int = 0
    removed_messages: int = 0
    model_cost: float = 0.0
    model_called: bool = False
    error: str = ""
    rationale: str = ""
    recovery_action: str = ""
    recovery_thought: str = ""
    state_restore_action: str = ""
    insert_at: int | None = None
    block_submission: bool = False
    trace: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        """Validate values before the host applies or aggregates this outcome."""
        for field_name in ("removed_steps", "removed_messages"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TypeError(f"SubAgentOutcome.{field_name} must be a non-negative integer.")
        if isinstance(self.model_cost, bool) or not isinstance(self.model_cost, int | float) or self.model_cost < 0:
            raise TypeError("SubAgentOutcome.model_cost must be a non-negative number.")
        for field_name in ("model_called", "block_submission"):
            if not isinstance(getattr(self, field_name), bool):
                raise TypeError(f"SubAgentOutcome.{field_name} must be a boolean.")
        for field_name in ("error", "rationale", "recovery_action", "recovery_thought", "state_restore_action"):
            if not isinstance(getattr(self, field_name), str):
                raise TypeError(f"SubAgentOutcome.{field_name} must be a string.")
        if self.insert_at is not None and (
            isinstance(self.insert_at, bool) or not isinstance(self.insert_at, int) or self.insert_at < 0
        ):
            raise TypeError("SubAgentOutcome.insert_at must be a non-negative integer or None.")
        for field_name in ("trace", "extra"):
            if not isinstance(getattr(self, field_name), dict):
                raise TypeError(f"SubAgentOutcome.{field_name} must be a dictionary.")


class SubAgent:
    """Base class for pluggable subagents."""

    type_name: str = ""
    """Registry key set by :func:`register_subagent`."""
    hooks: tuple[str, ...] = (SubAgentHook.STEP,)
    """Default hook points handled by this subagent."""
    edit_trajectory: bool = True
    """Whether the subagent may edit the trajectory. The host sets it to ``False`` in text mode."""

    def __init__(
        self,
        config: dict | None = None,
        *,
        model=None,
        name: str | None = None,
        enabled: bool = True,
        interval_steps: int = 1,
        hooks: tuple[str, ...] | list[str] | None = None,
    ):
        self.config = config or {}
        self.model = model
        self.name = name or self.type_name or self.__class__.__name__
        self.enabled = enabled
        self.interval_steps = max(1, int(interval_steps))
        if hooks is not None:
            invalid_hooks = set(hooks) - set(SubAgentHook.ALL)
            if invalid_hooks:
                raise ValueError(f"Unknown subagent hooks: {sorted(invalid_hooks)}")
            self.hooks = tuple(hooks)

    def should_run(self, context: SubAgentContext) -> bool:
        """Return whether this subagent should run for ``context``."""
        if not self.enabled or context.hook not in self.hooks:
            return False
        if context.hook == SubAgentHook.STEP and self.interval_steps > 1:
            return context.n_calls % self.interval_steps == 0
        return True

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:  # pragma: no cover - abstract
        """Inspect ``context`` and return an outcome; may edit ``context.messages`` in place.

        Catch exceptions and report them in ``error``: if one escapes, the run's ``model_cost`` is lost.
        """
        raise NotImplementedError


class LLMSubAgent(SubAgent):
    """Base class for LLM-backed subagents.

    Subclasses set ``config_class``, implement :meth:`_run` and :meth:`_to_outcome`, and may declare a tool bundle.
    """

    config_class: type
    default_tool_bundle: str | None = None
    tool_bundle_tools: Sequence[dict[str, Any]] | None = None
    tool_bundle_parser: Callable[..., list[dict]] | None = None
    tool_bundle_format_error_template: str | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._register_declared_tool_bundle()

    def __init__(
        self,
        config=None,
        *,
        model=None,
        name: str | None = None,
        enabled: bool = True,
        interval_steps: int = 1,
        hooks: tuple[str, ...] | list[str] | None = None,
    ):
        if isinstance(config, self.config_class):
            cfg = config
        elif isinstance(config, dict):
            cfg = self.config_class(**config)
        elif config is None:
            cfg = self.config_class()
        else:
            raise TypeError(
                f"{type(self).__name__} config must be a {self.config_class.__name__}, dict, or None; "
                f"got {type(config).__name__}."
            )
        super().__init__(
            config={},
            model=model,
            name=name,
            enabled=enabled,
            interval_steps=interval_steps,
            hooks=hooks,
        )
        self.config = cfg
        self.model = model if model is not None else (self._build_model(cfg) if enabled else None)

    def _build_model(self, config):
        if not getattr(config, "model", None):
            return None
        model_config = dict(config.model)
        if self.default_tool_bundle:
            type(self)._register_declared_tool_bundle()
            model_config.setdefault("model_class", "multi_tool_litellm")
            model_config.setdefault("tool_bundle", self.default_tool_bundle)
        return get_model(config=model_config)

    @classmethod
    def _register_declared_tool_bundle(cls) -> None:
        declared_parts = (
            cls.tool_bundle_tools,
            cls.tool_bundle_parser,
            cls.tool_bundle_format_error_template,
        )
        if not any(part is not None for part in declared_parts):
            return
        if not all(part is not None for part in declared_parts):
            raise ValueError(
                f"{cls.__name__} must declare tool_bundle_tools, tool_bundle_parser, and "
                "tool_bundle_format_error_template together."
            )
        from minisweagent.models.multi_tool_litellm_model import register_tool_bundle

        assert cls.tool_bundle_tools is not None
        assert cls.tool_bundle_parser is not None
        assert cls.tool_bundle_format_error_template is not None
        register_tool_bundle(
            cls.default_tool_bundle or "",
            tools=cls.tool_bundle_tools,
            parser=cls.tool_bundle_parser,
            format_error_template=cls.tool_bundle_format_error_template,
        )

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        """Map the result of ``_run`` to an outcome; ``_run`` must catch its own exceptions to keep its cost."""
        result = self._run(
            context.messages,
            submission=context.submission,
            template_vars=context.template_vars,
        )
        return self._to_outcome(result)

    def _run(self, messages: list[dict], *, submission: str | None = None, template_vars: dict | None = None) -> dict:
        raise NotImplementedError

    def _to_outcome(self, result: dict) -> SubAgentOutcome:
        raise NotImplementedError


SUBAGENT_REGISTRY: dict[str, type[SubAgent]] = {}

# Keys read by the framework; all others go to the subagent's own config.
FRAMEWORK_KEYS = ("name", "enabled", "interval_steps", "hooks")


def register_subagent(type_name: str, *, replace: bool = False):
    """Class decorator registering a subagent under a unique short name."""
    type_name = type_name.strip()
    if not type_name:
        raise ValueError("Subagent type name must be non-empty.")

    def decorator(cls: type[SubAgent]) -> type[SubAgent]:
        if not issubclass(cls, SubAgent):
            raise TypeError(f"{cls.__name__} must inherit from SubAgent.")
        existing = SUBAGENT_REGISTRY.get(type_name)
        if existing is not None and existing is not cls and not replace:
            raise ValueError(f"Subagent type {type_name!r} is already registered by {existing.__name__}.")
        cls.type_name = type_name
        SUBAGENT_REGISTRY[type_name] = cls
        return cls

    return decorator


def _resolve_subagent_class(type_name: str) -> type[SubAgent]:
    if type_name in SUBAGENT_REGISTRY:
        return SUBAGENT_REGISTRY[type_name]
    if "." in type_name:
        module_name, class_name = type_name.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
        except (ImportError, AttributeError) as e:
            raise ValueError(f"Could not import subagent class {type_name!r}: {e}") from e
        if not isinstance(cls, type) or not issubclass(cls, SubAgent):
            raise ValueError(f"{type_name!r} is not a SubAgent subclass.")
        return cls

    builtin_module_name = f"minisweagent.subagents.{type_name}"
    try:
        importlib.import_module(builtin_module_name)
    except ModuleNotFoundError as e:
        if e.name != builtin_module_name:
            raise ValueError(f"Could not import built-in subagent module {builtin_module_name!r}: {e}") from e
    except ImportError as e:
        raise ValueError(f"Could not import built-in subagent module {builtin_module_name!r}: {e}") from e
    if type_name in SUBAGENT_REGISTRY:
        return SUBAGENT_REGISTRY[type_name]

    raise ValueError(
        f"Unknown subagent type {type_name!r}. "
        f"Available: {sorted(SUBAGENT_REGISTRY)} (or use a dotted import path)."
    )


def build_subagent(
    spec: dict,
    *,
    model=None,
    shared_model_config: dict | None = None,
) -> SubAgent:
    """Build one subagent from a declarative spec."""
    spec = copy.deepcopy(dict(spec))
    type_name = spec.pop("type", None)
    if not type_name:
        raise ValueError(f"Subagent spec is missing a 'type' key: {spec!r}")
    cls = _resolve_subagent_class(type_name)
    framework = {key: spec.pop(key) for key in FRAMEWORK_KEYS if key in spec}
    framework.setdefault("name", type_name.split(".")[-1])
    if shared_model_config and issubclass(cls, LLMSubAgent):
        spec["model"] = recursive_merge(copy.deepcopy(shared_model_config), spec.get("model", {}))
    return cls(config=spec, model=model, **framework)


def ensure_unique_subagent_names(subagents: list[SubAgent]) -> list[SubAgent]:
    """Rename duplicate subagents deterministically so stats keys stay unique."""
    used: set[str] = set()
    next_suffix: dict[str, int] = {}
    for subagent in subagents:
        base_name = subagent.name
        candidate = base_name
        suffix = next_suffix.get(base_name, 2)
        while candidate in used:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        subagent.name = candidate
        next_suffix[base_name] = suffix
        used.add(candidate)
    return subagents


def build_subagents(
    specs: list[dict],
    *,
    models: dict[str, Any] | None = None,
    shared_model_config: dict | None = None,
    ensure_unique_names: bool = True,
) -> list[SubAgent]:
    """Build any number of subagents from config specs."""
    subagents = []
    for spec in specs or []:
        spec_name = spec.get("name") or spec.get("type", "").split(".")[-1]
        model = (models or {}).get(spec_name)
        subagents.append(build_subagent(spec, model=model, shared_model_config=shared_model_config))
    if ensure_unique_names:
        return ensure_unique_subagent_names(subagents)
    return subagents


__all__ = [
    "SubAgentHook",
    "SubAgentContext",
    "SubAgentOutcome",
    "SubAgent",
    "LLMSubAgent",
    "SUBAGENT_REGISTRY",
    "register_subagent",
    "build_subagent",
    "build_subagents",
    "ensure_unique_subagent_names",
]
