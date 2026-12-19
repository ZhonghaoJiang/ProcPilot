"""Pluggable subagents that observe and steer a PROCPILOT main agent."""

from minisweagent.subagents.base import (
    SUBAGENT_REGISTRY,
    LLMSubAgent,
    SubAgent,
    SubAgentContext,
    SubAgentHook,
    SubAgentOutcome,
    build_subagent,
    build_subagents,
    ensure_unique_subagent_names,
    register_subagent,
)

__all__ = [
    "SUBAGENT_REGISTRY",
    "LLMSubAgent",
    "SubAgent",
    "SubAgentContext",
    "SubAgentHook",
    "SubAgentOutcome",
    "build_subagent",
    "build_subagents",
    "ensure_unique_subagent_names",
    "register_subagent",
]
