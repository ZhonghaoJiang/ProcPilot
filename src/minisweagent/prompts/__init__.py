"""Prompt templates, one YAML file per ProcPilot stage."""

from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined, Template

PROMPTS_DIR = Path(__file__).parent


def load_prompts(stage: str) -> dict[str, Any]:
    """Load the prompt templates of ``stage`` from ``<stage>.yaml`` in this directory."""
    path = PROMPTS_DIR / f"{stage}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def render_template(template: str, **template_vars: Any) -> str:
    """Render a Jinja prompt template, failing on any undefined variable."""
    return Template(template, undefined=StrictUndefined).render(**template_vars)


def bind_format_error_template(template: str, **template_vars: Any) -> str:
    """Fill static variables (e.g. tool names) now, leaving ``{{error}}`` for the tool-bundle parser."""
    return render_template(template, error="{{error}}", **template_vars)


__all__ = ["PROMPTS_DIR", "load_prompts", "render_template", "bind_format_error_template"]
