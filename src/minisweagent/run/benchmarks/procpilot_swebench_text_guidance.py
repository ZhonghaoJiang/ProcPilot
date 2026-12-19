#!/usr/bin/env python3

"""Ablation runner: ``procpilot_swebench`` with ``recovery_injection_mode="text"``.

The rationale is shown as guidance; trajectory edits, restores, and recovery commands are disabled.
"""

from minisweagent.run.benchmarks.procpilot_swebench import build_app

ABLATION_CONFIG_OVERRIDES = {"agent": {"recovery_injection_mode": "text"}}

app = build_app(ABLATION_CONFIG_OVERRIDES)


if __name__ == "__main__":
    app()
