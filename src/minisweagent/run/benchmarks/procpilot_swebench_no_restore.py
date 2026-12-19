#!/usr/bin/env python3

"""Ablation runner: ``procpilot_swebench`` with ``state_restore_enabled=False``.

Subagents still decide whether to restore, but the host never executes the restore command.
"""

from minisweagent.run.benchmarks.procpilot_swebench import build_app

ABLATION_CONFIG_OVERRIDES = {"agent": {"state_restore_enabled": False}}

app = build_app(ABLATION_CONFIG_OVERRIDES)


if __name__ == "__main__":
    app()
