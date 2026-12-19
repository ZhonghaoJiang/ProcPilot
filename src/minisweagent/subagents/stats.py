"""Batch-level aggregation of PROCPILOT subagent stats."""

from __future__ import annotations

import json
import threading
from pathlib import Path

# Numeric fields summed across instances; the per-instance ``last_*`` fields are excluded.
AGGREGATABLE_FIELDS = (
    "runs",
    "model_calls",
    "model_cost",
    "removed_steps",
    "removed_messages",
    "failed_runs",
    "injected_actions",
    "executed_restore_actions",
    "skipped_restore_actions",
    "blocked_submissions",
)


class SubAgentStatsAggregator:
    """Thread-safe accumulator of per-instance ``subagent_stats``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._instances = 0
        self._totals: dict[str, dict[str, float]] = {}
        self._instances_active: dict[str, int] = {}

    def add(self, subagent_stats: dict[str, dict] | None) -> None:
        """Fold one instance's subagent stats into the running totals."""
        if not subagent_stats:
            return
        with self._lock:
            self._instances += 1
            for name, stats in subagent_stats.items():
                totals = self._totals.setdefault(name, {field: 0 for field in AGGREGATABLE_FIELDS})
                for field in AGGREGATABLE_FIELDS:
                    totals[field] += stats.get(field, 0) or 0
                self._instances_active.setdefault(name, 0)
                if (stats.get("runs", 0) or 0) > 0:
                    self._instances_active[name] += 1

    def as_dict(self) -> dict:
        """Return a JSON-serializable rollup of all instances seen so far."""
        with self._lock:
            subagents = {}
            for name, totals in self._totals.items():
                entry = dict(totals)
                entry["model_cost"] = round(float(entry["model_cost"]), 6)
                entry["instances_active"] = self._instances_active.get(name, 0)
                subagents[name] = entry
            return {"instances": self._instances, "subagents": subagents}

    def format_summary(self) -> str:
        """Human-readable multi-line summary for logging at batch end."""
        data = self.as_dict()
        if not data["subagents"]:
            return f"No subagent activity recorded across {data['instances']} instance(s)."
        lines = [f"Subagent stats across {data['instances']} instance(s):"]
        for name, entry in data["subagents"].items():
            lines.append(
                f"  {name}: runs={entry['runs']} "
                f"(active in {entry['instances_active']}/{data['instances']} instances), "
                f"model_calls={entry['model_calls']}, model_cost=${entry['model_cost']:.4f}, "
                f"removed_steps={entry['removed_steps']}, removed_messages={entry['removed_messages']}, "
                f"injected_actions={entry['injected_actions']}, "
                f"executed_restore_actions={entry['executed_restore_actions']}, "
                f"skipped_restore_actions={entry['skipped_restore_actions']}, "
                f"blocked_submissions={entry['blocked_submissions']}, failed_runs={entry['failed_runs']}"
            )
        return "\n".join(lines)

    def save(self, path: Path | str) -> None:
        """Write the rollup to ``path`` as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2))


def format_instance_summary(instance_id: str, subagent_stats: dict[str, dict] | None) -> str:
    """One line summarizing the active subagents of a single instance."""
    parts = []
    for name, stats in (subagent_stats or {}).items():
        runs = stats.get("runs", 0) or 0
        removed_steps = stats.get("removed_steps", 0) or 0
        injected = stats.get("injected_actions", 0) or 0
        restored = stats.get("executed_restore_actions", 0) or 0
        skipped_restore = stats.get("skipped_restore_actions", 0) or 0
        blocked = stats.get("blocked_submissions", 0) or 0
        failed = stats.get("failed_runs", 0) or 0
        cost = stats.get("model_cost", 0.0) or 0.0
        if not (runs or removed_steps or injected or restored or skipped_restore or blocked or failed or cost):
            continue
        parts.append(
            f"{name}(runs={runs}, removed_steps={removed_steps}, injected={injected}, restored={restored}, "
            f"skipped_restore={skipped_restore}, blocked={blocked}, failed={failed}, ${cost:.4f})"
        )
    body = "; ".join(parts) if parts else "no activity"
    return f"[{instance_id}] subagents: {body}"


__all__ = ["AGGREGATABLE_FIELDS", "SubAgentStatsAggregator", "format_instance_summary"]
