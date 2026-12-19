import json
import threading

from minisweagent.subagents.stats import (
    AGGREGATABLE_FIELDS,
    SubAgentStatsAggregator,
    format_instance_summary,
)


def make_stats(**overrides) -> dict:
    """A subagent stats dict mirroring ProcPilotAgent._fresh_subagent_stats()."""
    stats = {
        "runs": 0,
        "model_calls": 0,
        "model_cost": 0.0,
        "removed_steps": 0,
        "removed_messages": 0,
        "failed_runs": 0,
        "injected_actions": 0,
        "executed_restore_actions": 0,
        "blocked_submissions": 0,
        "last_rationale": "",
        "last_error": "",
        "last_extra": {},
    }
    stats.update(overrides)
    return stats


def test_add_sums_aggregatable_fields_across_instances():
    aggregator = SubAgentStatsAggregator()
    aggregator.add(
        {
            "goal_maintainer": make_stats(runs=3, model_calls=3, model_cost=0.01, injected_actions=1),
            "traj_reducer": make_stats(runs=2, removed_steps=2, removed_messages=4),
        }
    )
    aggregator.add(
        {
            "goal_maintainer": make_stats(runs=2, model_calls=2, model_cost=0.02, failed_runs=1),
            "patch_reviewer": make_stats(runs=1, model_calls=1, blocked_submissions=1, injected_actions=1),
        }
    )

    data = aggregator.as_dict()
    assert data["instances"] == 2
    gm = data["subagents"]["goal_maintainer"]
    assert gm["runs"] == 5
    assert gm["model_calls"] == 5
    assert gm["model_cost"] == 0.03
    assert gm["injected_actions"] == 1
    assert gm["failed_runs"] == 1
    assert data["subagents"]["traj_reducer"]["removed_steps"] == 2
    assert data["subagents"]["patch_reviewer"]["blocked_submissions"] == 1


def test_instances_active_counts_only_instances_where_subagent_ran():
    aggregator = SubAgentStatsAggregator()
    aggregator.add({"goal_maintainer": make_stats(runs=2), "patch_reviewer": make_stats(runs=0)})
    aggregator.add({"goal_maintainer": make_stats(runs=0), "patch_reviewer": make_stats(runs=1)})
    aggregator.add({"goal_maintainer": make_stats(runs=1), "patch_reviewer": make_stats(runs=0)})

    data = aggregator.as_dict()
    assert data["instances"] == 3
    assert data["subagents"]["goal_maintainer"]["instances_active"] == 2
    assert data["subagents"]["patch_reviewer"]["instances_active"] == 1


def test_add_ignores_empty_or_none_without_counting_instances():
    aggregator = SubAgentStatsAggregator()
    aggregator.add(None)
    aggregator.add({})
    aggregator.add({"goal_maintainer": make_stats(runs=1)})

    data = aggregator.as_dict()
    assert data["instances"] == 1
    assert set(data["subagents"]) == {"goal_maintainer"}


def test_as_dict_is_json_serializable_and_only_has_expected_fields():
    aggregator = SubAgentStatsAggregator()
    aggregator.add({"goal_maintainer": make_stats(runs=1, model_cost=0.5)})

    data = aggregator.as_dict()
    round_tripped = json.loads(json.dumps(data))
    assert round_tripped == data
    entry = data["subagents"]["goal_maintainer"]
    assert set(entry) == set(AGGREGATABLE_FIELDS) | {"instances_active"}
    # The per-instance-only `last_*` fields must not leak into the rollup.
    assert "last_rationale" not in entry and "last_extra" not in entry


def test_format_summary_renders_and_handles_empty():
    empty = SubAgentStatsAggregator()
    assert "No subagent activity" in empty.format_summary()

    aggregator = SubAgentStatsAggregator()
    aggregator.add({"goal_maintainer": make_stats(runs=4, model_cost=0.123456, injected_actions=2)})
    summary = aggregator.format_summary()
    assert "goal_maintainer" in summary
    assert "runs=4" in summary
    assert "injected_actions=2" in summary


def test_format_instance_summary_lists_only_active_subagents():
    stats = {
        "goal_maintainer": make_stats(runs=3, injected_actions=1),
        "traj_reducer": make_stats(runs=0),  # quiet -> omitted
        "patch_reviewer": make_stats(runs=1, blocked_submissions=1),
    }
    line = format_instance_summary("inst-1", stats)
    assert line.startswith("[inst-1] subagents: ")
    assert "goal_maintainer" in line
    assert "patch_reviewer" in line
    assert "traj_reducer" not in line

    assert format_instance_summary("inst-2", None).endswith("no activity")
    assert format_instance_summary("inst-3", {"traj_reducer": make_stats()}).endswith("no activity")


def test_save_writes_json_report(tmp_path):
    aggregator = SubAgentStatsAggregator()
    aggregator.add({"goal_maintainer": make_stats(runs=1, model_cost=0.01)})
    out = tmp_path / "nested" / "subagent_stats.json"
    aggregator.save(out)

    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["instances"] == 1
    assert loaded["subagents"]["goal_maintainer"]["runs"] == 1


def test_concurrent_add_is_thread_safe():
    aggregator = SubAgentStatsAggregator()
    n_threads = 16
    per_thread = 50

    def worker():
        for _ in range(per_thread):
            aggregator.add({"goal_maintainer": make_stats(runs=1, model_calls=1, model_cost=0.001)})

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    data = aggregator.as_dict()
    total = n_threads * per_thread
    assert data["instances"] == total
    assert data["subagents"]["goal_maintainer"]["runs"] == total
    assert data["subagents"]["goal_maintainer"]["model_calls"] == total
    assert data["subagents"]["goal_maintainer"]["instances_active"] == total
