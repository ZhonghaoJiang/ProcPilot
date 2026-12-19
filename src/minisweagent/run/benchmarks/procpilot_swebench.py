#!/usr/bin/env python3

"""Run ProcPilotAgent on SWE-bench instances in batch mode."""

import concurrent.futures
import copy
import time
import traceback
from pathlib import Path

import typer
from rich.live import Live

from minisweagent.agents.procPilot import ProcPilotAgent
from minisweagent.config import get_config_from_spec
from minisweagent.exceptions import InterruptAgentFlow
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import (
    _CONFIG_SPEC_HELP_TEXT,
    _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS,
    ProgressTrackingAgent,
    _build_wall_clock_timeout_exit_message,
    _format_timeout_label,
    _resolve_instance_wall_clock_timeout_seconds,
    clear_instance_output_files,
    filter_existing_instances,
    filter_instances,
    get_attempt_traj_path,
    get_sb_environment,
    is_submission_exit_status,
    load_swebench_instances,
    remove_from_preds_file,
    save_trajectory,
    update_preds_file,
)
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.subagents.stats import SubAgentStatsAggregator, format_instance_summary
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.serialize import UNSET, recursive_merge

# Lives in the repo-root configs/, not the packaged config directory.
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[4] / "configs" / "local_traj.yaml"

_HELP_TEXT = f"""Run ProcPilotAgent on SWE-bench instances.

[not dim]
PROCPILOT wraps the mini-SWE-agent main loop with pluggable monitoring subagents that
watch the live trajectory and repair its defects in real time. The default config
([bold green]{DEFAULT_CONFIG_FILE.name}[/bold green]) ships with three subagents enabled:

  [bold]goal_maintainer[/bold] (step hook) - keeps the agent aligned with the issue-fixing workflow
  [bold]traj_reducer[/bold]    (step hook) - compacts clearly-unnecessary recent steps
  [bold]patch_reviewer[/bold]    (submit hook) - reviews the final patch and can block a bad submission

Disable individual subagents for ablations with
[bold green]-c 'agent.disabled_subagents=["traj_reducer"]'[/bold green].

Two recovery-behavior ablations have dedicated runners (same CLI as this one):
  [bold]mini-extra procpilot-swebench-text-guidance[/bold] - inject the subagent rationale as text guidance instead of
      executing a recovery command ([bold green]agent.recovery_injection_mode=text[/bold green])
  [bold]mini-extra procpilot-swebench-no-restore[/bold]    - skip executing repository restore commands
      ([bold green]agent.state_restore_enabled=false[/bold green])
[/not dim]
"""

app = typer.Typer(rich_markup_mode="rich", add_completion=False)

# Merged last into every instance config; set through build_app() by the ablation runners.
_ABLATION_CONFIG_OVERRIDES: dict | None = None


def build_app(ablation_config_overrides: dict | None = None) -> typer.Typer:
    """Return the Typer app, with ``ablation_config_overrides`` merged last into every instance config."""
    global _ABLATION_CONFIG_OVERRIDES
    _ABLATION_CONFIG_OVERRIDES = ablation_config_overrides
    return app


class ProgressTrackingProcPilotAgent(ProcPilotAgent):
    """ProcPilotAgent wrapper that reports per-instance progress."""

    def __init__(
        self,
        *args,
        progress_manager: RunBatchProgressManager,
        instance_id: str = "",
        timeout_seconds: int = _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.progress_manager = progress_manager
        self.instance_id = instance_id
        self._started_at = time.monotonic()
        self._timeout_seconds = timeout_seconds
        self._timeout_label = _format_timeout_label(timeout_seconds)

    def step(self) -> dict:
        elapsed_seconds = time.monotonic() - self._started_at
        if elapsed_seconds >= self._timeout_seconds:
            self.progress_manager.update_instance_status(self.instance_id, f"Timed out ({self._timeout_label})")
            raise InterruptAgentFlow(
                _build_wall_clock_timeout_exit_message(
                    elapsed_seconds=elapsed_seconds,
                    timeout_seconds=self._timeout_seconds,
                )
            )
        self.progress_manager.update_instance_status(self.instance_id, f"Step {self.n_calls + 1:3d} (${self.cost:.2f})")
        return super().step()


def has_non_empty_submission(submission: str | None) -> bool:
    return bool(str(submission or "").strip())


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
    *,
    instance_wall_clock_timeout_seconds: int = _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS,
    max_retries: int = 1,
    fallback_default_agent: bool = True,
    subagent_stats_aggregator: SubAgentStatsAggregator | None = None,
) -> None:
    """Process a single SWE-bench instance with ProcPilotAgent."""
    instance_id = instance["instance_id"]
    instance_dir = output_dir / instance_id
    remove_from_preds_file(output_dir / "preds.json", instance_id)
    clear_instance_output_files(instance_dir, instance_id)

    instance_config = copy.deepcopy(config)
    main_model = get_model(config=instance_config.get("model", {}))
    agent_config = copy.deepcopy(instance_config.get("agent", {}))
    agent_config.pop("agent_class", None)
    task = instance["problem_statement"]

    progress_manager.on_instance_start(instance_id)
    progress_manager.update_instance_status(instance_id, "Pulling/starting environment")

    exit_status = None
    result = ""
    max_attempts = max(1, max_retries)
    # Subagent stats from the most recent PROCPILOT attempt (the fallback DefaultAgent has none).
    subagent_stats: dict | None = None

    for attempt_index in range(1, max_attempts + 1):
        if attempt_index > 1:
            logger.warning(
                "Instance %s finished with exit_status=%s. Retrying (%d/%d)...",
                instance_id,
                exit_status,
                attempt_index,
                max_attempts,
            )
            progress_manager.update_instance_status(instance_id, f"Retry {attempt_index - 1}/{max_retries}")

        agent = None
        attempt_exit_status = None
        attempt_result = ""
        extra_info = {}

        try:
            env = get_sb_environment(instance_config, instance)
            agent = ProgressTrackingProcPilotAgent(
                main_model,
                env,
                progress_manager=progress_manager,
                instance_id=instance_id,
                timeout_seconds=instance_wall_clock_timeout_seconds,
                **agent_config,
            )
            info = agent.run(task)
            attempt_exit_status = info.get("exit_status")
            attempt_result = info.get("submission") or ""
        except Exception as e:
            logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
            attempt_exit_status, attempt_result = type(e).__name__, ""
            extra_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}
        finally:
            traj_payload = {
                "info": {
                    "exit_status": attempt_exit_status,
                    "submission": attempt_result,
                    "attempt": attempt_index,
                    "max_attempts": max_attempts,
                    **extra_info,
                },
                "instance_id": instance_id,
            }
            latest_traj_path = instance_dir / f"{instance_id}.traj.json"
            attempt_traj_path = get_attempt_traj_path(instance_dir, instance_id, attempt_index)
            save_trajectory(agent=agent, traj_path=latest_traj_path, payload=traj_payload)
            save_trajectory(agent=agent, traj_path=attempt_traj_path, payload=traj_payload)
            logger.info(f"Saved trajectory to '{latest_traj_path}'")
            update_preds_file(output_dir / "preds.json", instance_id, main_model.config.model_name, attempt_result)
            if agent is not None and hasattr(agent, "subagent_stats"):
                subagent_stats = copy.deepcopy(agent.subagent_stats)

        exit_status = attempt_exit_status
        result = attempt_result
        if is_submission_exit_status(exit_status):
            break

    if subagent_stats_aggregator is not None:
        subagent_stats_aggregator.add(subagent_stats)
    logger.info(format_instance_summary(instance_id, subagent_stats))

    if fallback_default_agent and not has_non_empty_submission(result):
        fallback_attempt_index = attempt_index + 1
        logger.warning(
            "Instance %s finished %d PROCPILOT attempt(s) without a non-empty patch. Falling back to DefaultAgent.",
            instance_id,
            attempt_index,
        )
        progress_manager.update_instance_status(instance_id, "Fallback DefaultAgent")

        agent = None
        fallback_exit_status = None
        fallback_result = ""
        extra_info = {}

        try:
            env = get_sb_environment(instance_config, instance)
            agent = ProgressTrackingAgent(
                main_model,
                env,
                progress_manager=progress_manager,
                instance_id=instance_id,
                timeout_seconds=instance_wall_clock_timeout_seconds,
                **agent_config,
            )
            info = agent.run(task)
            fallback_exit_status = info.get("exit_status")
            fallback_result = info.get("submission") or ""
        except Exception as e:
            logger.error(f"Error processing instance {instance_id} with DefaultAgent fallback: {e}", exc_info=True)
            fallback_exit_status, fallback_result = type(e).__name__, ""
            extra_info = {"traceback": traceback.format_exc(), "exception_str": str(e)}
        finally:
            traj_payload = {
                "info": {
                    "exit_status": fallback_exit_status,
                    "submission": fallback_result,
                    "attempt": fallback_attempt_index,
                    "max_attempts": max_attempts,
                    "total_attempts": fallback_attempt_index,
                    "fallback_from": "procPilot",
                    "fallback_agent": "default",
                    **extra_info,
                },
                "instance_id": instance_id,
            }
            latest_traj_path = instance_dir / f"{instance_id}.traj.json"
            attempt_traj_path = get_attempt_traj_path(instance_dir, instance_id, fallback_attempt_index)
            save_trajectory(agent=agent, traj_path=latest_traj_path, payload=traj_payload)
            save_trajectory(agent=agent, traj_path=attempt_traj_path, payload=traj_payload)
            logger.info(f"Saved trajectory to '{latest_traj_path}'")
            update_preds_file(output_dir / "preds.json", instance_id, main_model.config.model_name, fallback_result)

        exit_status = fallback_exit_status
        result = fallback_result

    progress_manager.on_instance_end(instance_id, exit_status)


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    subset: str = typer.Option("lite", "--subset", help="SWEBench subset to use or path to a dataset", rich_help_panel="Data selection"),
    split: str = typer.Option("dev", "--split", help="Dataset split", rich_help_panel="Data selection"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Main model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Main model class to use", rich_help_panel="Advanced"),
    instance_wall_clock_timeout_hours: float | None = typer.Option(
        _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS / 3600,
        "--instance-wall-clock-timeout-hours",
        help="Per-instance wall-clock timeout in hours. Default is 2.",
        rich_help_panel="Advanced",
    ),
    max_retries: int = typer.Option(
        1,
        "--max-retries",
        min=0,
        help="Total number of PROCPILOT attempts; retrying stops as soon as an attempt exits with Submitted.",
        rich_help_panel="Advanced",
    ),
    fallback_default_agent: bool = typer.Option(
        True,
        "--fallback-default-agent/--no-fallback-default-agent",
        help="Whether to fall back to DefaultAgent when PROCPILOT does not produce a non-empty Submitted patch.",
        rich_help_panel="Advanced",
    ),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Redo existing instances", rich_help_panel="Data selection"),
    config_spec: list[str] = typer.Option([str(DEFAULT_CONFIG_FILE)], "-c", "--config", help=_CONFIG_SPEC_HELP_TEXT, rich_help_panel="Basic"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment type to use. Recommended are docker or singularity", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    instances = load_swebench_instances(subset, split)

    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)
    if not redo_existing and (output_path / "preds.json").exists():
        instances, skipped_count = filter_existing_instances(instances, output_path)
        logger.info(f"Skipping {skipped_count} completed instances")
    logger.info(f"Running on {len(instances)} instances...")

    logger.info(f"Building ProcPilotAgent config from specs: {config_spec}")
    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append(
        {
            "agent": {"agent_class": "procPilot"},
            "environment": {"environment_class": environment_class or UNSET},
            "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
        }
    )
    if _ABLATION_CONFIG_OVERRIDES:
        configs.append(copy.deepcopy(_ABLATION_CONFIG_OVERRIDES))
        logger.info("Applying ablation config overrides: %s", _ABLATION_CONFIG_OVERRIDES)
    config = recursive_merge(*configs)
    logger.info("Configured %d PROCPILOT subagent(s).", len(config.get("agent", {}).get("subagents", [])))
    resolved_instance_timeout_seconds = _resolve_instance_wall_clock_timeout_seconds(
        timeout_hours=instance_wall_clock_timeout_hours,
    )

    progress_manager = RunBatchProgressManager(len(instances), output_path / f"exit_statuses_{time.time()}.yaml")
    subagent_stats_aggregator = SubAgentStatsAggregator()

    def process_futures(futures: dict[concurrent.futures.Future, str]):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for instance {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_instance,
                    instance,
                    output_path,
                    config,
                    progress_manager,
                    instance_wall_clock_timeout_seconds=resolved_instance_timeout_seconds,
                    max_retries=max_retries,
                    fallback_default_agent=fallback_default_agent,
                    subagent_stats_aggregator=subagent_stats_aggregator,
                ): instance[
                    "instance_id"
                ]
                for instance in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)

    logger.info("Subagent stats summary:\n%s", subagent_stats_aggregator.format_summary())
    subagent_stats_path = output_path / "subagent_stats.json"
    subagent_stats_aggregator.save(subagent_stats_path)
    logger.info("Saved subagent stats summary to '%s'", subagent_stats_path)


if __name__ == "__main__":
    app()
