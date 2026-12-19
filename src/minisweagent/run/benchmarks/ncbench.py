#!/usr/bin/env python3

"""Run mini-SWE-agent on NoCode-Bench instances in batch mode."""

import concurrent.futures
import json
import random
import re
import threading
import time
import traceback
from pathlib import Path

import typer
from jinja2 import StrictUndefined, Template
from rich.live import Live

from minisweagent import Environment
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments import get_environment
from minisweagent.exceptions import InterruptAgentFlow
from minisweagent.models import get_model
from minisweagent.run.benchmarks.nc_constants import MAP_REPO_TO_CONFIG
from minisweagent.run.benchmarks.utils.batch_progress import RunBatchProgressManager
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.serialize import UNSET, recursive_merge

_HELP_TEXT = """Run mini-SWE-agent on NoCode-Bench instances.
"""

_CONFIG_SPEC_HELP_TEXT = """Path to config files, filenames, or key-value pairs.

[bold red]IMPORTANT:[/bold red] [red]If you set this option, the default config file will not be used.[/red]
So you need to explicitly set it e.g., with [bold green]-c ncbench.yaml <other options>[/bold green]

Multiple configs will be recursively merged.

Examples:

[bold red]-c model.model_kwargs.temperature=0[/bold red] [red]You forgot to add the default config file! See above.[/red]

[bold green]-c ncbench.yaml -c model.model_kwargs.temperature=0.5[/bold green]

[bold green]-c ncbench.yaml -c agent.max_iterations=50[/bold green]
"""

DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[4] / "configs" / "ncbench.yaml"

DATASET_MAPPING = {
    "full": "NoCode-bench/NoCode-bench_Full",
    "verified": "NoCode-bench/NoCode-bench_Verified",
}

app = typer.Typer(rich_markup_mode="rich", add_completion=False)
_OUTPUT_FILE_LOCK = threading.Lock()
_INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS = 2 * 60 * 60
_SUBMITTED_EXIT_STATUS = "Submitted"


def _format_timeout_label(timeout_seconds: int) -> str:
    if timeout_seconds % 3600 == 0:
        hours = timeout_seconds // 3600
        return f"{hours}h"
    if timeout_seconds % 60 == 0:
        minutes = timeout_seconds // 60
        return f"{minutes}m"
    return f"{timeout_seconds}s"


def _resolve_instance_wall_clock_timeout_seconds(*, timeout_hours: float | None) -> int:
    if timeout_hours is not None:
        return max(1, int(timeout_hours * 60 * 60))
    return _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS


def _build_wall_clock_timeout_exit_message(*, elapsed_seconds: float, timeout_seconds: int) -> dict:
    return {
        "role": "exit",
        "content": "WallClockTimeoutExceeded",
        "extra": {
            "exit_status": "WallClockTimeoutExceeded",
            "submission": "",
            "elapsed_seconds": elapsed_seconds,
            "timeout_seconds": timeout_seconds,
        },
    }


def is_submission_exit_status(exit_status: str | None) -> bool:
    return str(exit_status).lower() == _SUBMITTED_EXIT_STATUS.lower()


def get_attempt_traj_path(instance_dir: Path, instance_id: str, attempt_index: int) -> Path:
    return instance_dir / f"{instance_id}.traj.attempt{attempt_index}.json"


def clear_instance_output_files(instance_dir: Path, instance_id: str) -> None:
    for path in instance_dir.glob(f"{instance_id}.traj*.json"):
        path.unlink(missing_ok=True)


def save_trajectory(*, agent: DefaultAgent | None, traj_path: Path, payload: dict) -> None:
    if agent is not None:
        agent.save(traj_path, payload)
        return

    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(
        json.dumps(
            {
                "info": payload.get("info", {}),
                "instance_id": payload.get("instance_id", ""),
                "messages": [],
                "trajectory_format": "mini-swe-agent-1.1",
            },
            indent=2,
        )
    )


class ProgressTrackingAgent(DefaultAgent):
    """Simple wrapper around DefaultAgent that provides progress updates."""

    def __init__(
        self,
        *args,
        progress_manager: RunBatchProgressManager,
        instance_id: str = "",
        timeout_seconds: int = _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.progress_manager: RunBatchProgressManager = progress_manager
        self.instance_id = instance_id
        self._started_at = time.monotonic()
        self._timeout_seconds = timeout_seconds
        self._timeout_label = _format_timeout_label(timeout_seconds)

    def step(self) -> dict:
        """Override step to provide progress updates."""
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


def get_ncbench_docker_image_name(instance: dict) -> str:
    """Get the Docker image name for a NoCode-Bench instance."""
    image_name = instance.get("image_name", None)
    if image_name is None:
        iid = instance["instance_id"]
        image_name = f"ncbench_{iid}:latest".lower()
    return image_name


def get_ncbench_template_vars(instance: dict) -> dict[str, str]:
    """Resolve the repo, version, and conda env (default ``testbed``) used to render config templates."""
    repo = str(instance.get("repo", "") or "")
    repo_name = str(instance.get("repo_name", "") or "") or (repo.rsplit("/", 1)[-1] if repo else "")
    version = str(instance.get("version", "") or "")
    env_name = str(instance.get("env_name", "") or "")
    if not env_name:
        try:
            env_name = MAP_REPO_TO_CONFIG[repo][version]["conda_env"]
        except KeyError:
            logger.warning(
                f"No nc_constants conda_env for repo={repo!r} version={version!r}; falling back to 'testbed'"
            )
            env_name = "testbed"
    return {"repo": repo, "repo_name": repo_name, "version": version, "env_name": env_name}


def get_ncbench_environment(config: dict, instance: dict, template_vars: dict[str, str]) -> Environment:
    env_config = config.setdefault("environment", {}).copy()
    render_vars = {**instance, **template_vars}
    if "cwd" in env_config:
        env_config["cwd"] = Template(env_config["cwd"], undefined=StrictUndefined).render(**render_vars)
        logger.info(f"Set working dir to: {env_config['cwd']}")
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_ncbench_docker_image_name(instance)
    if env_config["environment_class"] in ["docker", "swerex_modal"]:
        env_config["image"] = image_name
    elif env_config["environment_class"] in ["singularity", "contree"]:
        env_config["image"] = "docker://" + image_name
    env = get_environment(env_config)
    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command, undefined=StrictUndefined).render(**render_vars)
        out = env.execute({"command": startup_command})
        if out["returncode"] != 0:
            raise RuntimeError(f"Error executing startup command: {out}")
    return env


def load_instances_from_jsonl(dataset_path: Path) -> list[dict]:
    """Load a local JSONL dataset file."""
    instances = []
    with open(dataset_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                instance = json.loads(stripped)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_number} of {dataset_path}: {e}") from e
            if not isinstance(instance, dict):
                raise ValueError(f"Expected a JSON object on line {line_number} of {dataset_path}.")
            instances.append(instance)
    return instances


def load_ncbench_instances(subset: str, split: str) -> list[dict]:
    """Load instances from a built-in subset, HF dataset path, or local JSONL file."""
    dataset_path = DATASET_MAPPING.get(subset, subset)
    dataset_file = Path(dataset_path)
    if dataset_file.is_file() and dataset_file.suffix.lower() == ".jsonl":
        logger.info(f"Loading dataset from local JSONL file {dataset_file}...")
        return load_instances_from_jsonl(dataset_file)

    from datasets import load_dataset

    logger.info(f"Loading dataset {dataset_path}, split {split}...")
    return list(load_dataset(dataset_path, split=split))


def update_preds_file(output_path: Path, instance_id: str, model_name: str, result: str):
    """Update the output JSON file with results from a single instance."""
    with _OUTPUT_FILE_LOCK:
        output_data = {}
        if output_path.exists():
            output_data = json.loads(output_path.read_text())
        output_data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": result,
        }
        output_path.write_text(json.dumps(output_data, indent=2))


def remove_from_preds_file(output_path: Path, instance_id: str):
    """Remove an instance from the predictions file."""
    if not output_path.exists():
        return
    with _OUTPUT_FILE_LOCK:
        output_data = json.loads(output_path.read_text())
        if instance_id in output_data:
            del output_data[instance_id]
            output_path.write_text(json.dumps(output_data, indent=2))


def should_skip_existing_instance(output_dir: Path, instance_id: str) -> bool:
    """Return True only for instances with a non-empty patch and successful trajectory exit."""
    preds_path = output_dir / "preds.json"
    if not preds_path.exists():
        return False

    try:
        preds = json.loads(preds_path.read_text())
    except Exception:
        return False

    pred = preds.get(instance_id)
    if not isinstance(pred, dict):
        return False
    if not str(pred.get("model_patch", "")).strip():
        return False

    traj_path = output_dir / instance_id / f"{instance_id}.traj.json"
    if not traj_path.exists():
        return False

    try:
        traj = json.loads(traj_path.read_text())
    except Exception:
        return False

    return is_submission_exit_status(traj.get("info", {}).get("exit_status"))


def filter_existing_instances(instances: list[dict], output_dir: Path) -> tuple[list[dict], int]:
    """Keep only instances that need rerun."""
    kept = [instance for instance in instances if not should_skip_existing_instance(output_dir, instance["instance_id"])]
    return kept, len(instances) - len(kept)


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
    *,
    instance_wall_clock_timeout_seconds: int = _INSTANCE_WALL_CLOCK_TIMEOUT_SECONDS,
    max_retries: int = 1,
) -> None:
    """Process a single NoCode-Bench instance."""
    instance_id = instance["instance_id"]
    instance_dir = output_dir / instance_id
    remove_from_preds_file(output_dir / "preds.json", instance_id)
    clear_instance_output_files(instance_dir, instance_id)
    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]
    template_vars = get_ncbench_template_vars(instance)

    progress_manager.on_instance_start(instance_id)
    progress_manager.update_instance_status(instance_id, "Pulling/starting docker")

    exit_status = None
    max_attempts = max(1, max_retries)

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
        env = None
        attempt_exit_status = None
        attempt_result = ""
        extra_info = {}

        try:
            env = get_ncbench_environment(config, instance, template_vars)
            agent = ProgressTrackingAgent(
                model,
                env,
                progress_manager=progress_manager,
                instance_id=instance_id,
                timeout_seconds=instance_wall_clock_timeout_seconds,
                **config.get("agent", {}),
            )
            info = agent.run(task, **template_vars)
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
            update_preds_file(output_dir / "preds.json", instance_id, model.config.model_name, attempt_result)
            if env is not None and hasattr(env, "cleanup"):
                try:
                    env.cleanup()
                except Exception as cleanup_error:
                    logger.warning(
                        "Error during environment cleanup for %s: %s", instance_id, cleanup_error
                    )

        exit_status = attempt_exit_status
        if is_submission_exit_status(exit_status):
            break

    progress_manager.on_instance_end(instance_id, exit_status)


def filter_instances(
    instances: list[dict], *, filter_spec: str, slice_spec: str = "", shuffle: bool = False
) -> list[dict]:
    """Filter and slice a list of NoCode-Bench instances."""
    if shuffle:
        instances = sorted(instances.copy(), key=lambda x: x["instance_id"])
        random.seed(42)
        random.shuffle(instances)
    before_filter = len(instances)
    instances = [instance for instance in instances if re.match(filter_spec, instance["instance_id"])]
    if (after_filter := len(instances)) != before_filter:
        logger.info(f"Instance filter: {before_filter} -> {after_filter} instances")
    if slice_spec:
        values = [int(x) if x else None for x in slice_spec.split(":")]
        instances = instances[slice(*values)]
        if (after_slice := len(instances)) != before_filter:
            logger.info(f"Instance slice: {before_filter} -> {after_slice} instances")
    return instances


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    subset: str = typer.Option("verified", "--subset", help="NoCode-Bench subset to use or path to a dataset", rich_help_panel="Data selection"),
    split: str = typer.Option("dev", "--split", help="Dataset split", rich_help_panel="Data selection"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use (e.g., 'anthropic' or 'minisweagent.models.anthropic.AnthropicModel')", rich_help_panel="Advanced"),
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
        help="Total number of attempts when exit_status is not Submitted, including the first run.",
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

    instances = load_ncbench_instances(subset, split)

    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)
    if not redo_existing:
        instances, skipped_count = filter_existing_instances(instances, output_path)
        logger.info(f"Skipping {skipped_count} completed instances")
    logger.info(f"Running on {len(instances)} instances...")

    logger.info(f"Building agent config from specs: {config_spec}")
    configs = [get_config_from_spec(spec) for spec in config_spec]
    configs.append({
        "environment": {"environment_class": environment_class or UNSET},
        "model": {"model_name": model or UNSET, "model_class": model_class or UNSET},
    })
    config = recursive_merge(*configs)
    resolved_instance_timeout_seconds = _resolve_instance_wall_clock_timeout_seconds(
        timeout_hours=instance_wall_clock_timeout_hours,
    )

    progress_manager = RunBatchProgressManager(len(instances), output_path / f"exit_statuses_{time.time()}.yaml")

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
                ): instance["instance_id"]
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


if __name__ == "__main__":
    app()
