from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median

from tqdm.auto import tqdm

DEFAULT_INSTANCE_KEY = "instance_id"


def _find_traj_path(folder_path: Path, folder: str) -> Path:
    candidates = sorted(folder_path.glob("*.traj.json"))
    if not candidates:
        raise FileNotFoundError(f"No .traj.json file found in {folder_path}")

    preferred_name = f"{folder}.traj.json"
    for candidate in candidates:
        if candidate.name == preferred_name:
            return candidate

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"Multiple .traj.json files found in {folder_path}: "
        f"{', '.join(path.name for path in candidates)}"
    )


def _extract_turns(traj: dict) -> int:
    return int(traj.get("info", {}).get("model_stats", {}).get("api_calls", 0))


def _extract_token_usage(traj: dict) -> tuple[int, int, int]:
    """Sum prompt_tokens / completion_tokens / total_tokens over every LLM call."""
    input_total = 0
    output_total = 0
    total_total = 0
    for message in traj.get("messages", []):
        usage = (((message.get("extra") or {}).get("response") or {}).get("usage"))
        if not isinstance(usage, dict):
            continue
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        if isinstance(prompt_tokens, int):
            input_total += prompt_tokens
        if isinstance(completion_tokens, int):
            output_total += completion_tokens
        if isinstance(total_tokens, int):
            total_total += total_tokens
    return input_total, output_total, total_total


def _extract_stats(folder: str, *, traj_dir: Path, instance_key: str) -> dict | None:
    folder_path = traj_dir / folder
    if not folder_path.is_dir():
        return None

    try:
        traj_path = _find_traj_path(folder_path, folder)
        traj = json.loads(traj_path.read_text(encoding="utf-8"))
        input_tokens, output_tokens, total_tokens = _extract_token_usage(traj)
        return {
            instance_key: folder,
            "turns": _extract_turns(traj),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
    except Exception as exc:
        print(f"Error processing folder {folder}: {exc}")
        return None


def _summary_stats(values: list[int]) -> dict:
    if not values:
        return {
            "count": 0,
            "sum": 0,
            "min": 0,
            "max": 0,
            "mean": 0.0,
            "median": 0.0,
        }
    return {
        "count": len(values),
        "sum": sum(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
    }


def _build_summary(rows: list[dict], *, traj_dir: Path) -> dict:
    return {
        "traj_dir": str(traj_dir),
        "processed_trajectory_count": len(rows),
        "turns": _summary_stats([row["turns"] for row in rows]),
        "input_tokens": _summary_stats([row["input_tokens"] for row in rows]),
        "output_tokens": _summary_stats([row["output_tokens"] for row in rows]),
        "total_tokens": _summary_stats([row["total_tokens"] for row in rows]),
    }


def main() -> None:
    user = os.getenv("USER")

    parser = argparse.ArgumentParser(
        description="Extract turns and total tokens from mini trajectory JSON files."
    )
    parser.add_argument(
        "-t",
        "--traj_dir",
        type=Path,
        default=Path(f"trajectories/{user}/"),
        help="Path to the folder containing trajectory subfolders.",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=Path(""),
        help="Output directory.",
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=min(32, (os.cpu_count() or 1) + 4),
        help="Maximum number of worker threads.",
    )
    parser.add_argument(
        "--instance-key",
        type=str,
        default=DEFAULT_INSTANCE_KEY,
        help="Field name used for the instance identifier in outputs.",
    )
    args = parser.parse_args()

    if not args.traj_dir.exists():
        raise FileNotFoundError(f"Trajectory directory does not exist: {args.traj_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = args.traj_dir.name
    traj_stats_path = args.out_dir / f"{dataset_name}.traj_stats.jsonl"
    summary_path = args.out_dir / f"{dataset_name}.summary.json"

    folders = sorted(path.name for path in args.traj_dir.iterdir() if path.is_dir())
    print(f"Found {len(folders)} trajectory folders in {args.traj_dir}")

    rows: list[dict] = []
    with (
        traj_stats_path.open("w", encoding="utf-8") as traj_stats_file,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        futures = {
            executor.submit(
                _extract_stats,
                folder,
                traj_dir=args.traj_dir,
                instance_key=args.instance_key,
            ): folder
            for folder in folders
        }
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Extracting trajectory stats",
        ):
            result = future.result()
            if result is None:
                continue
            traj_stats_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            rows.append(result)

    summary = _build_summary(rows, traj_dir=args.traj_dir)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {len(rows)} trajectory stats to {traj_stats_path.absolute()}")
    print(f"Wrote summary to {summary_path.absolute()}")


if __name__ == "__main__":
    main()
