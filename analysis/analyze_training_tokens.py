"""Count training tokens for a dataset produced by generate_mini_trajs.py."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median

from tokenizers import Tokenizer
from tqdm.auto import tqdm

DEFAULT_TOKENIZER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
DEFAULT_INSTANCE_KEY = "instance_id"

# Map tool-style roles from generate_mini_trajs.py onto roles a chat tokenizer can render.
ROLE_REMAP = {
    "tool_call": "assistant",
    "tool": "user",
}


def _normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        normalized.append({"role": ROLE_REMAP.get(role, role), "content": content})
    return normalized


def _count_tokens(messages: list[dict], tokenizer: Tokenizer) -> int:
    """Sum per-message token counts without applying a chat template."""
    total = 0
    for msg in messages:
        text = f"<|{msg['role']}|>\n{msg['content']}\n"
        total += len(tokenizer.encode(text, add_special_tokens=False).ids)
    return total


def _process_record(
    record: dict,
    *,
    tokenizer: Tokenizer,
    instance_key: str,
    index: int,
) -> dict | None:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    instance_id = record.get(instance_key) or record.get("traj_id") or f"sample_{index}"
    messages = _normalize_messages(messages)
    return {
        instance_key: instance_id,
        "training_tokens": _count_tokens(messages, tokenizer),
        "num_messages": len(messages),
    }


def _summary_stats(values: list[int]) -> dict:
    if not values:
        return {"count": 0, "sum": 0, "min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    return {
        "count": len(values),
        "sum": sum(values),
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
    }


def _load_records(dataset_path: Path) -> list[dict]:
    records: list[dict] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Skipping malformed line {line_no} in {dataset_path}: {exc}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count training tokens for a generate_mini_trajs.py jsonl dataset."
    )
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        required=True,
        help="Path to the .jsonl produced by generate_mini_trajs.py.",
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=Path(""),
        help="Output directory.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"HuggingFace tokenizer id (default: {DEFAULT_TOKENIZER}).",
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

    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {args.dataset}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = Tokenizer.from_pretrained(args.tokenizer)

    records = _load_records(args.dataset)
    print(f"Loaded {len(records)} samples from {args.dataset}")

    dataset_stem = args.dataset.stem  # e.g. "myset.tool" from "myset.tool.jsonl"
    stats_path = args.out_dir / f"{dataset_stem}.training_tokens.jsonl"
    summary_path = args.out_dir / f"{dataset_stem}.training_tokens.summary.json"

    rows: list[dict] = []
    with (
        stats_path.open("w", encoding="utf-8") as stats_file,
        ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        futures = {
            executor.submit(
                _process_record,
                record,
                tokenizer=tokenizer,
                instance_key=args.instance_key,
                index=idx,
            ): idx
            for idx, record in enumerate(records)
        }
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Counting training tokens",
        ):
            result = future.result()
            if result is None:
                continue
            stats_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            rows.append(result)

    summary = {
        "dataset": str(args.dataset),
        "tokenizer": args.tokenizer,
        "processed_sample_count": len(rows),
        "training_tokens": _summary_stats([row["training_tokens"] for row in rows]),
        "num_messages": _summary_stats([row["num_messages"] for row in rows]),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {len(rows)} per-sample stats to {stats_path.absolute()}")
    print(f"Wrote summary to {summary_path.absolute()}")


if __name__ == "__main__":
    main()
