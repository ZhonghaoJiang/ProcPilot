import argparse
import json
from pathlib import Path


TOOL_CALL_ERROR_PREFIX = "Tool call error:"


def _text(value) -> str:
    return "" if value is None else str(value)


def _is_tool_error_user(message: dict) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    return _text(message.get("content", "")).lstrip().startswith(
        TOOL_CALL_ERROR_PREFIX
    )


def _looks_like_tool_result_user(message: dict) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = _text(message.get("content", "")).lstrip()
    return (
        content.startswith("<returncode>")
        or content.startswith("<output>")
        or content.startswith("<error>")
        or content.startswith("<warning>")
    )


def _looks_like_tool_call_assistant(message: dict) -> bool:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return False
    content = _text(message.get("content", ""))
    return (
        "```mswea_bash_command" in content
        or "<mswea_bash_command>" in content
        or "tool_calls" in message
        or "function_call" in message
    )


def remove_failed_tool_call_turns(messages: list[dict]) -> tuple[list[dict], int]:
    """Drop 'Tool call error' user turns and the failed tool-call attempt before each."""
    cleaned: list[dict] = []
    removed = 0

    for message in messages:
        if not _is_tool_error_user(message):
            cleaned.append(dict(message) if isinstance(message, dict) else message)
            continue

        removed += 1

        # Also drop the failed call: assistant(tool call), optionally followed by user(tool output).
        if (
            len(cleaned) >= 2
            and isinstance(cleaned[-1], dict)
            and isinstance(cleaned[-2], dict)
            and _looks_like_tool_result_user(cleaned[-1])
            and _looks_like_tool_call_assistant(cleaned[-2])
        ):
            cleaned.pop()
            cleaned.pop()
            removed += 2
            continue

        if (
            cleaned
            and isinstance(cleaned[-1], dict)
            and _looks_like_tool_call_assistant(cleaned[-1])
        ):
            cleaned.pop()
            removed += 1

    return cleaned, removed


def merge_adjacent_user_messages(messages: list[dict]) -> tuple[list[dict], int]:
    merged: list[dict] = []
    merge_count = 0

    for message in messages:
        if not isinstance(message, dict):
            merged.append(message)
            continue

        role = message.get("role")
        content = message.get("content", "")

        if (
            merged
            and isinstance(merged[-1], dict)
            and merged[-1].get("role") == "user"
            and role == "user"
        ):
            prev_content = merged[-1].get("content", "")
            prev_text = "" if prev_content is None else str(prev_content)
            cur_text = "" if content is None else str(content)

            if prev_text and cur_text:
                merged[-1]["content"] = f"{prev_text}\n\n{cur_text}"
            elif cur_text:
                merged[-1]["content"] = cur_text

            merge_count += 1
            continue

        merged.append(dict(message))

    return merged, merge_count


def process_jsonl(input_path: Path, output_path: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if input_path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    total_lines = 0
    changed_lines = 0
    pruned_lines = 0
    total_merges = 0
    total_pruned_messages = 0
    same_path = input_path.resolve() == output_path.resolve()
    write_path = (
        output_path.with_name(f"{output_path.name}.tmp")
        if same_path
        else output_path
    )

    try:
        with input_path.open("r", encoding="utf-8") as fin, write_path.open(
            "w", encoding="utf-8"
        ) as fout:
            for line_no, line in enumerate(fin, 1):
                raw = line.strip()
                if not raw:
                    continue
                total_lines += 1

                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_no} in {input_path}: {exc}"
                    ) from exc

                messages = obj.get("messages")
                if isinstance(messages, list):
                    pruned_messages, pruned_count = remove_failed_tool_call_turns(
                        messages
                    )
                    merged_messages, merge_count = merge_adjacent_user_messages(
                        pruned_messages
                    )
                    if pruned_count > 0:
                        pruned_lines += 1
                        total_pruned_messages += pruned_count
                    if merge_count > 0:
                        total_merges += merge_count
                    if pruned_count > 0 or merge_count > 0:
                        obj["messages"] = merged_messages
                        changed_lines += 1

                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        if same_path:
            write_path.replace(output_path)
    finally:
        if same_path and write_path.exists():
            write_path.unlink()

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Processed lines: {total_lines}")
    print(f"Changed lines: {changed_lines}")
    print(f"Pruned lines (tool-call-error related): {pruned_lines}")
    print(f"Total pruned messages: {total_pruned_messages}")
    print(f"Total merged user pairs: {total_merges}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge adjacent user messages in a trajectory JSONL dataset."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input JSONL file path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output JSONL file path",
    )
    args = parser.parse_args()

    process_jsonl(args.input, args.output)


if __name__ == "__main__":
    main()
