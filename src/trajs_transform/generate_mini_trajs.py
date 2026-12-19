"""Convert mini-swe-agent trajectories into a fine-tuning JSONL dataset."""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

from swebench.harness.constants import KEY_INSTANCE_ID, LOG_REPORT
from swesmith.constants import generate_hash
from tqdm.auto import tqdm

SUPPORTED_STYLES = ("ticks", "tool", "xml")
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


MSWEA_CODE_BLOCK_RE = re.compile(
    r"```mswea_bash_command\s*\n(.*?)\n```", flags=re.DOTALL
)
MSWEA_XML_COMMAND_RE = re.compile(
    r"<mswea_bash_command>\s*(.*?)\s*</mswea_bash_command>", flags=re.DOTALL
)
GENERIC_CODE_BLOCK_RE = re.compile(r"```[^\n`]*\n(.*?)\n```", flags=re.DOTALL)


def _extract_text_content(content, *, strict: bool = False) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
            elif isinstance(item, str):
                text_parts.append(item)
            elif strict:
                raise ValueError(
                    f"Unsupported list item in message content: {type(item)}"
                )
        if text_parts:
            return "".join(text_parts)
    if strict:
        raise ValueError(f"Unsupported message content format: {type(content)}")
    return str(content)


def _clean_thought(thought: str) -> str:
    thought = thought.strip()
    thought = re.sub(r"</think>\s*$", "", thought, flags=re.IGNORECASE).strip()
    thought = re.sub(r"^<think>\s*", "", thought, flags=re.IGNORECASE).strip()
    return thought


def _parse_assistant_message(content: str) -> tuple[str, str]:
    match = (
        MSWEA_CODE_BLOCK_RE.search(content)
        or MSWEA_XML_COMMAND_RE.search(content)
        or GENERIC_CODE_BLOCK_RE.search(content)
    )
    if match is None:
        return _clean_thought(content), ""
    command = match.group(1).strip()
    thought = _clean_thought(content[: match.start()])
    return thought, command


def _format_thought(thought: str) -> str:
    thought = (thought or "").strip()
    if not thought:
        return ""
    if thought.lower().startswith("thought:"):
        return thought
    return f"THOUGHT: {thought}"


def _assistant_to_ticks(content: str) -> str:
    thought, command = _parse_assistant_message(content)
    thought_block = _format_thought(thought)
    if not command:
        return thought_block
    action = f"```mswea_bash_command\n{command}\n```"
    return f"{thought_block}\n\n{action}" if thought_block else action


def _assistant_to_xml(content: str) -> str:
    thought, command = _parse_assistant_message(content)
    thought_block = _format_thought(thought)
    if not command:
        return thought_block
    action = f"<mswea_bash_command>{command}</mswea_bash_command>"
    return f"{thought_block}\n\n{action}" if thought_block else action


def _parse_tool_calls(tool_calls: list[dict]) -> list[tuple[str, dict]]:
    parsed = []
    for tool_call in tool_calls:
        function = tool_call.get("function") or {}
        name = function.get("name") or ""
        raw_arguments = function.get("arguments")
        arguments = {}
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                arguments = {"raw_arguments": raw_arguments}
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        parsed.append((name, arguments))
    return parsed


def _collect_tool_invocations(message: dict) -> list[tuple[str, dict]]:
    """Collect callable actions from tool-calling style assistant messages."""
    invocations: list[tuple[str, dict]] = []

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        invocations.extend(_parse_tool_calls(tool_calls))

    function_call = message.get("function_call")
    if isinstance(function_call, dict) and function_call.get("name"):
        invocations.extend(
            _parse_tool_calls(
                [
                    {
                        "function": {
                            "name": function_call.get("name"),
                            "arguments": function_call.get("arguments", "{}"),
                        }
                    }
                ]
            )
        )

    # Some mini-swe-agent runs store resolved tool actions in extra.actions.
    extra = message.get("extra")
    if isinstance(extra, dict) and isinstance(extra.get("actions"), list):
        for action in extra["actions"]:
            if not isinstance(action, dict):
                continue
            cmd = action.get("command")
            if isinstance(cmd, str) and cmd.strip():
                invocations.append(("bash", {"command": cmd.strip()}))

    return invocations


def _tool_calls_to_ticks(invocations: list[tuple[str, dict]]) -> str:
    for name, arguments in invocations:
        if name == "bash" and isinstance(arguments.get("command"), str):
            cmd = arguments["command"].strip()
            if cmd:
                return f"```mswea_bash_command\n{cmd}\n```"
    return ""


def _tool_calls_to_xml(invocations: list[tuple[str, dict]]) -> str:
    for name, arguments in invocations:
        if name == "bash" and isinstance(arguments.get("command"), str):
            cmd = arguments["command"].strip()
            if not cmd:
                continue
            return f"<mswea_bash_command>{cmd}</mswea_bash_command>"
    return ""


def _assistant_message_to_style(message: dict, style: str) -> str:
    text = _extract_text_content(message.get("content", ""))
    invocations = _collect_tool_invocations(message)
    if invocations:
        thought = _format_thought(_clean_thought(text))
        if style == "xml":
            actions = _tool_calls_to_xml(invocations)
        elif style == "ticks":
            actions = _tool_calls_to_ticks(invocations)
        else:
            raise ValueError(f"Unknown style: {style}")
        if actions:
            return f"{thought}\n\n{actions}" if thought else actions
        return thought

    if style == "xml":
        return _assistant_to_xml(text)
    if style == "ticks":
        return _assistant_to_ticks(text)
    raise ValueError(f"Unknown style: {style}")


def _merge_adjacent_user_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive user messages to preserve user/assistant alternation."""
    merged: list[dict] = []
    for message in messages:
        if (
            merged
            and merged[-1].get("role") == "user"
            and message.get("role") == "user"
        ):
            prev_content = _extract_text_content(merged[-1].get("content", ""))
            cur_content = _extract_text_content(message.get("content", ""))
            if prev_content and cur_content:
                merged[-1]["content"] = f"{prev_content}\n\n{cur_content}"
            elif cur_content:
                merged[-1]["content"] = cur_content
            continue
        merged.append(dict(message))
    return merged


def _extract_first_bash_command(message: dict) -> str:
    for name, arguments in _collect_tool_invocations(message):
        if name == "bash" and isinstance(arguments.get("command"), str):
            command = arguments["command"].strip()
            if command:
                return command

    _, command = _parse_assistant_message(_extract_text_content(message.get("content", "")))
    return command.strip()



def _looks_like_observation_message(message: dict) -> bool:
    if message.get("role") == "tool" or message.get("type") == "function_call_output":
        return True
    extra = message.get("extra")
    if isinstance(extra, dict) and "returncode" in extra:
        return True
    content = _extract_text_content(message.get("content", ""), strict=False).lstrip()
    return (
        content.startswith("<returncode>")
        or content.startswith("<output>")
        or content.startswith("<error>")
        or content.startswith("<warning>")
    )



def _transform_mini_traj_to_tool_messages(traj: dict) -> dict:
    messages_out: list[dict] = []

    for message in traj.get("messages", []):
        role = message.get("role", "user")
        if role not in ALLOWED_ROLES:
            continue

        content = _extract_text_content(message.get("content", ""), strict=False)

        if role == "assistant":
            command = _extract_first_bash_command(message)
            if command:
                messages_out.append(
                    {
                        "role": "tool_call",
                        "content": json.dumps(
                            {
                                "name": "bash",
                                "arguments": {"command": command},
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            else:
                messages_out.append({"role": "assistant", "content": content})
            continue

        if role == "tool" or _looks_like_observation_message(message):
            messages_out.append({"role": "tool", "content": content})
            continue

        messages_out.append({"role": role, "content": content})

    messages_out = _merge_adjacent_user_messages(messages_out)
    return {"messages": messages_out}


def transform_mini_traj(traj: dict, style: str) -> dict:
    if style == "tool":
        return _transform_mini_traj_to_tool_messages(traj)

    messages = traj.get("messages", [])
    new_messages = []
    for message in messages:
        role = message.get("role", "user")
        if role not in ALLOWED_ROLES:
            continue
        if role == "tool":
            role = "user"
        content = message.get("content", "")

        if role == "assistant":
            content = _assistant_message_to_style(message, style)
        else:
            content = _extract_text_content(content, strict=True)

        new_messages.append({"role": role, "content": content})

    new_messages = _merge_adjacent_user_messages(new_messages)
    return {"messages": new_messages}


def _find_traj_path(folder_path: Path, folder: str) -> Path:
    preferred = folder_path / f"{folder}.traj.json"
    if preferred.exists():
        return preferred
    candidates = sorted(
        path
        for path in folder_path.glob("*.traj.json")
        if path.name.endswith(".traj.json")
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No .traj.json file found in {folder_path}")
    raise ValueError(
        f"Multiple .traj.json files found in {folder_path}: "
        f"{', '.join(path.name for path in candidates)}"
    )


def _extract_model_name(traj_orig: dict) -> Optional[str]:
    info = traj_orig.get("info", {})
    config = info.get("config", {})
    model_cfg = config.get("model", {})
    model_name = model_cfg.get("model_name")
    if model_name:
        return model_name
    for path in [
        ("config", "agent", "model", "name"),
        ("config", "model", "name"),
    ]:
        cur = info
        try:
            for key in path:
                cur = cur[key]
            if isinstance(cur, str) and cur:
                return cur
        except Exception:
            continue
    return None


def process_single_trajectory(
    folder: str,
    traj_dir: Path,
    eval_dir: Path,
    style: str,
) -> Optional[Tuple[str, dict]]:
    if not (eval_dir / folder).exists():
        return None
    if not (eval_dir / folder / LOG_REPORT).exists():
        return None

    try:
        report = json.loads((eval_dir / folder / LOG_REPORT).read_text())
        is_resolved = (
            report.get("resolved", False)
            if folder not in report
            else report[folder].get("resolved", False)
        )

        folder_path = traj_dir / folder
        traj_path = _find_traj_path(folder_path, folder)
        traj_orig = json.loads(traj_path.read_text())
        traj = transform_mini_traj(traj_orig, style=style)
        traj[KEY_INSTANCE_ID] = folder
        traj["resolved"] = is_resolved

        model_name = _extract_model_name(traj_orig)
        if model_name:
            traj["model"] = model_name

        submission = traj_orig.get("info", {}).get("submission", "")
        pred_path = folder_path / f"{folder}.patch"
        traj["patch"] = submission if submission else (
            pred_path.read_text() if pred_path.exists() else ""
        )

        traj["traj_id"] = f"{folder}.{generate_hash(str(traj_dir))}"
        return (folder, traj)
    except Exception as e:
        print(f"Error processing folder {folder}: {e}")
        return None


def main(
    out_dir: Path,
    traj_dir: Path,
    eval_dir: Path,
    style: str,
    workers: int,
):
    if style not in SUPPORTED_STYLES:
        raise ValueError(
            f"Style {style} not supported. Options: {list(SUPPORTED_STYLES)}"
        )

    folders = [x.name for x in traj_dir.iterdir() if x.is_dir()]
    print(f"Found {len(folders)} trajectory folders in {traj_dir}")
    out_path_all = out_dir / f"{eval_dir.name}.{style}.jsonl"
    out_path_resolved = out_dir / f"{eval_dir.name}.{style}.resolved.jsonl"
    out_path_unresolved = out_dir / f"{eval_dir.name}.{style}.unresolved.jsonl"

    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_folder = {
            executor.submit(
                process_single_trajectory, folder, traj_dir, eval_dir, style
            ): folder
            for folder in folders
        }
        for future in tqdm(
            as_completed(future_to_folder),
            total=len(folders),
            desc="Processing trajectories",
        ):
            result = future.result()
            if result is not None:
                results.append(result)

    all_trajs = [traj for _, traj in results]
    resolved_trajs = [traj for traj in all_trajs if traj.get("resolved") is True]
    unresolved_trajs = [traj for traj in all_trajs if traj.get("resolved") is False]

    with open(out_path_all, "w") as f:
        for traj in all_trajs:
            f.write(json.dumps(traj) + "\n")

    with open(out_path_resolved, "w") as f:
        for traj in resolved_trajs:
            f.write(json.dumps(traj) + "\n")

    with open(out_path_unresolved, "w") as f:
        for traj in unresolved_trajs:
            f.write(json.dumps(traj) + "\n")

    print(f"Wrote {len(all_trajs)} valid trajectories to {out_path_all.absolute()}")
    print(
        f"Wrote {len(resolved_trajs)} resolved trajectories to "
        f"{out_path_resolved.absolute()}"
    )
    print(
        f"Wrote {len(unresolved_trajs)} unresolved trajectories to "
        f"{out_path_unresolved.absolute()}"
    )


if __name__ == "__main__":
    user = os.getenv("USER")

    arg_parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    arg_parser.add_argument(
        "-t",
        "--traj_dir",
        type=Path,
        required=False,
        help="Path to folder containing mini-swe-agent trajectories. Default: trajectories/{user}/",
        default=f"trajectories/{user}/",
    )
    arg_parser.add_argument(
        "-e",
        "--eval_dir",
        type=Path,
        required=False,
        default="logs/run_evaluation/",
        help="Path to folder containing evaluation results. Default: logs/run_evaluation/",
    )
    arg_parser.add_argument(
        "-s",
        "--style",
        type=str,
        required=False,
        default="xml",
        choices=list(SUPPORTED_STYLES),
        help="Style of the trajectories",
    )
    arg_parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        required=False,
        default=".",
        help="Path to output directory",
    )
    arg_parser.add_argument(
        "-w",
        "--workers",
        type=int,
        required=False,
        default=min(32, os.cpu_count() + 4),
        help="Maximum number of worker threads. Default: min(32, os.cpu_count() + 4)",
    )
    args = arg_parser.parse_args()
    main(**vars(args))
