# PROCPILOT Design & Interfaces

> English

This document maps the paper's four-part intervener *C = (π, D, G, T)* to the interfaces between the host agent (`ProcPilotAgent`) and its interveners, implemented as subagents. For a tutorial, see [`adding-subagents.md`](adding-subagents.md).

Framework types are in `src/minisweagent/subagents/base.py`; the host agent is in `src/minisweagent/agents/procPilot.py`.

## 1. Model and lifecycle

The main agent produces a trajectory `τ_t = ⟨x, z_1, …, z_t⟩` while modifying repository workspace state `ω_t`. Interveners run in configured order at step or submission control points. Each uses:

| Component | Role | Code interface |
|---|---|---|
| `π` | Decide when to inspect | `hooks`, `interval_steps`, `SubAgent.should_run()` |
| `D` | Diagnose a defect and its evidence `(d_t, e_t)` | `SubAgent.observe()` / `LLMSubAgent._run()`; evidence is `SubAgentOutcome.rationale` |
| `G` | Generate remediation `u_t`: trajectory edits and any agent-visible recovery or validation action | In-place edits to `SubAgentContext.messages` and `SubAgentOutcome` fields |
| `T` | Apply remediation to trajectory and workspace, producing `(τ'_t, ω'_t)` | Host logic in `_run_subagent`, `_apply_subagent_recovery`, and `_handle_submission_attempt` |

`SubAgentContext.messages` represents the live trajectory. Interveners are dispatched sequentially, so each sees the state left by the previous intervener. The host snapshots the trajectory around each run and restores it if that run fails.

```text
step control point:   π → D+G → T
submit control point: π → D+G → T
```

## 2. Trigger policy `π`

An intervener declares its control points with `hooks` (default `("step",)`). The host calls `should_run(context)` at each matching point. Returning `False` skips the run; otherwise diagnosis begins.

For interval-based triggering, `interval_steps: N` runs on every Nth completed step. Event-based triggering uses a hook such as `("submit",)` or a custom `should_run()` condition. The built-in `patch_reviewer` uses the submit hook.

## 3. State diagnosis `D`

`SubAgentContext` supplies the trajectory and run metadata:

```python
@dataclass
class SubAgentContext:
    hook: str                # "step" or "submit"
    messages: list[dict]     # live main-agent history
    template_vars: dict      # task description and template variables
    n_calls: int             # completed main-agent steps
    cost: float              # accumulated cost
    submission: str | None   # candidate patch at the submit hook
```

Assistant action messages carry `extra.actions` and may carry `tool_calls`; observations carry `extra.returncode` and `extra.raw_output`. Helpers such as `collect_completed_steps()` and `is_observation_message()` are in `minisweagent.utils.trajectory`.

Built-in LLM-based interveners inspect the most recent `last_k_steps`, limited by `max_message_chars`. A custom LLM-based intervener implements `_run(...)` and `_to_outcome(...)`; a rule-based intervener can implement `observe()` directly. If no defect is found, return an empty `SubAgentOutcome()`.

An LLM intervener may declare `default_tool_bundle`, `tool_bundle_tools`, `tool_bundle_parser`, and `tool_bundle_format_error_template` together. The base class registers the bundle with `multi_tool_litellm_model`; the built-in `tools.py` files are examples.

## 4. Remediation generation `G`

Conceptually, `G(τ_t, d_t, e_t)` returns remediation `u_t`, which may specify trajectory edits and an agent-visible recovery or validation action. In the implementation, subagents edit the live `context.messages` list and report the edits and actions through `SubAgentOutcome`.

| Field | Meaning |
|---|---|
| `removed_steps`, `removed_messages` | Counts of completed steps and raw messages removed |
| `recovery_action` | Bash action for the main agent's action space |
| `recovery_thought` | First-person reasoning shown with an injected recovery action; separate from `rationale` |
| `insert_at` | Recovery action insertion point; `None` appends it |
| `block_submission` | Cancel the current submission attempt |
| `rationale` | Diagnosis evidence, recorded in traces |
| `state_restore_action` | Optional silent bash command returned by the follow-up restore phase |
| `model_cost`, `model_called` | LLM usage for this run |
| `error` | Failure; the host rolls back message edits and ignores directives |
| `trace`, `extra` | Structured trace and additional data |

When an eligible deleted suffix may have changed the repository, a follow-up restore phase decides whether to restore and, if needed, supplies `state_restore_action`. This command is for the host to execute silently; it is distinct from the agent-visible `recovery_action`. Commands containing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` are rejected.

## 5. State transition `T`

The paper defines `T(τ_t, ω_t, u_t) = (τ'_t, ω'_t)`: the host applies trajectory edits and keeps the repository workspace consistent with the retained trajectory before the main agent resumes.

In the implementation, `_run_subagent` snapshots `messages`, runs the intervener, normalizes successful edits, records the outcome, and restores the snapshot on an error. If `state_restore_action` is present, `_apply_subagent_recovery` executes it silently before an agent-visible recovery action. The restore result is recorded in the intervener trace and does not appear in the main trajectory.

A `recovery_action` is executed in the environment and represented as a normal assistant action plus its observation. The action is inserted at `insert_at`; provenance is stored in `extra.intervention`, which is stripped before the message is sent to the model. `recovery_thought` is visible with the action, while `rationale` remains in provenance. At the submit hook, `block_submission=True` discards the pending submission and lets the main agent continue; otherwise the submission proceeds.

**Implementation detail:** subagents mutate the live message list while `observe()` runs, before the host executes `state_restore_action`. The main agent is not queried until host handling finishes. If execution of the restore command fails, the host skips recovery but currently keeps the message edits; in that failure case, workspace and trajectory consistency is not guaranteed.

Intervener model cost is included in reported `agent.cost` but excluded from the main agent's `cost_limit`. After dispatch, the host normalizes action/observation pairs and drops orphaned messages.

## 6. Built-in interveners

| Intervener | Trigger `π` | Diagnosis `D` | Remediation `G` | Host transition `T` |
|---|---|---|---|---|
| `traj_reducer` | Every `interval_steps` on the step hook | Finds redundant steps in the recent window | Selects steps to prune | Removes selected steps; restores repository state when requested |
| `goal_maintainer` | Every `interval_steps` on the step hook | Finds goal drift and its deviation point | Selects a rollback point and creates a redirecting action | Rolls back, restores repository state when requested, and executes the redirecting action |
| `patch_reviewer` | Submit hook | Checks validation evidence and patch consistency | Blocks a deficient submission, may remove submission steps, and creates a validation action | Cancels submission, restores repository state when requested, and executes validation |

## 7. Configuration and artifacts

A typical host configuration is:

```yaml
agent:
  agent_class: procPilot
  subagent_model:
    model_class: multi_tool_litellm
    model_name: "openai/qwen3.6-27b"
    model_kwargs: {api_base: "http://127.0.0.1:8888/v1", temperature: 0.0}
  subagents:
    - type: goal_maintainer
      interval_steps: 10
      last_k_steps: 10
    - type: traj_reducer
      interval_steps: 8
      last_k_steps: 8
    - type: patch_reviewer
      last_k_steps: 6
  disabled_subagents: []
  recovery_injection_mode: command
  state_restore_enabled: true
```

`subagent_model` provides shared LLM settings; a subagent's `model:` values override them. `disabled_subagents` accepts a display name or registered type. Framework keys include `name`, `enabled`, `hooks`, and `interval_steps`; other keys are passed to the subagent configuration.

The RQ2 variants map to these options:

| Variant | Option | Behavior |
|---|---|---|
| w/o Remediation Generation | `recovery_injection_mode: text` | Shows `rationale` as guidance; does not apply trajectory edits, restore commands, or recovery commands. `patch_reviewer` may still block a submission. |
| w/o State Transition | `state_restore_enabled: false` | Does not execute the silent repository restore command; trajectory edits and agent-visible recovery actions remain enabled |

Register a custom subagent with `@register_subagent("my_name")`. `build_subagents(...)` resolves registered names, dotted class paths, or built-ins under `minisweagent.subagents`.

For each instance, `ProcPilotAgent.save(path)` writes:

| File | Contents |
|---|---|
| `<stem>.json` | Corrected main trajectory and per-intervener stats |
| `<stem>.raw_main_agent.json` | Raw main-agent history before intervener edits |
| `<stem>.subagent_NN.<name>.json` | Per-intervener stats and run traces, including restore execution or skip details |

The batch runner also writes aggregate subagent stats. The SWE-bench and NoCode-bench entry points are `mini-extra procpilot-swebench` and `mini-procpilot-ncbench`; both accept standard dataset, output, worker, and config options. SWE-bench-specific options include `--max-retries`, `--fallback-default-agent` / `--no-fallback-default-agent`, and `--instance-wall-clock-timeout-hours`.
