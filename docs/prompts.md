# Prompts

| Rollout stage | Prompt or template | Source |
|---|---|---|
| Start | System role and task instructions | `agent.system_template` and `agent.instance_template` in [local_traj.yaml](../configs/local_traj.yaml) |
| Each agent step | Previous conversation plus command result | `model.observation_template` in the benchmark YAML |
| Model format error | Error feedback and retry instructions | `model.format_error_template` in the benchmark YAML |
| TrajReducer | Task and recent trajectory; keep or drop steps | [traj_reducer.yaml](../src/minisweagent/prompts/traj_reducer.yaml) |
| GoalMaintainer | Task and recent trajectory; stay on track or redirect | [goal_maintainer.yaml](../src/minisweagent/prompts/goal_maintainer.yaml) |
| PatchReviewer | Task, submitted patch, and recent trajectory; accept or reject | [patch_reviewer.yaml](../src/minisweagent/prompts/patch_reviewer.yaml) |
| State restoration | Deleted steps; decide whether and how to restore files | [state_restore.yaml](../src/minisweagent/prompts/state_restore.yaml) |

Each intervener stage has its own prompt file under [`src/minisweagent/prompts/`](../src/minisweagent/prompts/),
holding the system, instance, format-error, and retry templates for that stage. The
`system_template`, `instance_template`, `retry_tool_template`, and `retry_feedback_template`
defaults can be overridden per subagent in the run config.

## Detection vs. remediation prompts

Each intervener makes **one** decision call that covers both diagnosis (D) and remediation
generation (G). Both parts are rendered from the same `system_template` +
`instance_template`; they are separated inside the system prompt by section, and in the
answer by tool call:

- **Detection** is *which* tool the model calls: the "no defect" tool or the "defect" tool.
  Its criteria are the `Rules:` section of `system_template`; the evidence it sees is
  in `instance_template` (task, recent step window, and the patch for PatchReviewer).
  Both tools carry a `rationale` field, which becomes the evidence `e_t`.
- **Remediation** is the *arguments* of the defect tool. How to fill them is described in
  the recovery section of `system_template`; the argument schemas (with per-field
  descriptions the model also sees) are in the intervener's `tools.py`.

| Intervener | Detection: read | Verdict tools (no defect / defect) | Remediation: read | Remediation fields |
|---|---|---|---|---|
| TrajReducer | `Rules:` in [traj_reducer.yaml](../src/minisweagent/prompts/traj_reducer.yaml) + `instance_template` | `keep_steps` / `drop_steps` | `Repository restore on drop:` in the same file; [tools.py](../src/minisweagent/subagents/traj_reducer/tools.py) | `delete_step_ids` |
| GoalMaintainer | `Allowed goals:` and `Rules:` in [goal_maintainer.yaml](../src/minisweagent/prompts/goal_maintainer.yaml) + `instance_template` | `stay_on_track` / `redirect_back` | `Recovery on redirect:` in the same file; [tools.py](../src/minisweagent/subagents/goal_maintainer/tools.py) | `delete_step_ids`, `goal`, `recovery_action`, `recovery_thought` |
| PatchReviewer | `Rules:` in [patch_reviewer.yaml](../src/minisweagent/prompts/patch_reviewer.yaml) + `instance_template` | `accept_patch` / `reject_patch` | `Recovery on rejection:` in the same file; [tools.py](../src/minisweagent/subagents/patch_reviewer/tools.py) | `delete_step_ids`, `recovery_action`, `recovery_thought` |

Two further prompts follow the decision call only in some cases:

- **Repository restoration** — when a remediation deletes a contiguous suffix of steps, the
  same conversation continues with `prompt_template` from
  [state_restore.yaml](../src/minisweagent/prompts/state_restore.yaml). The model answers
  with `restore_state` (one silent bash command) or `no_restore_needed`. This decides how
  the repository is realigned with the edited trajectory, not whether a defect exists.
- **Retries** — `format_error_template`, `retry_tool_template`, and `retry_feedback_template`
  are sent only when a tool call is malformed or fails validation. They re-ask for a
  valid call and add no detection or remediation criteria.

## Run settings and recovery injection

Intervener prompts are private controller calls. The paper configurations use
GoalMaintainer every 10 steps, TrajReducer every 8 steps, and PatchReviewer before
submission with a six-step window. Each intervener allows up to three attempts.

On recovery, GoalMaintainer or PatchReviewer supplies a first-person `recovery_thought`
and a bash command, which enter the main trajectory as an agent step. The text-guidance
ablation (w/o Remediation Generation) does not execute `recovery_action` or show
`recovery_thought`, and discards step deletions and repository restoration; instead it
shows the main agent the detection `rationale`, rendered with the template in
[text_guidance.yaml](../src/minisweagent/prompts/text_guidance.yaml)
(overridable via `agent.recovery_text_template`):

```text
Guidance: {{ rationale }}
Reflect on this and decide how to get back on the right track to solving the issue.
```
