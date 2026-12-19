# Adding a Custom Intervener

> English

In the paper, an intervener is a four-tuple **C = (π, D, G, T)**: a *trigger
policy* (when to inspect the rollout), a *state diagnosis* function (whether the target
defect is present), a *remediation generation* function (what trajectory edit to make),
and a *state transition* function (how the edit is applied so the main agent resumes from
a corrected state).

Adding an intervener to PROCPILOT means writing a *subagent* class that implements **π, D,
and G** — **T is provided by the host** (`ProcPilotAgent`) and driven entirely by the
outcome your intervener returns. This guide follows that decomposition. The formal
contracts are in [`interfaces.md`](interfaces.md).

```
                       your intervener class                     the host
            ┌──────────────────────────────────────┐   ┌─────────────────────────┐
trigger π:  │ hooks + interval_steps + should_run() │   │                         │
diagnosis D:│ observe() / _run(): inspect context   │ → │ T: validate outcome,    │
generate G: │ edit messages + fill SubAgentOutcome  │   │    apply edits/commands │
            └──────────────────────────────────────┘   └─────────────────────────┘
```

---

## 1. Trigger policy π — when does your intervener inspect?

π is expressed by three knobs: which **control points** (hooks) the class listens on, the
built-in **interval** throttle, and an optional **`should_run()`** override for
event conditions.

### 1.1 Pick the control points

```python
class MyController(SubAgent):
    hooks = ("step",)        # interval-style defects (fires after every completed step)
    # hooks = ("submit",)    # pre-submission event (fires when the agent tries to submit)
    # hooks = ("step", "submit")
```

### 1.2 Interval-based triggering (config only)

For defects that accumulate gradually (redundant exploration, context bloat) you usually
need nothing beyond YAML:

```yaml
- type: my_controller
  interval_steps: 8        # π(τ_t)=1 every 8 completed steps
```

### 1.3 Event-based triggering (override `should_run`)

For defects tied to particular moments, override `should_run()`. It receives the full
`SubAgentContext`; always call `super().should_run()` first to keep the
`enabled`/hook/interval checks:

```python
def should_run(self, context: SubAgentContext) -> bool:
    if not super().should_run(context):
        return False
    return self._my_event_condition(context)
```

Recipes for common conditions:

**Last command failed (`returncode != 0`):**

```python
def _last_step_failed(self, context) -> bool:
    for msg in reversed(context.messages):
        extra = msg.get("extra", {})
        if "returncode" in extra:
            return extra["returncode"] != 0
    return False
```

**Output matches a keyword / regex:**

```python
import re

def _output_matches(self, context, pattern: str) -> bool:
    for msg in reversed(context.messages):
        raw = msg.get("extra", {}).get("raw_output", "")
        if raw and re.search(pattern, raw):
            return True
        if "returncode" in msg.get("extra", {}):
            break  # only inspect the latest observation
    return False
```

**Cost / step thresholds, empty submission:**

```python
def _cost_exceeded(self, context, threshold):  return context.cost >= threshold
def _past_warmup(self, context, min_steps):    return context.n_calls >= min_steps
def _empty_submission(self, context):          return not (context.submission or "").strip()
```

| Need | Approach |
|---|---|
| Every N steps | `interval_steps: N` in YAML, nothing else |
| At submission time | `hooks = ("submit",)` |
| On command failure / output pattern / cost threshold | Override `should_run()` |
| AND/OR combinations | Compose freely inside `should_run()`; call `super()` first |

---

## 2. State diagnosis D — is the target defect present?

Diagnosis is the first half of `observe(context)`. The context is the trajectory state
`τ_t`:

```python
@dataclass
class SubAgentContext:
    hook: str                # which control point fired
    messages: list[dict]     # the LIVE message history (mutable)
    template_vars: dict      # task description etc.
    n_calls: int             # completed steps
    cost: float              # accumulated cost
    submission: str | None   # candidate patch (submit hook only)
```

Useful conventions: action messages carry `extra.actions=[{"command": ...}]`;
observations carry `extra.returncode` / `extra.raw_output`;
`minisweagent.utils.trajectory.collect_completed_steps(messages)` groups the history into
completed steps. Diagnose over a *window* of recent steps (the built-ins use
`last_k_steps`) — process defects are reflected in the recent interaction history.

Two implementation styles:

- **Rule-based** (subclass `SubAgent`): cheap heuristics — loop detection, repeated
  commands, metric thresholds. Implement the check directly in `observe()`.
- **LLM-based** (subclass `LLMSubAgent`): an LLM judge produces the verdict `d_t` and the
  evidence `e_t`. You provide a Pydantic `config_class`, implement
  `_run(messages, *, submission, template_vars) -> dict` (build the prompt, call
  `self.model.query()`, parse the verdict), and `_to_outcome(result)`. Report the
  evidence as `rationale`.

If no defect is found, return an empty `SubAgentOutcome()` — no intervention; the main
agent simply continues.

---

## 3. Remediation generation G — what edit do you emit?

When diagnosis says `d_t = 1`, produce the trajectory-edit instruction `u_t` as a
combination of **in-place edits** to `context.messages` and the **directive fields** of
the returned `SubAgentOutcome`:

| Intervention form (paper) | How to emit it |
|---|---|
| Compress the context / prune redundant steps | Delete messages from `context.messages` in place; report `removed_steps` / `removed_messages` |
| Roll back to a deviation point | Truncate `context.messages` in place, then add a redirecting `recovery_action` (with a first-person `recovery_thought`) |
| Restore repository state after deleting steps | Set `state_restore_action="<bash command>"` when deleted steps changed files; the host executes it silently |
| Append corrective guidance / inject a validation command | Set `recovery_action="<bash command>"` plus a first-person `recovery_thought` (`insert_at=None` appends at the tail) |
| Block an unvalidated submission | `block_submission=True` (submit hook only), usually plus a `recovery_action` |

```python
@dataclass
class SubAgentOutcome:
    removed_steps: int = 0       # bookkeeping for in-place deletions
    removed_messages: int = 0
    model_cost: float = 0.0      # LLM spend of this run (always aggregated)
    model_called: bool = False
    error: str = ""              # non-empty ⇒ run failed (see §4)
    rationale: str = ""          # the evidence e_t (third-person; never shown to the main agent)
    recovery_action: str = ""    # bash command — same action space as the main agent
    recovery_thought: str = ""   # first-person THOUGHT (agent's voice) for the injected recovery step
    state_restore_action: str = ""  # optional silent bash command to repair repo state
    insert_at: int | None = None # insertion index; None = tail
    block_submission: bool = False
    trace: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
```

Rules to remember:

- `recovery_action` must **not** contain `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` — a
  intervener must never submit on the agent's behalf (the host rejects it);
- when you set a `recovery_action`, also set a `recovery_thought`: a first-person THOUGHT in
  the main agent's own voice that becomes the injected step's reasoning, so the step keeps the
  reasoning-then-command shape of every natural turn (an empty THOUGHT leaves a command with no
  supervision signal). Keep it distinct from `rationale`, the third-person diagnosis that stays
  in provenance and is never shown to the main agent;
- if your in-place edit deletes steps that changed the repository (created, edited, or
  removed files), set at most one `state_restore_action` to undo those file-system effects;
  the host runs it silently before any `recovery_action`, records its result in the
  subagent trace, and never inserts it into the main trajectory;
- if the deleted steps only inspected state and did not modify the repository, leave
  `state_restore_action` empty — restoration is an intervener judgment, not a blanket rule;
- interventions stay within the main agent's action space: a bash command, interpreted by
  the same rollout interface;
- catch your own exceptions inside `observe()`/`_run()` and report any partial
  `model_cost` in the outcome — if an exception escapes, the host records the run as
  failed with **zero** cost.

---

## 4. State transition T — what the host does for you

You do not implement T. After `observe()` returns, the host:

1. **validates** the outcome (`outcome.validate()`, type checks on every field);
2. **on success** — normalizes the message history so your in-place edits leave
   action/observation pairs consistent (you may freely delete messages without doing this
   bookkeeping); then, if present, **executes** your `state_restore_action` in the
   environment without adding it to `messages`; then **executes** your `recovery_action` in
   the environment and inserts the action/observation pair at `insert_at`, tagged with a
   provenance marker (`extra.intervention`) that the LLM never sees; on the submit hook,
   `block_submission=True` cancels the pending submission and the main loop continues;
3. **on failure** (`error` set or exception) — rolls the message list back to the
   pre-run snapshot and ignores all directives. One broken intervener can never corrupt
   the main trajectory;
4. **accounts** your `model_cost` into the reported cost without consuming the main
   agent's `cost_limit`, and records everything into per-intervener stats and trace files
   (`<traj>.subagent_NN.<name>.json`).

---

## 5. Complete examples

### 5.1 Rule-based intervener (no LLM)

```python
# src/minisweagent/subagents/loop_detector/subagent.py
from collections import Counter

from minisweagent.subagents.base import (
    SubAgent, SubAgentContext, SubAgentOutcome, register_subagent,
)


@register_subagent("loop_detector")
class LoopDetectorSubAgent(SubAgent):
    """π: every `interval_steps` steps · D: repeated-command heuristic · G: corrective guidance."""

    hooks = ("step",)

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        # Non-framework YAML keys (window, threshold) arrive in `config`, not as kwargs.
        self.window = int(self.config.get("window", 5))
        self.threshold = int(self.config.get("threshold", 3))

    def observe(self, context: SubAgentContext) -> SubAgentOutcome:
        # --- D: diagnose over the recent command window ---
        commands = [
            action.get("command", "").strip()
            for msg in context.messages
            for action in msg.get("extra", {}).get("actions", [])
            if action.get("command", "").strip()
        ]
        counts = Counter(commands[-self.window:])
        most_common_cmd, freq = counts.most_common(1)[0] if counts else ("", 0)

        if freq < self.threshold:
            return SubAgentOutcome()  # d_t = 0: no intervention

        # --- G: emit corrective guidance ---
        return SubAgentOutcome(
            rationale=f"Command repeated {freq} times: {most_common_cmd[:80]}",
            recovery_action="echo '[loop_detector] Repeated command detected; try a different approach.'",
            recovery_thought="This command keeps repeating without progress; let me step back and try a different approach.",
            extra={"repeated_command": most_common_cmd, "frequency": freq},
        )
```

File layout (the `__init__.py` re-export enables lazy loading by short name):

```
src/minisweagent/subagents/loop_detector/
├── __init__.py        # from .subagent import LoopDetectorSubAgent
└── subagent.py
```

### 5.2 LLM-based intervener

Every model class expects each response to carry a tool call (or action), so the judge
answers through a small **tool bundle** declared on the class — `_build_model()` then
defaults the judge model to `multi_tool_litellm` with that bundle (see
[`interfaces.md` §3.3](interfaces.md)). A plain-text verdict would be rejected as a format
error.

```python
# src/minisweagent/subagents/progress_checker/subagent.py
import json
from typing import Any

from jinja2 import Template
from pydantic import BaseModel, Field

from minisweagent.exceptions import FormatError
from minisweagent.subagents.base import (
    LLMSubAgent, SubAgentOutcome, register_subagent,
)
from minisweagent.utils.trajectory import collect_completed_steps

REPORT_PROGRESS_TOOL = {
    "type": "function",
    "function": {
        "name": "report_progress",
        "description": "Report whether the coding agent is going in circles.",
        "parameters": {
            "type": "object",
            "properties": {
                "stalled": {"type": "boolean", "description": "True if the recent steps made no progress."},
                "reason": {"type": "string", "description": "Brief evidence for the verdict."},
            },
            "required": ["stalled", "reason"],
        },
    },
}


def parse_report_progress(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Turn the judge's tool call into one action dict; a FormatError asks the model to retry."""
    try:
        (tool_call,) = tool_calls
        if tool_call.function.name != "report_progress":
            raise ValueError(f"unknown tool {tool_call.function.name!r}")
        args = json.loads(tool_call.function.arguments)
        return [{"stalled": bool(args["stalled"]), "reason": str(args.get("reason", ""))}]
    except Exception as e:
        content = Template(format_error_template).render(error=f"Call `report_progress` exactly once ({e}).")
        raise FormatError({"role": "user", "content": content, "extra": {"interrupt_type": "FormatError"}})


class ProgressCheckerConfig(BaseModel):
    last_k_steps: int = 5
    model: dict[str, Any] = Field(default_factory=dict)


@register_subagent("progress_checker")
class ProgressCheckerSubAgent(LLMSubAgent):
    """π: interval · D: LLM judges whether recent steps made progress · G: redirecting guidance."""

    config_class = ProgressCheckerConfig
    default_tool_bundle = "progress_checker"
    tool_bundle_tools = (REPORT_PROGRESS_TOOL,)
    tool_bundle_parser = parse_report_progress
    tool_bundle_format_error_template = "Progress checker tool call error: {{error}}"
    hooks = ("step",)

    def _run(self, messages, *, submission=None, template_vars=None) -> dict[str, Any]:
        result = {"model_cost": 0.0, "model_called": False, "stalled": False,
                  "rationale": "", "recovery_action": "", "recovery_thought": "", "error": ""}
        if self.model is None:          # no judge model configured: no-op
            return result

        window = collect_completed_steps(messages)[-self.config.last_k_steps:]
        if not window:
            return result

        steps_text = "\n".join(
            f"Step {i}: {s['messages'][0].get('content', '')[:200]}"
            for i, s in enumerate(window)
        )
        review_messages = [
            self.model.format_message(role="system", content="You review a coding agent's progress."),
            self.model.format_message(
                role="user",
                content=f"Recent steps:\n{steps_text}\n\n"
                        f"Call `report_progress` with stalled=true if the agent is going in circles.",
            ),
        ]

        try:
            response = self.model.query(review_messages)        # --- D ---
            result["model_called"] = True
            result["model_cost"] = response.get("extra", {}).get("cost", 0.0)
            verdict = response["extra"]["actions"][0]           # parsed by parse_report_progress
            if verdict["stalled"]:                              # d_t = 1
                result["stalled"] = True
                result["rationale"] = verdict["reason"]         # e_t
                result["recovery_action"] = (                   # --- G ---
                    "echo '[progress_checker] Re-examine your plan before continuing.'"
                )
                result["recovery_thought"] = (                  # first-person THOUGHT, agent's voice
                    "I seem to be going in circles; let me re-examine my plan before continuing."
                )
        except Exception as e:
            result["error"] = str(e)    # keep the partial model_cost reported

        return result

    def _to_outcome(self, result: dict) -> SubAgentOutcome:
        return SubAgentOutcome(
            model_cost=result["model_cost"],
            model_called=result["model_called"],
            error=result["error"],
            rationale=result["rationale"],
            recovery_action=result["recovery_action"],
            recovery_thought=result["recovery_thought"],
            extra={"stalled": result["stalled"]},
        )
```

> The built-in interveners follow the same pattern with richer bundles (see their
> `tools.py`), and additionally retry on `FormatError` up to `max_attempts` times instead of
> failing the run on the first malformed answer.

### 5.3 Event-triggered submit-hook intervener

```python
@register_subagent("empty_patch_guard")
class EmptyPatchGuardSubAgent(SubAgent):
    hooks = ("submit",)                      # π: pre-submission event

    def should_run(self, context) -> bool:   # π refinement: only for empty patches
        if not super().should_run(context):
            return False
        return not (context.submission or "").strip()

    def observe(self, context) -> SubAgentOutcome:    # D is implied by π here
        return SubAgentOutcome(                       # G: block + corrective command
            block_submission=True,
            rationale="Submission is empty",
            recovery_action="git diff HEAD  # confirm your changes exist first",
            recovery_thought="Before submitting, let me confirm my changes actually exist in the working tree.",
        )
```

---

## 6. Registering and enabling your intervener

### 6.1 Registration — two paths, no built-in code changes

**Decorator** (recommended for in-tree interveners): `@register_subagent("my_name")`,
then reference it as `type: my_name`. Resolution order: registry → dotted path → lazy
import of `minisweagent.subagents.<name>`.

**Dotted path** (recommended for external/experimental interveners): no registration at
all —

```yaml
subagents:
  - type: my_package.monitors.LoopDetectorSubAgent
```

### 6.2 Enabling in a config file

Append a block to `agent.subagents` (the list order **is** the dispatch order 𝒞):

```yaml
agent:
  subagent_model:                 # shared judge-model defaults for all LLM interveners
    model_class: multi_tool_litellm
    model_name: "openai/qwen3.6-27b"
    model_kwargs:
      api_base: "http://127.0.0.1:8888/v1"
      drop_params: true
      temperature: 0.0

  subagents:
    - type: goal_maintainer       # built-ins
      interval_steps: 10
      last_k_steps: 10
    - type: traj_reducer
      interval_steps: 8
    - type: patch_reviewer
      last_k_steps: 6

    - type: loop_detector         # custom, registered short name
      interval_steps: 3
      window: 5
      threshold: 3

    - type: my_package.monitors.ProgressCheckerSubAgent   # custom, dotted path
      interval_steps: 5
      last_k_steps: 5
      model:                      # overrides merged on top of subagent_model
        model_kwargs:
          temperature: 0.2
```

Framework keys consumed by the host (everything else becomes your intervener's `config`):

| Key | Type | Meaning |
|---|---|---|
| `type` | `str` | Registered short name or dotted path — **required** |
| `name` | `str` | Display name; defaults to the last segment of `type` |
| `enabled` | `bool` | Skip when `false`; default `true` |
| `interval_steps` | `int` | π: fire every N steps (`step` hook only); default `1` |
| `hooks` | `list[str]` | π: override the class-level control points |

Disable configured interveners without editing the list (used by the RQ2 ablations):

```yaml
agent:
  disabled_subagents: [traj_reducer]    # by name or by type
```

or on the command line: `-c 'agent.disabled_subagents=["traj_reducer"]'`.

---

## 7. Built-in interveners as references

| `type` | Defect | π | D | G / T |
|---|---|---|---|---|
| `traj_reducer` | Redundant exploration | interval | LLM judge over last `last_k_steps` steps | prune redundant steps in place; a follow-up restore phase runs `restore_state` when a contiguous drop modified files |
| `goal_maintainer` | Goal drift | interval | LLM progress check + deviation-point location | roll back + inject redirecting action; a follow-up restore phase runs `restore_state` when rolled-back steps modified files |
| `patch_reviewer` | Unvalidated submission | pre-submission event | LLM patch/history review | block submission + inject validation command; a follow-up restore phase runs `restore_state` when deleted trailing steps modified files |

Source: `src/minisweagent/subagents/<name>/{subagent,tools}.py` for logic and structured tool
bundles; prompt templates live in `src/minisweagent/prompts/<name>.yaml`.
