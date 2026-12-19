<div align="center">

<h1>🧭 PROCPILOT</h1>

<h3>Runtime Process Intervention for Coding Agents</h3>

<p>
  <em>Monitor · Diagnose · Remediate — while the trajectory is still being rolled out.</em>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://github.com/SWE-agent/mini-swe-agent"><img src="https://img.shields.io/badge/built%20on-mini--SWE--agent-orange.svg" alt="Built on mini-SWE-agent"></a>
  <a href="https://www.swebench.com/"><img src="https://img.shields.io/badge/benchmark-SWE--bench-8A2BE2.svg" alt="SWE-bench"></a>
</p>

<p>
  <a href="docs/reproduction.md">📊 Reproduce the Paper</a> |
  <a href="docs/interfaces.md">🔌 Design &amp; Interfaces</a> |
  <a href="docs/adding-subagents.md">🧩 Add an Intervener</a> |
  <a href="docs/prompts.md">📝 Prompts</a> |
  <a href="assets/ProcPilot_Appendix.pdf">📎 Appendix</a>
</p>

</div>

<div align="center">

![Overview of PROCPILOT](assets/overview.png)

</div>

---

## 💡 Why PROCPILOT?

LLM-based coding agents are reshaping automated software engineering. Unlike
traditional single-turn code completion or function-level generation, coding agents
perform multi-turn interactions within real-world repositories: retrieving context,
modifying files, executing commands, and iteratively refining solutions to complete
repository-level tasks such as bug fixing and feature implementation. The core
characteristic of such agents is **long-horizon autonomous execution**, where an agent
translates a natural-language task into a sequence of interdependent actions within a
continuously evolving workspace.

However, repository-level SE tasks are characterized by **sparse feedback** (a reliable
correctness signal arrives only after the complete patch is executed against the test
suite), **strong state dependence**, and **long-chain decision-making**. These
characteristics make agents prone to **process defects**:

- **Redundant exploration** — repeatedly searching or revisiting irrelevant parts of
  the codebase, consuming the context window and introducing noise.
- **Goal drift** — incorrect assumptions formed early in execution persist and steer
  subsequent code search and modification away from the original task.
- **Unvalidated submission** — delivering locally plausible changes whose side effects
  are difficult to detect without test execution.

These process defects not only affect the success of individual tasks, but also reduce
the value of training data for coding agents. Even when the final patch passes the
tests, process defects can contaminate trajectories, undermining the supervision signal
used for training. As coding agents take on more SE work, human involvement is
increasingly shifting from direct code authoring to **supervising the agentic
development process**. However, manual process intervention requires continuous human
attention and is difficult to scale.

**PROCPILOT automates and scales process intervention.** It introduces pluggable
intervention-oriented sub-agents, termed **interveners**, which monitor agent rollouts
and intervene when process defects arise. Each intervener operationalizes a
triggering–diagnosis–remediation loop, applying corrections as direct trajectory edits
that preserve the rollout as a valid single-agent trajectory — compatible with both
inference and training.

## 🔭 The Framework

Each intervener is formalized as a four-tuple **C = (π, 𝒟, 𝒢, 𝒯)** forming a closed
loop (see the overview figure above):

| Component | Question it answers | Mechanism |
|---|---|---|
| **π — Trigger policy** | *When* should the rollout be inspected? | Interval-based (every N steps) or event-based (e.g. pre-submission, or custom conditions such as a context threshold via `should_run()`) |
| **𝒟 — State diagnosis** | *Is* the target defect present? | Inspects the recent trajectory window; returns a verdict + supporting evidence |
| **𝒢 — Remediation generation** | *What* edit fixes it? | Produces a trajectory-edit instruction in the main agent's own action space |
| **𝒯 — State transition** | *How* does the agent resume? | Applies the edit — compress, roll back, inject guidance, or block — and restores workspace state so the repository aligns with the edited trajectory |

When several interveners fire at the same control point, they run sequentially in
configured order, each operating on the state produced by the previous one.

## 🧩 Built-in Interveners

PROCPILOT instantiates three interveners targeting three prevalent process defects
identified by prior empirical studies of coding agent trajectories:

<table>
  <tr>
    <th align="left">Intervener</th>
    <th align="left">Target defect</th>
    <th align="left">π</th>
    <th align="left">What it does</th>
  </tr>
  <tr>
    <td><b><code>TrajReducer</code></b></td>
    <td>Redundant exploration</td>
    <td>every N steps</td>
    <td>An LLM judge identifies steps that are redundant w.r.t. the current execution state; they are pruned while task-relevant findings, attempted edits, observed failures, and useful constraints are preserved.</td>
  </tr>
  <tr>
    <td><b><code>GoalMaintainer</code></b></td>
    <td>Goal drift</td>
    <td>every N steps</td>
    <td>Checks whether recent steps still reflect valid task-solving progress; on drift, locates the deviation point, rolls the trajectory back, and injects a redirecting action.</td>
  </tr>
  <tr>
    <td><b><code>PatchReviewer</code></b></td>
    <td>Unvalidated submission</td>
    <td>pre-submission event</td>
    <td>Reviews the submitted patch against the recent history; on a validation gap, blocks the submission and injects a validation command tailored to the gap.</td>
  </tr>
</table>

## ✨ Key Properties

PROCPILOT's remediation is designed to satisfy three requirements:

- **❶ Effective remediation** — Corrections are applied as direct trajectory edits
  rather than appended prompts. Prompt-level corrections depend on the
  instruction-following of the agent, which can be brittle over long horizons (the
  agent may acknowledge the feedback but continue along the same faulty path). Direct
  editing makes remediation enforceable.
- **❷ Natural remediation (trainability)** — Interventions preserve the rollout as a
  valid single-agent trajectory, compatible with the format used for training and
  inference. No auxiliary intervener messages are inserted; corrections stay in the
  main agent's native action space, avoiding train–test mismatch.
- **❸ State consistency** — When trajectory edits delete steps that changed the
  repository, PROCPILOT silently restores the workspace so the actual repository state
  remains aligned with the edited trajectory. The agent never sees a command that
  undoes steps it no longer remembers.

Additional engineering properties:

- **Action-space preserving** — Interventions are plain bash commands interpreted by the
  same rollout interface; trajectories sampled under PROCPILOT stay drop-in compatible
  with vanilla mini-SWE-agent scaffolds, at inference time *and* as SFT data.
- **Modular & declarative** — Interveners are pluggable subagents enabled/ordered/tuned
  entirely from YAML; add your own without touching framework code
  ([guide](docs/adding-subagents.md)).
- **Fault-isolated** — Every intervener run is snapshotted; a crashing intervener is
  rolled back and can never corrupt the main trajectory.
- **Budget-isolated** — Intervener LLM spend is reported but never consumes the main
  agent's cost limit.
- **Fully observable** — Each instance saves the corrected trajectory, the raw
  (pre-intervention) trajectory, and a per-intervener trace of every diagnosis and
  remediation.

## 🚀 Quick Start

```bash
conda create -n mini python=3.12 -y && conda activate mini
pip install -e .

# Point the configs at any OpenAI-compatible endpoint (e.g. a local vLLM server),
# then run PROCPILOT on SWE-bench Verified:
export OPENAI_API_KEY="..."
mini-extra procpilot-swebench \
  --config configs/local_traj.yaml \
  --config model.model_name="openai/<your-model>" \
  --config agent.subagent_model.model_name="openai/<your-model>" \
  --output runs/procpilot --subset verified --split test --workers 8
```

Each instance directory will contain the controlled trajectory (`*.json`), the raw
uncontrolled history (`*.raw_main_agent.json`), and per-intervener traces
(`*.subagent_NN.<name>.json`). Disable any intervener with
`-c 'agent.disabled_subagents=["traj_reducer"]'`.

## 📊 Experiments

PROCPILOT is evaluated with two open-source models, **Devstral-Small-24B** and
**Qwen3.6-27B**, as well as two frontier closed-source models, **GPT-5.4** and
**Claude-4.6-Sonnet**.

| RQ | Question | Benchmark(s) |
|---|---|---|
| **RQ1** Effectiveness | Does PROCPILOT improve inference-time performance? | SWE-bench Verified, SWE-bench Pro |
| **RQ2** Ablation | How much do the key components contribute? | SWE-bench Verified, SWE-bench Pro |
| **RQ3** Training Utility | Do trajectories sampled under PROCPILOT train better coding agents? | SWE-smith → Qwen3-4B/8B/14B |

The [supplementary material](assets/ProcPilot_Appendix.pdf) additionally evaluates
generalization to out-of-distribution tasks on NoCode-bench Verified, covering both
PROCPILOT at inference time and the trained student models.

Full reproduction instructions in [`docs/reproduction.md`](docs/reproduction.md):

| RQ | Driver |
|---|---|
| **RQ1** Effectiveness | `scripts/run_swebench_verified.sh`, `scripts/run_pro.sh`, `scripts/run_closed_source.sh` |
| **RQ2** Ablation | `scripts/ablation.sh` |
| **RQ3** Training Utility | `scripts/sample_smith.sh`, `scripts/build_sft_dataset.sh`, `scripts/rollout_xml.sh` |

## 📁 Repository Layout

<details>
<summary>Click to expand</summary>

```
configs/                       Experiment configs for every RQ (no credentials inside)
scripts/                       One-command experiment drivers (see scripts/README.md)
src/minisweagent/
  agents/procPilot.py          ProcPilotAgent — the host agent with intervener dispatch
  subagents/
    base.py                    Intervener protocol: SubAgent, LLMSubAgent, registry
    traj_reducer/              Built-in intervener: redundant exploration (TrajReducer)
    goal_maintainer/           Built-in intervener: goal drift (GoalMaintainer)
    patch_reviewer/            Built-in intervener: unvalidated submission (PatchReviewer)
    state_restore.py           Shared follow-up phase that restores repository state
    stats.py                   Batch-level intervener statistics
  prompts/                     Prompt templates, one YAML file per intervener stage
  models/                      Model backends, incl. multi_tool_litellm for intervener tool bundles
  run/benchmarks/              Batch runners (procpilot_swebench, ablation runners, procpilot_ncbench, …)
  config/, environments/, utils/, …   Upstream mini-SWE-agent modules
src/trajs_transform/           Trajectory → SFT dataset tooling
analysis/
  analyze_mini_trajs.py        #Turns / #Input / #Output statistics over trajectory dirs
  analyze_training_tokens.py   Training-token counts of a generated SFT dataset
  resolved_vs_trajectories.py  Plot of % Resolved vs. number of training trajectories
tests/                         Unit tests for ProcPilotAgent, interveners, and models
docs/                          Documentation (see below)
assets/                        Overview figure and supplementary material (ProcPilot_Appendix.pdf)
swebenchpro_100.jsonl                     100-instance SWE-bench Pro subset (RQ1, RQ2)
swe_smith_6000_instance_ids.txt           6k SWE-smith instances for teacher rollouts (RQ3)
swe_smith_trained_4226_instance_ids.txt   4,226 instances in the final training set (RQ3)
```

</details>

## 📚 Documentation

| Document | Content |
|---|---|
| [`docs/reproduction.md`](docs/reproduction.md) | Step-by-step reproduction of RQ1–RQ3 |
| [`docs/interfaces.md`](docs/interfaces.md) | How π/𝒟/𝒢/𝒯 map onto the host ↔ intervener interfaces |
| [`docs/adding-subagents.md`](docs/adding-subagents.md) | Tutorial: implement your own intervener |
| [`docs/prompts.md`](docs/prompts.md) | Prompt templates used by the agent and interveners |
| [`README_minisweagent.md`](README_minisweagent.md) | Upstream mini-SWE-agent documentation |


## 🙏 Acknowledgements

PROCPILOT builds on [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) by the
SWE-agent team, and evaluates on
[SWE-bench](https://www.swebench.com/) / [SWE-smith](https://swesmith.com/) /
[SWE-bench Pro](https://github.com/scaleapi/SWE-bench_Pro-os).
Licensed under the [MIT License](LICENSE.md).
