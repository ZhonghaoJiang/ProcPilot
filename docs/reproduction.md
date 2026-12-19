# Reproducing the Experiments (RQ1–RQ3)

This document describes how to reproduce the three research questions (RQs) of the paper.
For an overview of PROCPILOT and its process-intervention framework, see the
[main README](../README.md).

---

## 1. Repository Layout

```
configs/                       Experiment configs (no credentials inside)
  local_traj.yaml              PROCPILOT on SWE-bench Verified (RQ1)
  swebench.yaml                Vanilla mini-SWE-agent on SWE-bench Verified (RQ1 baseline)
  local_traj_pro.yaml          PROCPILOT on SWE-bench Pro (RQ1)
  swebenchpro.yaml             Vanilla mini-SWE-agent on SWE-bench Pro (RQ1 baseline)
  local_traj_smith.yaml        PROCPILOT rollouts on SWE-smith (RQ3)
  smith.yaml                   Vanilla rollouts on SWE-smith (RQ3 baseline)
  eval_train_xml.yaml          Evaluating trained student models on SWE-bench Verified (RQ3)
  swebenchpro_xml.yaml         Evaluating trained student models on SWE-bench Pro (RQ3)
scripts/                       One-command experiment drivers (see scripts/README.md)
  run_swebench_verified.sh     RQ1: PROCPILOT vs. vanilla on SWE-bench Verified
  run_pro.sh                   RQ1: PROCPILOT vs. vanilla on SWE-bench Pro
  run_closed_source.sh       RQ1: Claude Sonnet 4.6 and GPT-5.4 on Verified and Pro
  ablation.sh                  RQ2: five paper ablations on Verified and Pro
  sample_smith.sh              RQ3: PROCPILOT vs. vanilla teacher rollouts on 6k SWE-smith instances
  build_sft_dataset.sh         RQ3: rejection sampling → SFT-ready JSONL
  rollout_xml.sh               RQ3: serve a trained checkpoint with vLLM and evaluate it
src/minisweagent/
  agents/procPilot.py          ProcPilotAgent (host agent with subagent dispatch)
  subagents/                   Subagent framework + the three built-in interveners
  prompts/                     Intervener prompt templates, one YAML file per stage
  run/benchmarks/              Batch runners for SWE-bench-style evaluations
src/trajs_transform/           Trajectory → SFT dataset tooling (RQ3)
analysis/                      #Turns / #Input / #Output statistics over trajectory dirs
swebenchpro_100.jsonl          The 100-instance SWE-bench Pro subset (RQ1, RQ2)
swe_smith_6000_instance_ids.txt           The 6k SWE-smith instances used for teacher rollouts (RQ3)
swe_smith_trained_4226_instance_ids.txt   The 4,226 instances in the final PROCPILOT training set (RQ3)
```

---

## 2. Setup

### 2.1 Installation

```bash
conda create -n mini python=3.12 -y
conda activate mini
pip install -e .
pip install swebench swesmith
```

Docker must be available: all benchmark environments run with `environment_class: docker`.

### 2.2 Serving the models

All experiments talk to an OpenAI-compatible endpoint. The configs default to
`http://127.0.0.1:8888/v1`; both the endpoint and the model name can be overridden with
`--config` flags (the scripts already do this).

The paper uses **Devstral-Small-24B** and **Qwen3.6-27B** as main-agent / teacher models,
each served with vLLM on 4×H100:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Devstral-Small-2507 \
  --served-model-name devstral-small-24b \
  --tensor-parallel-size 4 \
  --port 8888 \
  --enable-auto-tool-choice --tool-call-parser mistral
```

### 2.3 Credentials and runtime flags

Configs and scripts intentionally contain no API keys. Export them before launching:

```bash
export OPENAI_API_KEY="..."           # any non-empty value works for a local vLLM server
export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3
```


### 2.4 Computing the metrics

- **Resolved% / Empty%** — run the official harness of each benchmark on the `preds.json`
  produced in every output directory. For SWE-bench-style benchmarks:

  ```bash
  python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-Bench_Verified \
    --predictions_path <output_dir>/preds.json \
    --run_id <run_id> --max_workers 12
  ```

  Reports land in `logs/run_evaluation/<run_id>/` (this layout is also what the RQ3
  dataset tooling consumes). Empty% is the fraction of instances whose prediction patch is
  empty.

- **#Turns / #Input / #Output** — aggregate over a trajectory directory:

  ```bash
  python analysis/analyze_mini_trajs.py -t <output_dir> -o <stats_dir>
  ```

  This writes `<name>.traj_stats.jsonl` (per instance) and `<name>.summary.json`
  (mean/median over turns, input tokens, output tokens). The paper's Table II
  counts input and output tokens from both the main agent and all intervener LLM
  calls; the current analyzer reads only the saved main trajectory, so its token
  totals are not sufficient to reproduce those columns.

---

## 3. RQ1 — Effectiveness

Does **PROCPILOT** achieve stronger inference-time performance?

RQ1 evaluates PROCPILOT against vanilla mini-SWE-agent on two benchmarks:
**SWE-bench Verified** and **SWE-bench Pro**.

For RQ1, each benchmark entry point allows three total instance attempts
(`--max-retries 3`, including the first run). Formatting and runtime failures
within an individual model call are separately capped by
`MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3`.

### 3.1 SWE-bench Verified

```bash
# Default open model
bash scripts/run_swebench_verified.sh

# Closed models (each command runs Verified and Pro)
bash scripts/run_closed_source.sh
```

The closed model entries use LiteLLM model names
`anthropic/claude-sonnet-4-6` and `openai/gpt-5.4`; configure the corresponding
provider credentials and endpoint before running them. Each model produces two
prediction sets:

```
swebench_verified/<MODEL_TAG>/procpilot/   # PROCPILOT
swebench_verified/<MODEL_TAG>/ori/         # vanilla mini-SWE-agent baseline
```

### 3.2 SWE-bench Pro

The paper samples 100 instances from the 731-instance SWE-bench Pro set, stratified
by repository. The repository includes that subset as `swebenchpro_100.jsonl`; run:

```bash
bash scripts/run_pro.sh
```

This compares PROCPILOT (`configs/local_traj_pro.yaml`) against vanilla mini-SWE-agent
(`configs/swebenchpro.yaml`) under `swepro/<MODEL_TAG>/{procpilot,ori}`.

Score both Verified and Pro runs with the SWE-bench harness and the trajectory statistics
tool from Section 2.4.

---

## 4. RQ2 — Ablation

How do the key components of **PROCPILOT** contribute to its overall effectiveness?

The paper tests five ablations with Devstral-Small-24B on Verified and Pro: without
Remediation Generation, without State Transition, and without each of the three
interveners. The entry point runs these variants on both benchmark subsets:

```bash
# Runs the five paper variants on SWE-bench Verified and SWE-bench Pro
bash scripts/ablation.sh
```

The intervener variants disable one intervener via `agent.disabled_subagents`. The other
two use dedicated runners: `mini-extra procpilot-swebench-text-guidance` (w/o Remediation
Generation: the intervener's rationale is shown as guidance text; no recovery command,
step deletion, or repository restore is applied) and `mini-extra procpilot-swebench-no-restore`
(w/o State Transition: the repository-restore command is never executed).

The script sets `HF_DATASETS_OFFLINE=1` and `HF_HUB_OFFLINE=1`, so the SWE-bench Verified
dataset must already be in the local Hugging Face cache (e.g. from an RQ1 run).

Outputs land in `ablation/<MODEL_TAG>/{verified,pro}/<variant>/`. Score them with the
SWE-bench harness as in Section 2.4.

---

## 5. RQ3 — Training Utility

How effective are the trajectories sampled under **PROCPILOT** for training coding agents?

The paper's controlled comparison keeps the teacher model, the 6k-instance SWE-smith
task set, and rejection sampling identical while comparing PROCPILOT with vanilla
rollouts. The final 4.2k-trajectory result combines successful trajectories from both
teacher models and deduplicates them by instance.

### 5.1 Sample teacher trajectories on SWE-smith (6k instances)

```bash
# Samples PROCPILOT and vanilla rollouts with one teacher (default: devstral-small-24b)
bash scripts/sample_smith.sh

# Second teacher
MODEL_TAG=qwen3.6-27b bash scripts/sample_smith.sh
```

Outputs land in `sample_smith/<MODEL_TAG>/{procpilot,ori}`, which is where
`scripts/build_sft_dataset.sh` reads from. For one teacher, the script runs:

```bash
# PROCPILOT rollouts
mini-extra procpilot-swebench \
  --config configs/local_traj_smith.yaml \
  --config model.model_name="openai/devstral-small-24b" \
  --config agent.subagent_model.model_name="openai/devstral-small-24b" \
  --output sample_smith/devstral-small-24b/procpilot \
  --subset smith --split train --slice 0:6000 --shuffle \
  --max-retries 3 --no-fallback-default-agent --workers 40

# Vanilla rollouts (same 6k instances: identical --slice/--shuffle ordering)
mini-extra swebench \
  --config configs/smith.yaml \
  --config model.model_name="openai/devstral-small-24b" \
  --output sample_smith/devstral-small-24b/ori \
  --subset smith --split train --slice 0:6000 --shuffle \
  --max-retries 3 --workers 40
```

`--subset smith` resolves to `SWE-bench/SWE-smith-py`; `--shuffle` is deterministic, so both
settings see the same random 6k subset. The instance IDs of that subset, as used in the
paper, are listed in [`swe_smith_6000_instance_ids.txt`](../swe_smith_6000_instance_ids.txt)
(one ID per line, 6,000 lines).

The paper samples with both Devstral-Small-24B and Qwen3.6-27B. Run the script once per
teacher, convert each resolved set, then merge the
successful records and deduplicate by `instance_id` to obtain the reported 4.2k
PROCPILOT training set. The current repository does not provide a merge/dedup driver,
so the one-teacher command above is only an intermediate data-collection step.

The instance IDs of the final training set are listed in
[`swe_smith_trained_4226_instance_ids.txt`](../swe_smith_trained_4226_instance_ids.txt)
(one ID per line, 4,226 lines; every ID is also in the 6k list). Use it to check a rebuilt
dataset against the paper's, or to select the paper's training instances directly from the
merged records.

### 5.2 Rejection sampling → SFT dataset

Evaluate the rollouts with the SWE-bench harness (Section 2.4), then convert trajectories
to chat-format JSONL, keeping only resolved ones:

```bash
# Set TRAJ_VARIANT / EVAL_VARIANT at the top of the script first.
bash scripts/build_sft_dataset.sh
```

This calls `src/trajs_transform/generate_mini_trajs.py` and writes
`gen_dataset/<run_id>.xml.{jsonl,resolved.jsonl,unresolved.jsonl}` — the `resolved` file is
the rejection-sampled training set.

### 5.3 Fine-tune the student models

Full-parameter SFT of Qwen3-4B/8B/14B with
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) on 8×H100, with the recipe from
the paper: batch size 8, learning rate 5e-5, ≤3 epochs, context length 131,072, cosine
schedule, warmup ratio 0.1. Register `gen_dataset/*.resolved.jsonl` as a `sharegpt`-style
dataset in LLaMA-Factory and launch its standard `llamafactory-cli train` SFT pipeline with
these hyperparameters.

### 5.4 Evaluate the student models

Students are evaluated with the **vanilla** mini-SWE-agent scaffold:

```bash
# Put checkpoints under models/<tag> and list them in MODEL_TAGS, then:
bash scripts/rollout_xml.sh
```

The script serves each checkpoint with vLLM (`--tool-call-parser qwen3_coder`), runs
`mini-extra swebench --config configs/eval_train_xml.yaml --subset verified`, and tears the
server down between checkpoints. Decoding uses temperature 0.7 with up to 3 retries on
formatting/runtime sampling failures. Like `ablation.sh`, the script runs with
`HF_DATASETS_OFFLINE=1` / `HF_HUB_OFFLINE=1`, so the Verified dataset must be cached
locally beforehand.

The paper's TTS@8 results require eight rollouts per instance and DeepSeek V4-Flash
as the patch judge; `rollout_xml.sh` runs single-rollout evaluation only.
