# Experiment Scripts

The scripts resolve the repository root from their location under `scripts/`, so
they can be launched from any working directory.

Run them from the `mini` conda environment:

```bash
conda activate mini
```

Credentials are intentionally not stored in these files. Set provider keys in
the environment before launching, for example:

```bash
export OPENAI_API_KEY="..."
```

`run_swebench_verified.sh`, `run_pro.sh`, and `sample_smith.sh` read `MODEL_TAG` (and
optionally `MODEL_NAME`, default `openai/<MODEL_TAG>`) from the environment, for example:

```bash
MODEL_TAG=qwen3.6-27b bash scripts/sample_smith.sh
```

All other run settings are plain variables at the top of each script and are not read
from the environment, so edit them there. They include `WORKERS`, `SWEBENCHPRO_DATASET`,
`MODEL_TAG` (`ablation.sh`, `build_sft_dataset.sh`), `TRAJ_VARIANT` / `EVAL_VARIANT`
(`build_sft_dataset.sh`), and `MODEL_BASE_DIR`, `MODEL_TAGS`, `OUTPUT_BASE_DIR`, `PORT`
(`rollout_xml.sh`).
