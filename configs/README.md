# Experiment Configs

These configs intentionally do not contain API keys. Set provider credentials in
the environment before launching an experiment, for example:

```bash
export OPENAI_API_KEY="..."
```

The `local_traj*.yaml` and `procpilot_ncbench.yaml` configs enable the preset
`goal_maintainer`, `traj_reducer`, and `patch_reviewer` subagents through
`agent.subagents`. When one of them deletes a contiguous suffix of steps, a follow-up
restore phase asks the same model whether those steps changed repository files; if so,
it answers with the shared `restore_state` tool and one bash command that the host
executes silently (not in the main trajectory) before any visible recovery command.
