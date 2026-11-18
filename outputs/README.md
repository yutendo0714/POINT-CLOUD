# outputs/ (git-ignored)

Generated artefacts. Nothing here is committed except this file.

| path | contents |
|---|---|
| `runs/<EXP-ID>/` | one directory per experiment: checkpoints, bitstreams, CSVs, figures |
| `logs/<area>/` | logs of tmux jobs (`*.log`) and their exit codes (`*.status`) |
| `wandb/` | local wandb files (`WANDB_DIR`) |
| `torch_extensions/` | JIT-compiled C++/CUDA extensions (`TORCH_EXTENSIONS_DIR`) |
| `tmp/` | scratch |

Results worth keeping are summarised in `docs/experiments/` / `docs/analysis/` and linked to their wandb run.
