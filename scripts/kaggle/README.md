# Running on Kaggle (free 2×T4)

Deep models (MLP, 1D-CNN, FT-Transformer, autoencoder) on full CIC-IDS2017 run on
Kaggle notebooks. Everything else is CPU-friendly locally.

## 1. One-time setup
- **Data:** nothing to upload. The corrected CIC-IDS2017 zip is public, so the notebook
  downloads and builds it itself (~1 min, needs Internet enabled in notebook settings).
  This avoids re-hosting the dataset (see [docs/data.md](../../docs/data.md#licence--citation)).
- **Code access:** the repo is private, so create a fine-grained GitHub token with
  read-only *Contents* access to `Ionate-Technologies/ids-shortcuts` and store it as a
  Kaggle **Secret** named `GH_TOKEN` (Add-ons → Secrets).

## 2. Notebook cells
```python
from kaggle_secrets import UserSecretsClient
import os, subprocess
tok = UserSecretsClient().get_secret("GH_TOKEN")
# Pin to a commit SHA for reproducibility; Kaggle's preinstalled CUDA torch is used.
subprocess.run(["pip", "install", "-q",
    f"ids-shortcuts[xgb] @ git+https://{tok}@github.com/Ionate-Technologies/ids-shortcuts.git@<COMMIT_SHA>"],
    check=True)
os.environ["IDS_DATA_DIR"] = "/kaggle/working/data_cache"
```

```python
# Configs and scripts aren't part of the installed package, so fetch the repo at the same SHA
subprocess.run(["git", "clone", "-q", f"https://{tok}@github.com/Ionate-Technologies/ids-shortcuts.git", "repo"], check=True)
subprocess.run(["git", "-C", "repo", "checkout", "-q", "<COMMIT_SHA>"], check=True)
subprocess.run(["python", "repo/scripts/build_cicids2017.py", "--download"], check=True)  # sha256-verified
subprocess.run(["python", "repo/run.py", "-c", "repo/configs/generated/cicids2017/mlp_temporal_binary_seed0.yaml",
                "--device", "cuda", "--output-dir", "/kaggle/working/results"], check=True)
```

## 3. Bring results back
Download `/kaggle/working/results/results.csv` and append its rows to
`results/results.csv` in a PR. `git_sha` in each row is the installed commit.
(`git_dirty` is read from the clone, so keep the clone untouched.)

Notes:
- `gpu_hours` is fit wall-clock time × 1 when `device` starts with `cuda`. Note in the PR if both T4s were used (DataParallel).
- Don't `pip install torch` on Kaggle; the preinstalled CUDA build is the one to use.
