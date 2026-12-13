"""Generate one YAML per (dataset x model x setup x label_mode x seed).

    uv run python scripts/gen_configs.py            # (re)write configs/generated/
    uv run python scripts/gen_configs.py --check    # exit 1 if committed configs are stale

To add a model: add its params to MODEL_PARAMS below, re-run, and commit the YAMLs.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ids_shortcuts.config import RunConfig, dump_config  # noqa: E402

BASE = ROOT / "configs" / "_base.yaml"
OUT = ROOT / "configs" / "generated"

DATASETS = ("synthetic", "cicids2017")
SETUPS = ("random", "temporal", "shortcut_removal")  # cross_dataset: phase 5
LABEL_MODES = ("binary", "multiclass")
SEEDS = (0, 1, 2)

# Combinations that are meaningless and therefore not generated.
# cicids2017 temporal multiclass: DoS/BruteForce exist only Tue-Wed, and every Thu-Fri
# attack family is unseen in train, so BENIGN is the only class shared by train and
# test (docs/data.md#temporal-split-on-cic-ids2017). Use binary for temporal.
SKIP: set[tuple[str, str, str]] = {("cicids2017", "temporal", "multiclass")}

# Models restricted to some label modes. The benign-only autoencoder is an anomaly detector:
# it can't tell attack types apart, so multiclass runs would not mean anything.
MODEL_LABEL_MODES: dict[str, tuple[str, ...]] = {"autoencoder": ("binary",)}

# Default (pre-HPO) hyperparameters per model. HPO (issue #3) searches around these.
MODEL_PARAMS: dict[str, dict] = {
    "dummy_majority": {},
    "dummy_stratified": {},
    "xgb": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
    "mlp": {
        "hidden_sizes": [128, 64],
        "dropout": 0.2,
        "lr": 0.003,
        "batch_size": 1024,
        "max_epochs": 50,
        "patience": 5,
    },
    "cnn1d": {
        "channels": [32, 64],
        "kernel_size": 3,
        "hidden_size": 128,
        "dropout": 0.2,
        "lr": 0.003,
        "batch_size": 1024,
        "max_epochs": 50,
        "patience": 5,
        "amp": True,
    },
    "ft_transformer": {
        "d_token": 64,
        "n_blocks": 3,
        "n_heads": 8,
        "ffn_factor": 1.3333,
        "attention_dropout": 0.2,
        "ffn_dropout": 0.1,
        "lr": 0.001,
        "weight_decay": 1.0e-5,
        "batch_size": 1024,
        "max_epochs": 50,
        "patience": 5,
        "amp": True,
    },
    "autoencoder": {
        "hidden_sizes": [64, 16],
        "dropout": 0.0,
        "lr": 0.001,
        "batch_size": 1024,
        "max_epochs": 50,
        "patience": 5,
        "amp": True,
    },
}


def build_all() -> dict[Path, str]:
    base = yaml.safe_load(BASE.read_text())
    files: dict[Path, str] = {}
    for dataset in DATASETS:
        for model, params in MODEL_PARAMS.items():
            for setup in SETUPS:
                for mode in MODEL_LABEL_MODES.get(model, LABEL_MODES):
                    if (dataset, setup, mode) in SKIP:
                        continue
                    for seed in SEEDS:
                        raw = {
                            **base,
                            "model": {"name": model, "params": params},
                            "data": {
                                **base.get("data", {}),
                                "dataset": dataset,
                                "setup": setup,
                                "label_mode": mode,
                            },
                            "seed": seed,
                        }
                        cfg = RunConfig.model_validate(raw)
                        path = OUT / dataset / f"{model}_{setup}_{mode}_seed{seed}.yaml"
                        files[path] = dump_config(cfg)
    return files


def main(check: bool = typer.Option(False, help="Fail if configs/generated is out of date")):
    files = build_all()
    if check:
        existing = {p for p in OUT.rglob("*.yaml")}
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        extra = existing - set(files)
        if stale or extra:
            typer.echo(f"stale: {len(stale)}, extra: {len(extra)}. Run scripts/gen_configs.py")
            raise typer.Exit(1)
        typer.echo(f"configs up to date ({len(files)} files)")
        return
    if OUT.exists():
        shutil.rmtree(OUT)
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    typer.echo(f"wrote {len(files)} configs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    typer.run(main)
