"""Run configuration (pydantic v2). One YAML file = one run. Unknown keys are rejected."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelCfg(_Strict):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class DataCfg(_Strict):
    dataset: Literal["synthetic", "cicids2017", "unswnb15"] = "synthetic"
    setup: Literal["random", "temporal", "shortcut_removal", "cross_dataset"] = "random"
    # None -> binary for temporal (classes missing from train), multiclass otherwise.
    label_mode: Literal["binary", "multiclass"] | None = None
    val_frac: float = Field(0.1, gt=0, lt=0.5)
    # Overrides schema.SHORTCUT_CANDIDATES for shortcut_removal; for other setups,
    # these columns are dropped in addition to identifiers.
    drop_features: list[str] | None = None

    @model_validator(mode="after")
    def _default_label_mode(self) -> DataCfg:
        if self.label_mode is None:
            self.label_mode = "binary" if self.setup == "temporal" else "multiclass"
        return self


class HpoCfg(_Strict):
    # Same budget for every model. Unused until the HPO wrapper lands (issue #3).
    n_trials: int = Field(20, ge=0)
    metric: Literal["macro_f1"] = "macro_f1"
    timeout_min: float = Field(60, gt=0)


class EvalCfg(_Strict):
    fixed_recall: float = Field(0.95, gt=0, le=1)
    ece_bins: int = Field(15, ge=2)


class RunConfig(_Strict):
    model: ModelCfg
    data: DataCfg = Field(default_factory=DataCfg)
    seed: int = 0
    hpo: HpoCfg = Field(default_factory=HpoCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)
    output_dir: Path = Path("results")

    def hashable_dict(self) -> dict:
        """Everything that affects the result (output_dir excluded)."""
        return self.model_dump(mode="json", exclude={"output_dir"})


def load_config(path: str | Path) -> RunConfig:
    with open(path) as f:
        return RunConfig.model_validate(yaml.safe_load(f))


def dump_config(cfg: RunConfig, path: str | Path | None = None) -> str:
    text = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
    if path is not None:
        Path(path).write_text(text)
    return text
