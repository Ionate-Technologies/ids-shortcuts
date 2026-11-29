"""XGBoost baseline.

Notes for the implementer:
- Import xgboost at module top-level; if the 'xgb' extra is missing, the
  registry records this module as unavailable instead of crashing.
- Handle class imbalance (e.g. sample weights from train class frequencies) and
  document the choice in the class docstring.
- Use `self.seed` for random_state; set n_jobs so results are deterministic.
- Implement `feature_importance()` (gain), indexed by feature name.
- Multiclass: num_class = train.n_classes; binary: still return (n, 2).

STATUS: STUB. Owner: Chirag. Tracked in GitHub issue #1.
Implement by subclassing BaseModel (see models/base.py and CONTRIBUTING.md
"Adding a model"). tests/test_model_contract.py starts checking this model
automatically once `is_stub` is gone.
"""

from __future__ import annotations

from ids_shortcuts.models.base import StubModel
from ids_shortcuts.models.registry import register


@register("xgb")
class XGBoostModel(StubModel):
    owner = "Chirag"
    issue_hint = "See GitHub issue #1 and CONTRIBUTING.md#adding-a-model."
