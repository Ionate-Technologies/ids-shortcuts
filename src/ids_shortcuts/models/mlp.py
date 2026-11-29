"""Multi-layer perceptron (torch, CPU-runnable).

Notes for the implementer:
- Early stopping on validation macro-F1 (train.X_val / train.y_val).
- Class weighting in the loss from train class frequencies.
- Seed torch/numpy from `self.seed`; respect `self.device` ("cpu" | "cuda").
- Override save/load with torch.save of the state_dict + params if pickling is fragile.

STATUS: STUB. Owner: Chirag. Tracked in GitHub issue #2.
Implement by subclassing BaseModel (see models/base.py and CONTRIBUTING.md
"Adding a model"). tests/test_model_contract.py starts checking this model
automatically once `is_stub` is gone.
"""

from __future__ import annotations

from ids_shortcuts.models.base import StubModel
from ids_shortcuts.models.registry import register


@register("mlp")
class MLPModel(StubModel):
    owner = "Chirag"
    issue_hint = "See GitHub issue #2 and CONTRIBUTING.md#adding-a-model."
