"""1D-CNN over the feature vector treated as a sequence (torch).

STATUS: STUB. Owner: Devaansh. Tracked in GitHub issue #10.
Implement by subclassing BaseModel (see models/base.py and CONTRIBUTING.md
"Adding a model"). tests/test_model_contract.py starts checking this model
automatically once `is_stub` is gone.
"""

from __future__ import annotations

from ids_shortcuts.models.base import StubModel
from ids_shortcuts.models.registry import register


@register("cnn1d")
class CNN1DModel(StubModel):
    owner = "Devaansh"
    issue_hint = "See GitHub issue #10 and CONTRIBUTING.md#adding-a-model."
