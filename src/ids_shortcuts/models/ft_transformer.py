"""FT-Transformer (feature tokenizer + transformer) for tabular data (torch).

STATUS: STUB. Owner: Devaansh. Tracked in GitHub issue #11.
Implement by subclassing BaseModel (see models/base.py and CONTRIBUTING.md
"Adding a model"). tests/test_model_contract.py starts checking this model
automatically once `is_stub` is gone.
"""

from __future__ import annotations

from ids_shortcuts.models.base import StubModel
from ids_shortcuts.models.registry import register


@register("ft_transformer")
class FTTransformerModel(StubModel):
    owner = "Devaansh"
    issue_hint = "See GitHub issue #11 and CONTRIBUTING.md#adding-a-model."
