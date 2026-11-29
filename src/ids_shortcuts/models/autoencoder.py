"""Autoencoder anomaly detector trained on benign traffic only (torch).

Contract notes (it still has to satisfy BaseModel):
- fit() filters train.X_train to rows where y_train == train.benign_index and
  trains to reconstruct them. Attack rows are never used for fitting weights.
- Reconstruction error is the anomaly score. Map it to probabilities with a
  threshold or calibration chosen **on validation** (e.g. a logistic fit of
  error -> is_attack on X_val, or the threshold hitting the target recall).
- predict_proba returns (n, n_classes). In binary mode that's [P(benign), P(attack)].
  In multiclass mode, put P(attack) mass on the non-benign classes uniformly
  (the AE can't tell attack types apart) and document it, or restrict this
  model to label_mode=binary in gen_configs.py.

STATUS: STUB. Owner: Devaansh. Tracked in GitHub issue #12.
Implement by subclassing BaseModel (see models/base.py and CONTRIBUTING.md
"Adding a model"). tests/test_model_contract.py starts checking this model
automatically once `is_stub` is gone.
"""

from __future__ import annotations

from ids_shortcuts.models.base import StubModel
from ids_shortcuts.models.registry import register


@register("autoencoder")
class AutoencoderModel(StubModel):
    owner = "Devaansh"
    issue_hint = "See GitHub issue #12 and CONTRIBUTING.md#adding-a-model."
