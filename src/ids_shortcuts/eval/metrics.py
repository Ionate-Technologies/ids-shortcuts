"""Evaluation metrics, including handling for classes absent from train or test.

Conventions (see also docs/brief.md):

* ``y_true`` holds int codes into ``class_names``. ``-1`` (UNSEEN) marks test
  rows whose class never appeared in train (common under ``temporal``).
* **Classification metrics** (macro-F1, per-class recall, ECE, accuracy) use only
  rows with a known class, and macro-F1/per-class recall use only classes present
  in *both* train and test. Every exclusion is returned in ``excluded_classes``.
* **Detection metrics** (PR-AUC, FPR at fixed recall) score attack-vs-benign on
  *all* test rows, unseen classes included: an unseen attack is still an attack.
  The attack score is ``1 - P(benign)``.
* Accuracy is logged but must never be a headline number.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_curve

UNSEEN = -1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    if len(labels) == 0:
        return float("nan")
    return float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))


def fpr_at_recall(is_attack: np.ndarray, attack_score: np.ndarray, target_recall: float) -> float:
    """FPR at the highest threshold whose attack recall (TPR) is >= ``target_recall``."""
    is_attack = np.asarray(is_attack, dtype=bool)
    if is_attack.all() or not is_attack.any():
        return float("nan")
    fpr, tpr, _ = roc_curve(is_attack, attack_score)
    idx = int(np.searchsorted(tpr, target_recall - 1e-12, side="left"))
    return float(fpr[min(idx, len(fpr) - 1)])


def pr_auc(is_attack: np.ndarray, attack_score: np.ndarray) -> float:
    is_attack = np.asarray(is_attack, dtype=bool)
    if is_attack.all() or not is_attack.any():
        return float("nan")
    return float(average_precision_score(is_attack, attack_score))


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width bins on [0, 1]."""
    if len(y_true) == 0:
        return float("nan")
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin i holds conf in (edges[i], edges[i+1]]; conf == 0 goes to bin 0
    bins = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: Sequence[str],
    benign_index: int,
    fixed_recall: float = 0.95,
    ece_bins: int = 15,
    unseen_class_names: Sequence[str] = (),
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    if proba.shape != (len(y_true), len(class_names)):
        raise ValueError(f"proba shape {proba.shape} != ({len(y_true)}, {len(class_names)})")
    y_pred = proba.argmax(axis=1)

    known = y_true != UNSEEN
    yk, pk, probk = y_true[known], y_pred[known], proba[known]
    present = sorted(set(yk.tolist()))  # classes in train (by construction) AND in test
    absent_from_test = [class_names[i] for i in range(len(class_names)) if i not in present]

    per_class = {}
    if present:
        rec = recall_score(yk, pk, labels=present, average=None, zero_division=0)
        per_class = {class_names[c]: float(r) for c, r in zip(present, rec, strict=True)}

    is_attack = y_true != benign_index  # UNSEEN rows count as attacks
    attack_score = 1.0 - proba[:, benign_index]
    unseen = ~known
    unseen_detect = float((y_pred[unseen] != benign_index).mean()) if unseen.any() else float("nan")

    return {
        "macro_f1": macro_f1(yk, pk, present),
        "per_class_recall": per_class,
        "pr_auc": pr_auc(is_attack, attack_score),
        "fpr_at_recall": fpr_at_recall(is_attack, attack_score, fixed_recall),
        "fixed_recall": fixed_recall,
        "ece": expected_calibration_error(probk, yk, ece_bins),
        "accuracy": float((pk == yk).mean()) if len(yk) else float("nan"),
        "excluded_classes": {
            "absent_from_test": absent_from_test,
            "unseen_in_train": list(unseen_class_names),
        },
        "n_test_unseen_class_rows": int(unseen.sum()),
        "unseen_class_detection_rate": unseen_detect,
    }
