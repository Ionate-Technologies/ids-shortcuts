"""Metrics on hand-checked tiny cases."""

import math

import numpy as np
import pytest

from ids_shortcuts.eval.metrics import (
    compute_metrics,
    expected_calibration_error,
    fpr_at_recall,
    macro_f1,
)


def test_macro_f1_hand_case():
    # class 0: TP=2 FP=1 FN=0 -> P=2/3 R=1 F1=0.8 ; class 1: TP=1 FP=0 FN=1 -> F1=2/3
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 0, 0, 1])
    assert macro_f1(y, p, [0, 1]) == pytest.approx((0.8 + 2 / 3) / 2)


def test_fpr_at_recall_hand_case():
    # attacks scored 0.9, 0.8, 0.3 ; benign scored 0.7, 0.2, 0.1
    is_attack = np.array([1, 1, 1, 0, 0, 0], bool)
    score = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1])
    # recall 2/3 is reachable at threshold 0.8 with FPR 0
    assert fpr_at_recall(is_attack, score, 0.6) == pytest.approx(0.0)
    # recall 1.0 needs threshold 0.3, so benign 0.7 is above it: FPR 1/3
    assert fpr_at_recall(is_attack, score, 0.95) == pytest.approx(1 / 3)


def test_ece_hand_case():
    # conf 0.9 bin: 2 rows, 1 correct (acc .5); conf 0.6 bin: 2 rows, 2 correct (acc 1)
    proba = np.array([[0.9, 0.1], [0.9, 0.1], [0.4, 0.6], [0.4, 0.6]])
    y = np.array([0, 1, 1, 1])
    expected = 0.5 * abs(0.5 - 0.9) + 0.5 * abs(1.0 - 0.6)
    assert expected_calibration_error(proba, y, n_bins=10) == pytest.approx(expected)


def test_ece_perfect():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(proba, np.array([0, 1]), 15) == pytest.approx(0.0)


def test_absent_class_handling():
    classes = ["BENIGN", "BruteForce", "DoS"]
    # test has BENIGN, DoS and two UNSEEN (-1) rows; BruteForce is absent from test
    y = np.array([0, 0, 2, 2, -1, -1])
    proba = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.8, 0.1, 0.1],
            [0.1, 0.1, 0.8],
            [0.6, 0.2, 0.2],  # DoS missed
            [0.2, 0.7, 0.1],  # unseen -> flagged (pred BruteForce, not benign)
            [0.9, 0.05, 0.05],  # unseen -> missed
        ]
    )
    m = compute_metrics(y, proba, classes, benign_index=0, unseen_class_names=["PortScan"])
    assert set(m["per_class_recall"]) == {"BENIGN", "DoS"}
    assert m["per_class_recall"]["DoS"] == pytest.approx(0.5)
    assert m["excluded_classes"]["absent_from_test"] == ["BruteForce"]
    assert m["excluded_classes"]["unseen_in_train"] == ["PortScan"]
    assert m["n_test_unseen_class_rows"] == 2
    assert m["unseen_class_detection_rate"] == pytest.approx(0.5)
    # macro-F1 over BENIGN & DoS on known rows, preds [0,0,2,0]:
    # BENIGN P=2/3 R=1 F1=.8 ; DoS P=1 R=.5 F1=2/3
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert m["accuracy"] == pytest.approx(0.75)
    assert 0 <= m["pr_auc"] <= 1  # detection metrics use all 6 rows


def test_detection_metrics_nan_when_single_class():
    y = np.array([0, 0])
    proba = np.array([[0.9, 0.1], [0.8, 0.2]])
    m = compute_metrics(y, proba, ["BENIGN", "ATTACK"], 0)
    assert math.isnan(m["pr_auc"]) and math.isnan(m["fpr_at_recall"])


def test_shape_check():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.ones((2, 3)) / 3, ["a", "b"], 0)
