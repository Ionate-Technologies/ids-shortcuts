import pandas as pd

from ids_shortcuts.data import synthetic
from ids_shortcuts.data.schema import BENIGN_LABEL, DAY_COL, IDENTIFIER_COLS, LABEL_COL


def test_deterministic_for_seed():
    a = synthetic.generate(n=1500, seed=7)
    b = synthetic.generate(n=1500, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_differs():
    a = synthetic.generate(n=1500, seed=1)
    b = synthetic.generate(n=1500, seed=2)
    assert not a.equals(b)


def test_shape_and_columns(raw_small):
    for c in (*IDENTIFIER_COLS, DAY_COL, LABEL_COL, *synthetic.FEATURES):
        assert c in raw_small.columns
    assert 20 <= len(synthetic.FEATURES) <= 25


def test_late_only_classes(raw_small):
    early = raw_small[raw_small[DAY_COL].isin(["Mon", "Tue", "Wed"])][LABEL_COL].unique()
    for cls in ("WebAttack", "PortScan", "Bot"):
        assert cls not in early


def test_planted_shortcut_strength(raw_small):
    df = raw_small
    attack = df[LABEL_COL] != BENIGN_LABEL
    early = df[DAY_COL].isin(["Mon", "Tue", "Wed"])
    hit = df["Init_Win_bytes_forward"] == synthetic.SHORTCUT_WINDOW_VALUE
    assert hit[attack & early].mean() > 0.9
    assert hit[attack & ~early].mean() < 0.4
    assert hit[~attack].mean() < 0.1


def test_has_exact_duplicates(raw_small):
    feats = list(synthetic.FEATURES) + [LABEL_COL]
    assert raw_small.duplicated(subset=feats).sum() > 0
