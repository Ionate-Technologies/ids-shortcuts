from __future__ import annotations

import pytest

from ids_shortcuts.data import synthetic
from ids_shortcuts.data.loaders import load_split
from ids_shortcuts.preprocess import apply_preprocessing

SMALL_N = 3000


@pytest.fixture(scope="session")
def raw_small():
    return synthetic.generate(n=SMALL_N, seed=0)


@pytest.fixture
def bundle_factory(raw_small):
    """bundle_factory(setup, label_mode, seed=0, preprocess=True, **load_split_kwargs)"""

    def make(setup="random", label_mode="multiclass", seed=0, preprocess=True, **kw):
        b = load_split("synthetic", setup, label_mode, seed=seed, raw=raw_small.copy(), **kw)
        if preprocess:
            b, _ = apply_preprocessing(b)
        return b

    return make
