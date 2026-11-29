import os
from pathlib import Path

import pytest

import ids_shortcuts.models as models_pkg
from ids_shortcuts.models import get_model, list_models
from ids_shortcuts.models.base import BaseModel
from ids_shortcuts.models.registry import UNAVAILABLE

MODELS_DIR = Path(models_pkg.__file__).parent
EXPECTED = {
    "dummy_majority",
    "dummy_stratified",
    "xgb",
    "mlp",
    "cnn1d",
    "ft_transformer",
    "autoencoder",
}
OWNERS = {"xgb": "Chirag", "mlp": "Chirag"}


def test_expected_models_registered():
    if UNAVAILABLE:
        pytest.skip(f"optional extras missing: {sorted(UNAVAILABLE)}")
    assert set(list_models()) == EXPECTED


def test_every_module_has_a_file():
    for m in models_pkg.MODEL_MODULES:
        assert (MODELS_DIR / f"{m}.py").exists()


def test_all_registered_are_basemodels():
    for name in list_models():
        cls = get_model(name)
        assert issubclass(cls, BaseModel) and cls.name == name


def test_stubs_raise_with_owner():
    stubs = [n for n in list_models() if get_model(n).is_stub]
    for name in stubs:
        cls = get_model(name)
        assert cls.owner, f"stub {name} needs an owner"
        with pytest.raises(NotImplementedError, match=cls.owner):
            cls(params={}, seed=0).fit(None)
        if name in OWNERS:
            assert cls.owner == OWNERS[name]


def test_unknown_model():
    with pytest.raises(KeyError):
        get_model("nope")


@pytest.mark.skipif(
    os.environ.get("IDS_REQUIRE_ALL_MODELS") != "1", reason="only in the CI models job"
)
def test_all_model_modules_import_with_extras():
    # The models job installs every extra, so an ImportError here is a real bug.
    assert not UNAVAILABLE, UNAVAILABLE
