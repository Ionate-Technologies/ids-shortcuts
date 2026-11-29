import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ids_shortcuts.config import RunConfig, dump_config, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_unknown_top_level_key_rejected():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"model": {"name": "xgb"}, "sedd": 1})


def test_unknown_nested_key_rejected():
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"model": {"name": "xgb"}, "data": {"setp": "random"}})


def test_label_mode_defaults():
    t = RunConfig.model_validate({"model": {"name": "x"}, "data": {"setup": "temporal"}})
    r = RunConfig.model_validate({"model": {"name": "x"}, "data": {"setup": "random"}})
    assert t.data.label_mode == "binary"
    assert r.data.label_mode == "multiclass"


def test_dump_load_roundtrip(tmp_path):
    cfg = RunConfig.model_validate(
        {"model": {"name": "xgb", "params": {"max_depth": 4}}, "seed": 2}
    )
    p = tmp_path / "c.yaml"
    dump_config(cfg, p)
    assert load_config(p) == cfg


def test_generated_configs_roundtrip_and_fresh():
    gen = ROOT / "configs" / "generated"
    files = sorted(gen.rglob("*.yaml"))
    assert files, "run scripts/gen_configs.py"
    for f in files[:: max(1, len(files) // 40)]:
        cfg = load_config(f)
        assert yaml.safe_load(dump_config(cfg)) == yaml.safe_load(f.read_text())
        assert f.stem.endswith(f"seed{cfg.seed}")
        assert f.parent.name == cfg.data.dataset
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_configs.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
