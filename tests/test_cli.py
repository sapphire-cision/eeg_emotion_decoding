from pathlib import Path

import pytest

from eegdecode.cli import load_config, main
from eegdecode.experiments import DATASETS, EXPERIMENTS, eval_cfg, register_dataset


def test_list_prints_experiments_and_datasets(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for name in ("features", "ladder", "leaky", "null", "all", "synthetic"):
        assert name in out


def test_shipped_config_parses():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "synthetic.toml")
    assert cfg["dataset"]["source"] in DATASETS and eval_cfg(cfg)["calib_k"] == 6


def test_bad_configs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "none.toml")
    p = tmp_path / "c.toml"; p.write_text("[datasets]\nsource = 'synthetic'\n")
    with pytest.raises(ValueError, match="unknown config sections"):
        load_config(p)
    with pytest.raises(ValueError, match="unknown \\[eval\\] keys"):
        eval_cfg({"eval": {"n_permutations": 5}})


def test_registries_refuse_duplicates():
    with pytest.raises(ValueError):
        register_dataset("synthetic", lambda: None)
    assert set(EXPERIMENTS) >= {"features", "ladder", "leaky", "null", "all"}
