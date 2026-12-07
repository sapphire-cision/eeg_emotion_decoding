"""End-to-end: synthetic data through the CLI, every core experiment, on a small config."""
import json

import pandas as pd
import pytest

from eegdecode.cli import main

CONFIG = """
[dataset]
source = "synthetic"
[dataset.params]
n_sessions = 5
trials_per_class = 4
n_classes = 3
n_channels = 6
signal = {signal}
seed = 1
[features]
n_jobs = 1
[eval]
calib_k = 4
n_perm = 5
leaky_splits = 3
n_jobs = 1
"""


def _cfg(tmp_path, signal=0.8, name="c.toml"):
    p = tmp_path / name; p.write_text(CONFIG.format(signal=signal)); return str(p)


def test_run_all_writes_every_output(tmp_path):
    out = tmp_path / "out"
    assert main(["run", "all", "--config", _cfg(tmp_path), "--out", str(out)]) == 0
    for f in ("features.npz", "ladder.csv", "leaky.csv", "null.csv", "null_draws.csv", "run.log", "run_manifest.json"):
        assert (out / f).exists(), f
    ladder = pd.read_csv(out / "ladder.csv")
    assert len(ladder) == 4 and ladder.config.str.contains("transductive").any()
    session = ladder[ladder.config.str.contains("per-session")].iloc[0]
    assert session.acc > 1 / 3 and session.session_ci_lo <= session.acc <= session.session_ci_hi
    assert len(pd.read_csv(out / "leaky.csv")) == 4
    null = pd.read_csv(out / "null.csv").iloc[0]
    assert null.n_perm == 5 and 0 < null.p <= 1 and len(pd.read_csv(out / "null_draws.csv")) == 5
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["experiments"] == ["all"] and m["config"]["dataset"]["source"] == "synthetic" and "finished" in m


def test_stale_feature_cache_is_refused(tmp_path):
    out = tmp_path / "out"
    main(["run", "features", "--config", _cfg(tmp_path), "--out", str(out)])
    with pytest.raises(ValueError, match="different"):
        main(["run", "ladder", "--config", _cfg(tmp_path, signal=0.5, name="d.toml"), "--out", str(out)])
