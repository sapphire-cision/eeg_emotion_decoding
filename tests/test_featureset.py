import numpy as np
import pytest

from eegdecode.featureset import FeatureConfig, build_features, load_features, save_features
from eegdecode.synthetic import make_synthetic


@pytest.fixture(scope="module")
def ds():
    return make_synthetic(n_sessions=3, trials_per_class=2, n_classes=3, n_channels=6, n_unlabeled_sessions=1, seed=5)


def test_build_shapes_derive_from_data(ds):
    fs = build_features(ds, FeatureConfig(n_jobs=1))
    assert fs.X.shape == (ds.n_trials, ds.n_channels, len(fs.band_names))
    assert fs.flat.shape == (ds.n_trials, ds.n_channels * len(fs.band_names))
    assert fs.u_X.shape == (len(ds.unlabeled.trials), ds.n_channels, len(fs.band_names))
    assert np.array_equal(fs.y, ds.labels) and np.array_equal(fs.sess, ds.sessions)
    assert fs.meta["dataset"]["source"] == "synthetic"


def test_detector_masks_a_broken_channel(ds):
    trials = [t.copy() for t in ds.trials]
    for i in np.where(ds.sessions == 2)[0]:
        trials[i][4] *= 1000.0                                     # one channel 1000x louder in session 2 only
    from dataclasses import replace
    broken = replace(ds, trials=trials)
    clean = build_features(ds, FeatureConfig(bad_channels="detect", n_jobs=1))
    fixed = build_features(broken, FeatureConfig(bad_channels="detect", n_jobs=1))
    m = broken.sessions == 2
    assert fixed.meta["bad_channel_session_pairs"] > clean.meta["bad_channel_session_pairs"]
    assert np.allclose(fixed.X[m, 4], np.delete(fixed.X[m], 4, axis=1).mean(1), atol=1e-5)
    assert np.array_equal(fixed.X[~m], clean.X[~m])                  # detection in one session never touches another


def test_save_load_round_trip(ds, tmp_path):
    fs = build_features(ds, FeatureConfig(n_jobs=1))
    back = load_features(save_features(fs, tmp_path / "f.npz"))
    for k in ("X", "y", "sess", "logstd", "u_X", "u_sess"):
        assert np.array_equal(getattr(back, k), getattr(fs, k))
    assert back.band_names == fs.band_names and back.meta["feature_config"]["win_sec"] == 2.0
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path / "missing.npz")


def test_bad_config_raises(ds):
    with pytest.raises(ValueError):
        build_features(ds, FeatureConfig(bad_channels="manual"))
