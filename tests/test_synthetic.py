import numpy as np
import pytest
from scipy.signal import welch

from eegdecode.synthetic import SYNTH_BANDS, make_synthetic


def _logbp(ds):
    out = []
    for t in ds.trials:
        f, p = welch(t, fs=ds.fs, nperseg=int(ds.fs), axis=1)
        out.append(np.stack([np.log(p[:, (f >= lo) & (f < hi)].mean(1)) for lo, hi in SYNTH_BANDS], 1))
    return np.stack(out)


def test_shapes_balance_and_ragged_lengths():
    ds = make_synthetic(n_sessions=3, trials_per_class=2, n_classes=3, n_channels=5, n_unlabeled_sessions=1)
    assert ds.n_trials == 18 and ds.n_channels == 5 and ds.n_classes == 3
    for s in np.unique(ds.sessions):
        assert np.bincount(ds.labels[ds.sessions == s]).tolist() == [2, 2, 2]
    assert len(set(ds.lengths.tolist())) > 1
    assert len(ds.unlabeled.trials) == 6 and set(ds.unlabeled.sessions) == {4}


def test_same_seed_same_data():
    a, b = make_synthetic(seed=3), make_synthetic(seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a.trials, b.trials, strict=True))
    assert not np.array_equal(make_synthetic(seed=4).trials[0][:, :100], a.trials[0][:, :100])


def test_session_shift_dominates_raw_power_and_class_signal_survives_centering():
    ds = make_synthetic(n_sessions=6, trials_per_class=6, signal=1.0, session_shift=1.5, seed=1)
    bp = _logbp(ds)
    cells = tuple(np.array(ds.info["informative_cells"]).T)
    # between-session variance of raw log power exceeds within-session variance
    sess_means = np.stack([bp[ds.sessions == s].mean(0) for s in np.unique(ds.sessions)])
    assert sess_means.var(0).mean() > np.mean([bp[ds.sessions == s].var(0).mean() for s in np.unique(ds.sessions)])
    # after removing each session's mean, class means differ in the informative cells
    c = bp.copy()
    for s in np.unique(ds.sessions):
        c[ds.sessions == s] -= c[ds.sessions == s].mean(0)
    class_means = np.stack([c[ds.labels == k][:, cells[0], cells[1]].mean(0) for k in range(ds.n_classes)])
    assert class_means.std(0).mean() > 0.3


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        make_synthetic(n_classes=1)
    with pytest.raises(ValueError):
        make_synthetic(fs=64.0)
