import numpy as np
import pytest

from eegdecode.dataset import EEGDataset, UnlabeledSplit, unpad_trials


def _ds(**over):
    rng = np.random.default_rng(0)
    kw = dict(trials=[rng.normal(size=(3, 50 + i)) for i in range(4)], labels=np.array([0, 1, 0, 1]),
              sessions=np.array([1, 1, 2, 2]), fs=100.0, ch_names=["a", "b", "c"], label_names=["x", "y"])
    kw.update(over)
    return EEGDataset(**kw)


def test_valid_dataset_properties():
    ds = _ds()
    assert ds.n_trials == 4 and ds.n_channels == 3 and ds.n_classes == 2
    assert ds.lengths.tolist() == [50, 51, 52, 53]


@pytest.mark.parametrize("over", [
    dict(labels=np.array([0, 1, 0])),
    dict(labels=np.array([0, 1, 0, 2])),
    dict(labels=np.array(["x", "y", "x", "y"])),
    dict(sessions=np.array([1, 1, 2])),
    dict(ch_names=["a", "b"]),
    dict(ch_names=["a", "a", "c"]),
    dict(fs=0.0),
    dict(subjects=np.array([1, 2])),
])
def test_invalid_dataset_raises(over):
    with pytest.raises(ValueError):
        _ds(**over)


def test_non_finite_trial_raises():
    t = [np.ones((3, 10)) for _ in range(4)]; t[2][1, 4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _ds(trials=t)


def test_unlabeled_split_is_checked():
    ok = UnlabeledSplit(trials=[np.ones((3, 20))], sessions=np.array([9]))
    assert _ds(unlabeled=ok).unlabeled is ok
    with pytest.raises(ValueError):
        _ds(unlabeled=UnlabeledSplit(trials=[np.ones((2, 20))], sessions=np.array([9])))
    with pytest.raises(ValueError):
        UnlabeledSplit(trials=[np.ones((3, 20))], sessions=np.array([9, 9]))


def test_unpad_trials_rejects_non_trailing_padding():
    X = np.zeros((2, 3, 10), dtype=np.float32); X[:, :, 7:] = -np.inf
    assert [t.shape[1] for t in unpad_trials(X)] == [7, 7]
    X[0, :, 2] = -np.inf
    with pytest.raises(ValueError):
        unpad_trials(X)
