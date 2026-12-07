"""Held-out data must not influence anything fitted for its own fold.

For one outer fold, scramble the held-out session's features or labels and check that the hyperparameter selected for
that fold, the training rows of the inductive transform, and (for label changes) the fold's predictions are unchanged.
"""
import numpy as np
import pytest

from conftest import make_toy
from eegdecode.eval import loso, normalize

HELD_OUT = 3


def _scrambled(X, y, sess, what, seed=0):
    rng = np.random.default_rng(seed)
    X2, y2 = X.copy(), y.copy(); te = sess == HELD_OUT
    if what in ("features", "both"):
        X2[te] = rng.normal(size=X2[te].shape) * 100 + 50
    if what in ("labels", "both"):
        y2[te] = (y2[te] + 1) % 3
    return X2, y2


@pytest.mark.parametrize("norm", ["none", "global", "calib", "session"])
@pytest.mark.parametrize("what", ["features", "labels", "both"])
def test_selected_hyperparameter_ignores_held_out_fold(norm, what):
    X, y, sess = make_toy(n_sess=5, per=12, signal=1.0, seed=11)
    X2, y2 = _scrambled(X, y, sess, what)
    kw = dict(model="ridge", norm=norm, calib_k=4, n_jobs=1)
    a, pa = loso(X, y, sess, **kw); b, pb = loso(X2, y2, sess, **kw)
    ra, rb = a.set_index("session").loc[HELD_OUT], b.set_index("session").loc[HELD_OUT]
    assert ra.param_alpha == rb.param_alpha
    if what == "labels":
        te = sess == HELD_OUT
        assert np.array_equal(pa[te], pb[te])            # labels of the held-out fold are never read before scoring


def test_global_transform_of_training_rows_ignores_held_out_features():
    X, y, sess = make_toy(seed=12)
    X2, _ = _scrambled(X, y, sess, "features")
    tr = sess != HELD_OUT
    assert np.array_equal(normalize(X, sess, tr, "global")[tr], normalize(X2, sess, tr, "global")[tr])


def test_calib_uses_only_the_first_k_held_out_trials():
    X, y, sess = make_toy(seed=13); k = 4; te_idx = np.where(sess == HELD_OUT)[0]
    X2 = X.copy(); X2[te_idx[k:]] += 1000.0                # change only trials after the calibration block
    a = normalize(X, sess, sess != HELD_OUT, "calib", calib_k=k); b = normalize(X2, sess, sess != HELD_OUT, "calib", calib_k=k)
    assert np.array_equal(a[sess != HELD_OUT], b[sess != HELD_OUT]) and np.allclose(a[te_idx[:k]], b[te_idx[:k]])


def test_leakage_check_detects_a_leaky_transform():
    """Control: a scaler fit on all rows does change the training transform, so the checks above can fail."""
    from sklearn.preprocessing import StandardScaler

    X, y, sess = make_toy(seed=14); X2, _ = _scrambled(X, y, sess, "features"); tr = sess != HELD_OUT
    leaky = lambda Z: StandardScaler().fit(Z).transform(Z)[tr]
    assert not np.allclose(leaky(X), leaky(X2))
