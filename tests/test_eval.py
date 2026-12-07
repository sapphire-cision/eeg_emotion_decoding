import numpy as np
import pytest
from sklearn.linear_model import RidgeClassifier

from eegdecode.eval import (
    MODELS,
    bootstrap_ci,
    loso,
    metrics,
    normalize,
    permutation_null,
    permutation_p,
    random_fold_cv,
    register_model,
    session_bootstrap_ci,
)


def test_normalize_session_uses_own_stats(toy):
    X, y, sess = toy; Xn = normalize(X, sess, sess != 4, "session")
    for s in np.unique(sess):
        assert np.allclose(Xn[sess == s].mean(0), 0, atol=1e-8) and np.allclose(Xn[sess == s].std(0), 1, atol=1e-6)


def test_normalize_calib_uses_only_first_k_of_held_out(toy):
    X, y, sess = toy; k = 4; Xn = normalize(X, sess, sess != 4, "calib", calib_k=k)
    first = Xn[sess == 4][:k]
    assert np.allclose(first.mean(0), 0, atol=1e-8) and np.allclose(first.std(0), 1, atol=1e-6)
    assert not np.allclose(Xn[sess == 4].mean(0), 0, atol=1e-3)          # the rest of the session is not centered exactly


def test_normalize_global_fits_on_training_only(toy):
    X, y, sess = toy; Xn = normalize(X, sess, sess != 4, "global")
    assert np.allclose(Xn[sess != 4].mean(0), 0, atol=1e-8)
    assert not np.allclose(Xn[sess == 4].mean(0), 0, atol=1e-2)


def test_normalize_does_not_mutate_input_and_rejects_bad_modes(toy):
    X, y, sess = toy; X0 = X.copy(); normalize(X, sess, sess != 4, "session"); assert np.array_equal(X, X0)
    with pytest.raises(ValueError):
        normalize(X, sess, sess != 4, "zscore")
    with pytest.raises(ValueError):
        normalize(X, sess, sess != 4, "calib")


def test_loso_holds_out_every_session_once_and_recovers_signal(toy):
    X, y, sess = toy; df, pred = loso(X, y, sess, model="ridge", norm="session", n_jobs=1)
    assert sorted(df.session) == [1, 2, 3, 4] and df.n.tolist() == [12] * 4
    assert (pred == y).mean() > 0.6                                        # session shift removed, signal recoverable (chance 0.33)
    df2, pred2 = loso(X, y, sess, model="ridge", norm="none", n_jobs=1)
    assert (pred2 == y).mean() < (pred == y).mean()                       # without normalization the shift dominates


def test_loso_groups_fold_by_group_but_normalize_by_session(toy):
    X, y, sess = toy; groups = sess.copy(); groups[groups == 2] = 1
    df, pred = loso(X, y, sess, model="ridge", norm="session", groups=groups, n_jobs=1)
    assert df.n.tolist() == [24, 12, 12] and len(pred) == len(y) and set(pred) <= set(y)


def test_fixed_params_used_when_not_nested(toy):
    X, y, sess = toy; df, _ = loso(X, y, sess, model="ridge", norm="session", nested=False, params={"alpha": 7.5}, n_jobs=1)
    assert set(df.param_alpha) == {7.5}


def test_nested_selection_reports_grid_values(toy):
    X, y, sess = toy; df, _ = loso(X, y, sess, model="ridge", norm="session", n_jobs=1)
    assert set(df.param_alpha) <= set(MODELS["ridge"][1]["alpha"])


def test_registered_model_reaches_parallel_workers(toy):
    X, y, sess = toy
    register_model("_test_ridge", lambda: RidgeClassifier(), {"alpha": [0.5, 5.0]}, overwrite=True)
    try:
        df, _ = loso(X, y, sess, model="_test_ridge", norm="session", n_jobs=2)
        assert set(df.param_alpha) <= {0.5, 5.0}
        with pytest.raises(ValueError):
            register_model("_test_ridge", lambda: RidgeClassifier(), {})
    finally:
        MODELS.pop("_test_ridge")


def test_unknown_model_and_bad_lengths_raise(toy):
    X, y, sess = toy
    with pytest.raises(KeyError):
        loso(X, y, sess, model="nope", n_jobs=1)
    with pytest.raises(ValueError):
        loso(X[:-1], y, sess, n_jobs=1)


def test_permutation_null_is_near_chance(toy):
    X, y, sess = toy
    null = permutation_null(X, y, sess, n_perm=10, model="ridge", norm="session", nested=False, params={"alpha": 1}, n_jobs=1)
    assert len(null) == 10 and abs(null.mean() - 1 / 3) < 0.15
    assert permutation_p(1.0, null) == 1 / 11 and permutation_p(0.0, null) == 1.0


def test_bootstrap_ci_brackets_accuracy():
    pred = np.array([0] * 70 + [1] * 30); y = np.zeros(100, int); lo, hi = bootstrap_ci(pred, y, n=500)
    assert lo < 0.7 < hi


def test_session_bootstrap_is_wider_when_sessions_differ():
    sess = np.repeat(np.arange(4), 25); y = np.zeros(100, int)
    pred = np.array([0] * 25 + [1] * 25 + [0] * 25 + [1] * 25)          # two perfect sessions, two at zero
    lo, hi = session_bootstrap_ci(pred, y, sess, n=1000); tlo, thi = bootstrap_ci(pred, y, n=1000)
    assert lo < tlo and hi > thi and lo < 0.5 < hi


def test_metrics_report_session_spread():
    sess = np.repeat([1, 2], 6); y = np.tile([0, 1, 2], 4); pred = y.copy(); pred[:3] = (pred[:3] + 1) % 3
    m = metrics(pred, y, sess)
    assert m["acc"] == 0.75 and m["per_session_min"] == 0.5 and m["per_session_max"] == 1.0
    assert m["session_ci_lo"] <= m["acc"] <= m["session_ci_hi"]


def test_random_folds_inflate_accuracy_when_sessions_are_identifiable():
    """Make the label confounded with session identity: in every session one class is overrepresented. Random folds
    reward memorizing the session; leave-one-session-out cannot."""
    rng = np.random.default_rng(3)
    sess = np.repeat(np.arange(6), 30); y = np.empty(len(sess), int)
    for s in range(6):
        major = s % 3; y[sess == s] = np.where(rng.random(30) < 0.7, major, rng.integers(0, 3, 30))
    X = rng.normal(size=(len(y), 6)); X += 3 * np.eye(6)[sess]                     # pure session fingerprint, no class signal
    leaky, pred = random_fold_cv(X, y, sess, norm="none")
    df, _ = loso(X, y, sess, norm="none", n_jobs=1)
    assert leaky > 0.6 and df.acc.mean() < 0.45 and len(pred) == len(y)
