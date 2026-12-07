"""Leave-one-session-out evaluation with nested (inner session-wise) hyperparameter selection and per-session
normalization variants.

Normalization modes, from strictly inductive to transductive:

    none:      no normalization.
    global:    one StandardScaler fit on the training sessions only; the held-out session is transformed with it.
               Fully inductive.
    calib:     every training session z-scored by its own statistics; the held-out session by the statistics of its
               first calib_k trials only (an unlabeled calibration block, inductive at prediction time for the rest).
    session:   every session, including the held-out one, z-scored by its own statistics over all of its trials.
               Uses no held-out labels, but does use the held-out session's unlabeled feature distribution, so it is
               transductive and is reported separately from the inductive modes.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NORM_MODES = ("none", "global", "calib", "session")


def _lgbm():
    import lightgbm as lgb  # optional dependency, imported only when the model is used

    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=2)


# name -> (factory, hyperparameter grid). Extend with register_model(); the spec, not the name, is what reaches the
# joblib workers, so models registered at runtime work under parallel folds.
MODELS: dict = {
    "ridge": (lambda: RidgeClassifier(), {"alpha": [1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]}),
    "ridge_std": (lambda: make_pipeline(StandardScaler(), RidgeClassifier()), {"ridgeclassifier__alpha": [1, 10, 100, 1e3, 1e4, 1e5]}),
    "logreg": (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
               {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1]}),
    "lasso": (lambda: make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=2000, tol=1e-3)),
              {"logisticregression__C": [1e-2, 1e-1, 1, 10]}),
    "enet": (lambda: make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=0.5, solver="saga", max_iter=2000)),
             {"logisticregression__C": [1e-3, 1e-2, 1e-1, 1]}),
    "slda": (lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), {}),
    "lgbm": (_lgbm, {"num_leaves": [3, 7, 15]}),
}


def register_model(name: str, factory, grid: dict, overwrite: bool = False) -> None:
    """Add a model to the registry. Refuses to replace an existing name unless overwrite=True."""
    if name in MODELS and not overwrite:
        raise ValueError(f"model {name!r} already registered")
    MODELS[name] = (factory, dict(grid))


def _spec(model):
    if isinstance(model, tuple):
        return model
    if model not in MODELS:
        raise KeyError(f"unknown model {model!r}; registered: {sorted(MODELS)}")
    return MODELS[model]


def normalize(X, sess, train_mask, mode, calib_k=None):
    """Return a normalized float64 copy of X (see the module docstring for the modes).

    train_mask marks the training rows. Only 'global' and 'calib' look at it: 'global' fits on those rows, 'calib'
    treats every session with no training rows as held out.
    """
    if mode not in NORM_MODES:
        raise ValueError(f"unknown normalization {mode!r}; expected one of {NORM_MODES}")
    if mode == "calib" and (calib_k is None or int(calib_k) < 2):
        raise ValueError("calib normalization needs calib_k >= 2")
    X = X.astype(np.float64, copy=True)
    if mode == "none":
        return X
    if mode == "global":
        sc = StandardScaler().fit(X[train_mask])
        return sc.transform(X)
    for s in np.unique(sess):
        m = sess == s
        if mode == "calib" and not train_mask[m].any():
            idx = np.where(m)[0][:calib_k]
            mu, sd = X[idx].mean(0), X[idx].std(0)
        else:
            mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / (sd + 1e-8)
    return X


def _fit_select(model_fn, grid, X, y, sess, nested, norm, calib_k, params=None):
    """Pick hyperparameters by inner leave-one-session-out over the training sessions.

    X here is the *raw* training-fold feature matrix: normalization is re-applied inside every inner fold with the
    inner validation session treated as held out, so 'global' and 'calib' behave in the inner loop exactly as in the
    outer one. With nested=False, `params` (if given) is used as-is; otherwise the grid midpoint.
    """
    keys = list(grid)
    Xfull = normalize(X, sess, np.ones(len(y), bool), norm, calib_k)      # all training sessions, each by its own stats
    if not keys or not nested:
        chosen = params if params else {k: v[len(v) // 2] for k, v in grid.items()}
        chosen = {k: v for k, v in chosen.items() if k in grid}
        return clone(model_fn()).set_params(**chosen).fit(Xfull, y), chosen
    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*[grid[k] for k in keys])]
    inner = np.unique(sess)
    if len(inner) < 2:
        raise ValueError("nested selection needs at least two training sessions")
    scores = np.zeros(len(combos))
    for s in inner:
        m = sess == s
        Xi = normalize(X, sess, ~m, norm, calib_k)
        for j, c in enumerate(combos):
            mdl = clone(model_fn()).set_params(**c).fit(Xi[~m], y[~m])
            scores[j] += (mdl.predict(Xi[m]) == y[m]).mean() / len(inner)
    best = combos[int(np.argmax(scores))]                                 # ties go to the first (smallest) grid value
    return clone(model_fn()).set_params(**best).fit(Xfull, y), best


def _outer_fold(g, X, y, sess, groups, spec, norm, calib_k, nested, params):
    model_fn, grid = spec
    te = groups == g                                       # fold membership by group (usually the session itself)
    Xn = normalize(X, sess, ~te, norm, calib_k)            # normalization always per *session*
    mdl, chosen = _fit_select(model_fn, grid, X[~te], y[~te], sess[~te], nested, norm, calib_k, params)
    # refit on the outer-normalized training block so the held-out block shares the same feature space
    mdl = clone(mdl).fit(Xn[~te], y[~te])
    pred = mdl.predict(Xn[te])
    return g, pred, (pred == y[te]).mean(), chosen


def loso(X, y, sess, model="ridge", norm="none", calib_k=None, nested=True, n_jobs=-1, groups=None, params=None):
    """Leave-one-group-out (group = session unless `groups` is given, e.g. recording days). Normalization is always
    per session. `model` is a registry name or a (factory, grid) tuple. `params` fixes hyperparameters when
    nested=False (e.g. {"alpha": 100}). Returns (per-group DataFrame, predictions)."""
    X = np.asarray(X).reshape(len(X), -1)
    y, sess = np.asarray(y), np.asarray(sess)
    if not len(X) == len(y) == len(sess):
        raise ValueError(f"length mismatch: X {len(X)}, y {len(y)}, sess {len(sess)}")
    groups = sess if groups is None else np.asarray(groups)
    spec = _spec(model)
    folds = np.unique(groups)
    if len(folds) < 2:
        raise ValueError("leave-one-group-out needs at least two groups")
    res = Parallel(n_jobs=n_jobs)(delayed(_outer_fold)(g, X, y, sess, groups, spec, norm, calib_k, nested, params) for g in folds)
    pred = np.empty(len(y), dtype=y.dtype)
    rows = []
    for g, p, acc, chosen in res:
        pred[groups == g] = p
        rows.append({"session": g, "acc": acc, "n": int((groups == g).sum()), **{f"param_{k}": v for k, v in chosen.items()}})
    return pd.DataFrame(rows), pred
