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


def permutation_null(X, y, sess, n_perm=100, seed=0, **kw):
    """Labels shuffled within session. Pass the same model/norm/params as the observed run (e.g. nested=False,
    params={"alpha": 100}) so the null is for the same estimator. Returns the mean per-session accuracy per draw."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); sess = np.asarray(sess)
    out = []
    for _ in range(n_perm):
        yp = y.copy()
        for s in np.unique(sess):           # shuffle within session so the balanced design is preserved
            m = sess == s
            yp[m] = rng.permutation(yp[m])
        df, _ = loso(X, yp, sess, **kw)
        out.append(df.acc.mean())
    return np.array(out)


def permutation_p(observed: float, null: np.ndarray) -> float:
    """One-sided p-value with the +1 correction, so it is never exactly zero."""
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))


def bootstrap_ci(pred, y, n=2000, seed=0):
    """Trial bootstrap: resample trials with replacement. Narrower than the session bootstrap when per-session
    accuracy varies, because it treats trials from the same session as independent."""
    rng = np.random.default_rng(seed)
    hits = (np.asarray(pred) == np.asarray(y)).astype(float)
    b = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def session_bootstrap_ci(pred, y, sess, n=2000, seed=0):
    """Cluster bootstrap: resample whole sessions with replacement, mean of per-session accuracies. The honest
    interval when sessions, not trials, are the independent unit."""
    pred, y, sess = np.asarray(pred), np.asarray(y), np.asarray(sess)
    rng = np.random.default_rng(seed); S = np.unique(sess)
    accs = np.array([(pred[sess == s] == y[sess == s]).mean() for s in S])
    b = [accs[rng.integers(0, len(S), len(S))].mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def metrics(pred, y, sess=None):
    """Accuracy plus balanced accuracy, Cohen's kappa, and weighted and macro F1: accuracy alone understates the
    difficulty of a many-class problem and hides per-class collapse."""
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

    pred, y = np.asarray(pred), np.asarray(y)
    out = {"acc": float((pred == y).mean()), "balanced_acc": float(balanced_accuracy_score(y, pred)),
           "kappa": float(cohen_kappa_score(y, pred)), "f1_weighted": float(f1_score(y, pred, average="weighted")),
           "f1_macro": float(f1_score(y, pred, average="macro"))}
    lo, hi = bootstrap_ci(pred, y); out["ci_lo"], out["ci_hi"] = float(lo), float(hi)
    if sess is not None:
        sess = np.asarray(sess)
        slo, shi = session_bootstrap_ci(pred, y, sess); out["session_ci_lo"], out["session_ci_hi"] = float(slo), float(shi)
        per = [(pred[sess == s] == y[sess == s]).mean() for s in np.unique(sess)]
        out["per_session_min"], out["per_session_max"] = float(min(per)), float(max(per))
    return out


def random_fold_cv(X, y, sess, model="ridge", norm="session", n_splits=5, seed=0):
    """Leaky reference: stratified random k-fold over trials, ignoring sessions.

    Exists only as a contrast to loso(). Every test fold shares sessions with its training folds, so the classifier can
    exploit session identity, and with norm='session' every session's statistics are computed once over all of its
    trials. Hyperparameters are selected inside each random fold by an inner random k-fold, exactly as the LOSO rows
    select them inside each session fold, so this differs from loso(..., norm=norm) only in the fold scheme.
    Returns (mean fold accuracy, out-of-fold predictions).
    """
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    X = np.asarray(X).reshape(len(X), -1); y = np.asarray(y); sess = np.asarray(sess)
    model_fn, grid = _spec(model)
    if norm == "calib":
        raise ValueError("calib normalization needs a held-out session; random folds have none")
    Xs = normalize(X, sess, np.ones(len(y), bool), norm)
    pred = np.empty(len(y), dtype=y.dtype); accs = []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xs, y):
        est = model_fn() if not grid else GridSearchCV(model_fn(), grid, cv=StratifiedKFold(n_splits - 1, shuffle=True, random_state=seed))
        est.fit(Xs[tr], y[tr]); pred[te] = est.predict(Xs[te]); accs.append((pred[te] == y[te]).mean())
    return float(np.mean(accs)), pred
