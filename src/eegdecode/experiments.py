"""Experiment registry. Each experiment reads one config dict and writes its outputs under one directory.

Config sections (TOML, see configs/synthetic.toml):

    [dataset]   source = name in DATASETS; [dataset.params] passed to the loader.
    [features]  fields of FeatureConfig.
    [eval]      model, calib_k, n_perm, leaky_splits, seed, n_jobs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .eval import loso, permutation_null, permutation_p, random_fold_cv
from .featureset import FeatureConfig, FeatureSet, build_features, load_features, save_features
from .reporting import ResultTable, get_logger, modal_params
from .synthetic import make_synthetic

# name -> callable(**params) -> EEGDataset. Real-dataset loaders register here.
DATASETS = {"synthetic": make_synthetic}
EXPERIMENTS: dict = {}
EVAL_DEFAULTS = {"model": "ridge", "calib_k": 6, "n_perm": 100, "leaky_splits": 5, "seed": 0, "n_jobs": -1}


def register_dataset(name, loader):
    if name in DATASETS:
        raise ValueError(f"dataset {name!r} already registered")
    DATASETS[name] = loader


def experiment(name):
    def deco(fn):
        if name in EXPERIMENTS:
            raise ValueError(f"experiment {name!r} already registered")
        EXPERIMENTS[name] = fn
        return fn
    return deco


def eval_cfg(cfg: dict) -> dict:
    ev = cfg.get("eval", {})
    unknown = set(ev) - set(EVAL_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown [eval] keys {sorted(unknown)}")
    return {**EVAL_DEFAULTS, **ev}


def _feature_key(cfg: dict) -> str:
    """Hash of the config sections that determine the features, stored with the cache to catch stale files."""
    blob = json.dumps({"dataset": cfg.get("dataset", {}), "features": cfg.get("features", {})}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def load_dataset(cfg: dict):
    ds_cfg = cfg.get("dataset")
    if not ds_cfg or "source" not in ds_cfg:
        raise ValueError("config needs [dataset] with a 'source'")
    if ds_cfg["source"] not in DATASETS:
        raise KeyError(f"unknown dataset source {ds_cfg['source']!r}; registered: {sorted(DATASETS)}")
    return DATASETS[ds_cfg["source"]](**ds_cfg.get("params", {}))


def get_features(cfg: dict, out: Path, rebuild: bool = False) -> FeatureSet:
    """Load out/features.npz if it was built from this config, else build and save it."""
    log = get_logger(); path = out / "features.npz"; key = _feature_key(cfg)
    if path.exists() and not rebuild:
        fs = load_features(path)
        if fs.meta.get("config_key") != key:
            raise ValueError(f"{path} was built from a different [dataset]/[features] config; rerun 'features' or use a new --out")
        log.info("loaded features %s from %s", fs.X.shape, path)
        return fs
    ds = load_dataset(cfg)
    fcfg = cfg.get("features", {})
    fs = build_features(ds, FeatureConfig(**fcfg))
    fs.meta["config_key"] = key
    save_features(fs, path)
    log.info("built features %s (%d sessions, %d classes) -> %s", fs.X.shape, len(np.unique(fs.sess)), len(fs.label_names), path)
    return fs


@experiment("features")
def run_features(cfg, out):
    """Build the trial feature matrix and cache it."""
    get_features(cfg, out, rebuild=True)


@experiment("ladder")
def run_ladder(cfg, out):
    """Nested LOSO baseline under each normalization mode, from fully inductive to transductive."""
    ev = eval_cfg(cfg); fs = get_features(cfg, out)
    t = ResultTable(out / "ladder.csv")
    kw = dict(model=ev["model"], n_jobs=ev["n_jobs"])
    t.add_loso("ladder", f"{ev['model']}, no normalization", fs.flat, fs.y, fs.sess, norm="none", **kw)
    t.add_loso("ladder", f"{ev['model']}, global z (inductive)", fs.flat, fs.y, fs.sess, norm="global", **kw)
    t.add_loso("ladder", f"{ev['model']}, calibration block k={ev['calib_k']}", fs.flat, fs.y, fs.sess,
               norm="calib", calib_k=ev["calib_k"], **kw)
    t.add_loso("ladder", f"{ev['model']}, per-session z (transductive)", fs.flat, fs.y, fs.sess, norm="session", **kw)


@experiment("leaky")
def run_leaky(cfg, out):
    """Random k-fold over trials against LOSO on identical features and normalization: the size of the leak."""
    ev = eval_cfg(cfg); fs = get_features(cfg, out)
    t = ResultTable(out / "leaky.csv"); k = ev["leaky_splits"]
    for norm, label in (("none", "no normalization"), ("session", "per-session z")):
        t.add_loso("leaky", f"{ev['model']}, {label}, leave-one-session-out", fs.flat, fs.y, fs.sess,
                   model=ev["model"], norm=norm, n_jobs=ev["n_jobs"])
        acc, pred = random_fold_cv(fs.flat, fs.y, fs.sess, model=ev["model"], norm=norm, n_splits=k, seed=ev["seed"])
        t.add_predictions("leaky", f"{ev['model']}, {label}, random {k}-fold (leaky)", pred, fs.y, fs.sess, fs.flat.shape[1], acc=acc)


@experiment("null")
def run_null(cfg, out):
    """Within-session label permutation null for the transductive configuration, with hyperparameters fixed to the
    modal value the nested run selected so the null is for the same estimator."""
    ev = eval_cfg(cfg); fs = get_features(cfg, out); log = get_logger()
    df, _ = loso(fs.flat, fs.y, fs.sess, model=ev["model"], norm="session", n_jobs=ev["n_jobs"])
    params = modal_params(df); observed = float(df.acc.mean())
    null = permutation_null(fs.flat, fs.y, fs.sess, n_perm=ev["n_perm"], seed=ev["seed"], model=ev["model"], norm="session",
                            nested=False, params=params, n_jobs=ev["n_jobs"])
    p = permutation_p(observed, null)
    pd.DataFrame({"draw": np.arange(len(null)), "acc": null}).to_csv(out / "null_draws.csv", index=False)
    summary = {"observed_acc": observed, "null_mean": float(null.mean()), "null_std": float(null.std()),
               "null_max": float(null.max()), "p": p, "n_perm": int(ev["n_perm"]), "chance": 1 / len(fs.label_names),
               "fixed_params": str(params)}
    pd.DataFrame([summary]).to_csv(out / "null.csv", index=False)
    log.info("[null] observed %.3f, null %.3f +/- %.3f (max %.3f), p = %.4f over %d draws",
             observed, null.mean(), null.std(), null.max(), p, ev["n_perm"])


@experiment("all")
def run_all(cfg, out):
    """features, ladder, leaky, null, in that order."""
    for name in ("features", "ladder", "leaky", "null"):
        EXPERIMENTS[name](cfg, out)
