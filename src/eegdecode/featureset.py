"""Build, save, and load trial-level feature matrices from an `EEGDataset`.

A `FeatureSet` carries its own provenance (dataset info, feature config, package version), so a cached file answers
where it came from without the code that wrote it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from . import __version__
from .dataset import EEGDataset
from .features import bandpower, default_bands, mask_bad_channels, windowed_psd
from .preprocess import detect_bad_channels, filter_trial


@dataclass(frozen=True)
class FeatureConfig:
    l_freq: float | None = 1.0
    h_freq: float | None = None
    win_sec: float = 2.0
    step_sec: float = 1.0
    bands: dict | None = None            # None: features.BANDS clipped to Nyquist
    bad_channels: str = "detect"         # "detect": per-session, label-free detector then masking; "none": keep all
    n_jobs: int = -1


@dataclass
class FeatureSet:
    """X: (n_trials, n_channels, n_bands) window-mean log band power. The `u_*` fields hold the unlabeled split
    (empty arrays when the dataset has none)."""

    X: np.ndarray
    y: np.ndarray
    sess: np.ndarray
    logstd: np.ndarray
    u_X: np.ndarray
    u_sess: np.ndarray
    ch_names: list[str]
    band_names: list[str]
    label_names: list[str]
    meta: dict = field(default_factory=dict)

    @property
    def flat(self) -> np.ndarray:
        return self.X.reshape(len(self.X), -1)


def _one(x, fs, cfg, bands):
    xf = filter_trial(x, fs, cfg.l_freq, cfg.h_freq)
    f, W = windowed_psd(xf, fs, cfg.win_sec, cfg.step_sec)
    return bandpower(W, f, bands).mean(0).astype(np.float32), np.log(xf.std(1) + 1e-12).astype(np.float32)


def build_features(ds: EEGDataset, cfg: FeatureConfig | None = None) -> FeatureSet:
    cfg = cfg or FeatureConfig()
    if cfg.bad_channels not in ("detect", "none"):
        raise ValueError(f"bad_channels must be 'detect' or 'none', got {cfg.bad_channels!r}")
    bands = default_bands(ds.fs, cfg.bands)
    trials = list(ds.trials) + (list(ds.unlabeled.trials) if ds.unlabeled is not None else [])
    sess_all = np.concatenate([ds.sessions, ds.unlabeled.sessions]) if ds.unlabeled is not None else ds.sessions
    out = Parallel(n_jobs=cfg.n_jobs)(delayed(_one)(x, ds.fs, cfg, bands) for x in trials)
    X = np.stack([o[0] for o in out]); logstd = np.stack([o[1] for o in out])
    n_bad = 0
    if cfg.bad_channels == "detect":
        # Label-free and per session, so running it on a held-out or unlabeled session uses no labels and no other
        # session's data. The feature dimension stays fixed because bad rows are replaced, not dropped.
        bad_by_sess = detect_bad_channels(logstd, sess_all)
        bad = np.stack([bad_by_sess[s] for s in sess_all])
        n_bad = int(sum(v.sum() for v in bad_by_sess.values()))
        X = mask_bad_channels(X, bad)
    if not np.isfinite(X).all():
        raise ValueError("non-finite band power")
    n = ds.n_trials
    meta = {"dataset": ds.info, "fs": ds.fs, "feature_config": {**asdict(cfg), "bands": bands},
            "bad_channel_session_pairs": n_bad, "eegdecode_version": __version__}
    return FeatureSet(X=X[:n], y=ds.labels, sess=ds.sessions, logstd=logstd[:n], u_X=X[n:],
                      u_sess=ds.unlabeled.sessions if ds.unlabeled is not None else np.array([], dtype=ds.sessions.dtype),
                      ch_names=list(ds.ch_names), band_names=list(bands), label_names=list(ds.label_names), meta=meta)


def save_features(fs: FeatureSet, path: str | Path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    header = {"ch_names": fs.ch_names, "band_names": fs.band_names, "label_names": fs.label_names, "meta": fs.meta}
    np.savez(path, X=fs.X, y=fs.y, sess=fs.sess, logstd=fs.logstd, u_X=fs.u_X, u_sess=fs.u_sess,
             header=np.array(json.dumps(header, default=_json_default)))
    return path


def load_features(path: str | Path) -> FeatureSet:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    d = np.load(path, allow_pickle=False)
    missing = {"X", "y", "sess", "logstd", "u_X", "u_sess", "header"} - set(d.files)
    if missing:
        raise ValueError(f"{path}: missing arrays {sorted(missing)}")
    h = json.loads(str(d["header"]))
    return FeatureSet(X=d["X"], y=d["y"], sess=d["sess"], logstd=d["logstd"], u_X=d["u_X"], u_sess=d["u_sess"],
                      ch_names=h["ch_names"], band_names=h["band_names"], label_names=h["label_names"], meta=h["meta"])


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o)}")
