"""Result rows and logging shared by every experiment.

Each evaluated configuration becomes one row with the same columns, and the CSV is rewritten after every row so an
interrupted run keeps what it finished.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .eval import bootstrap_ci, loso, session_bootstrap_ci

COLUMNS = ["table", "config", "n_features", "acc", "ci_lo", "ci_hi", "session_ci_lo", "session_ci_hi",
           "min_sess", "max_sess", "chosen", "sec"]


def get_logger(name: str = "eegdecode", log_file: str | Path | None = None) -> logging.Logger:
    """Logger writing to stderr and, if given, to log_file. Safe to call repeatedly."""
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in log.handlers):
        h = logging.StreamHandler(sys.stderr); h.setFormatter(fmt); log.addHandler(h)
    if log_file is not None:
        log_file = Path(log_file).resolve()
        for h in [h for h in log.handlers if isinstance(h, logging.FileHandler) and Path(h.baseFilename) != log_file]:
            log.removeHandler(h); h.close()                    # one run directory at a time
        if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            h = logging.FileHandler(log_file); h.setFormatter(fmt); log.addHandler(h)
    log.propagate = False
    return log


def _native(v):
    return v.item() if isinstance(v, np.generic) else v


def modal_params(df: pd.DataFrame) -> dict:
    """Most frequent selected value per hyperparameter across outer folds."""
    return {c.removeprefix("param_"): _native(df[c].mode().iloc[0]) for c in df.columns if c.startswith("param_")}


class ResultTable:
    """Accumulates rows and rewrites `path` after each one."""

    def __init__(self, path: str | Path, logger: logging.Logger | None = None):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log = logger or get_logger()
        self.rows: list[dict] = []

    def add_row(self, row: dict) -> dict:
        unknown = set(row) - set(COLUMNS)
        if unknown:
            raise ValueError(f"unknown result columns {sorted(unknown)}")
        self.rows.append({c: row.get(c) for c in COLUMNS})
        self.frame().to_csv(self.path, index=False)
        return self.rows[-1]

    def add_predictions(self, tag, name, pred, y, sess, n_features, chosen=None, acc=None, t0=None) -> dict:
        """Row from out-of-fold predictions. acc defaults to the mean of per-session accuracies (equal session
        weights, matching the session bootstrap)."""
        pred, y, sess = np.asarray(pred), np.asarray(y), np.asarray(sess)
        per = np.array([(pred[sess == s] == y[sess == s]).mean() for s in np.unique(sess)])
        acc = float(per.mean()) if acc is None else float(acc)
        lo, hi = bootstrap_ci(pred, y); slo, shi = session_bootstrap_ci(pred, y, sess)
        row = self.add_row({"table": tag, "config": name, "n_features": int(n_features), "acc": acc,
                            "ci_lo": float(lo), "ci_hi": float(hi), "session_ci_lo": float(slo), "session_ci_hi": float(shi),
                            "min_sess": float(per.min()), "max_sess": float(per.max()), "chosen": str(chosen or {}),
                            "sec": round(time.time() - t0) if t0 is not None else None})
        self.log.info("[%s] %-52s acc %.3f trial CI [%.3f, %.3f] session CI [%.3f, %.3f] %s",
                      tag, name, acc, lo, hi, slo, shi, row["chosen"])
        return row

    def add_loso(self, tag, name, X, y, sess, **loso_kw):
        """Run loso() and record its row. Returns (per-fold DataFrame, predictions)."""
        t0 = time.time()
        X = np.asarray(X).reshape(len(X), -1)
        df, pred = loso(X, y, sess, **loso_kw)
        self.add_predictions(tag, name, pred, y, sess, X.shape[1], chosen=modal_params(df), acc=df.acc.mean(), t0=t0)
        return df, pred

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)
