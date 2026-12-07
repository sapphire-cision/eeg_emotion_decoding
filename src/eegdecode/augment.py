"""Augmentations for window-sequence models (per-window band-power vectors). Requires torch.

Each function takes a list of (n_win, d) float32 tensors and a label tensor and returns the same. Mixup returns soft
targets.
"""
from __future__ import annotations

import numpy as np
import torch


def time_shift(seqs, y, max_shift=1, min_len=4, rng=None):
    """Drop up to max_shift windows from the start (an onset jitter of max_shift window steps). Sequences that would
    fall below min_len windows pass through unchanged."""
    rng = rng or np.random.default_rng()
    out = []
    for x in seqs:
        k = int(rng.integers(0, max_shift + 1)); out.append(x[k:] if len(x) - k >= min_len else x)
    return out, y


def random_crop(seqs, y, min_frac=0.75, min_len=4, rng=None):
    """Keep a random contiguous span covering at least min_frac of the windows (and at least min_len)."""
    rng = rng or np.random.default_rng()
    out = []
    for x in seqs:
        n = len(x); m = min(n, max(min_len, int(np.ceil(n * rng.uniform(min_frac, 1.0)))))
        s = int(rng.integers(0, n - m + 1)); out.append(x[s : s + m])
    return out, y


def feature_dropout(seqs, y, p=0.1, rng=None):
    """Zero a random subset of feature columns (channel x band) per trial; approximates channel dropout on band features."""
    rng = rng or np.random.default_rng()
    out = []
    for x in seqs:
        keep = torch.from_numpy((rng.random(x.shape[1]) >= p).astype(np.float32)); out.append(x * keep)
    return out, y


def mixup_same_session(seqs, y, sess_of_batch, n_cls, alpha=0.4, rng=None):
    """Pair each trial with another from the same session (if any in the batch), mix the sequences after truncating to
    the shorter length, and return soft targets. Mixing only within a session keeps the session shift out of the
    interpolation. Trials without a same-session partner pass through."""
    rng = rng or np.random.default_rng()
    y_soft = torch.nn.functional.one_hot(y, n_cls).float(); out = []; targets = []
    for i, x in enumerate(seqs):
        partners = [j for j in range(len(seqs)) if j != i and sess_of_batch[j] == sess_of_batch[i]]
        if not partners:
            out.append(x); targets.append(y_soft[i]); continue
        j = int(rng.choice(partners)); lam = float(rng.beta(alpha, alpha)); m = min(len(x), len(seqs[j]))
        out.append(lam * x[:m] + (1 - lam) * seqs[j][:m]); targets.append(lam * y_soft[i] + (1 - lam) * y_soft[j])
    return out, torch.stack(targets)


def compose(*fns):
    def f(seqs, y):
        for fn in fns:
            seqs, y = fn(seqs, y)
        return seqs, y
    return f
