"""Filtering, bad-channel detection, and referencing. Operates on single ragged trials (channels x time)."""
from __future__ import annotations

import mne
import numpy as np

mne.set_log_level("ERROR")


def filter_trial(x: np.ndarray, fs: float, l_freq: float | None, h_freq: float | None) -> np.ndarray:
    """Zero-phase FIR band-pass via MNE. h_freq=None keeps everything up to Nyquist."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(1, keepdims=True)
    return mne.filter.filter_data(x, fs, l_freq, h_freq, verbose=False)


def detect_bad_channels(trial_log_std: np.ndarray, sess: np.ndarray, z_thresh: float = 5.0,
                        ratio_thresh: float = 8.0) -> dict:
    """Per-session bad-channel mask from per-trial channel log-std (trials x channels).

    A channel is bad in a session if its median log-std across that session's trials is a robust
    outlier relative to the other channels (MAD z-score) or exceeds ratio_thresh x the session median std.
    The rule uses no labels, so it may also be run on an unlabeled session. Returns dict session -> boolean
    array (channels,), True = bad.
    """
    out = {}
    for s in np.unique(sess):
        m = sess == s
        med = np.median(trial_log_std[m], 0)               # channels
        center = np.median(med)
        mad = np.median(np.abs(med - center)) * 1.4826 + 1e-12
        z = (med - center) / mad
        ratio = np.exp(med - center)
        out[s] = (np.abs(z) > z_thresh) | (ratio > ratio_thresh) | (ratio < 1 / ratio_thresh)
    return out


def apply_car(x: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Common average reference computed over good channels only."""
    if not good.any():
        raise ValueError("no good channels to reference to")
    ref = x[good].mean(0, keepdims=True)
    return x - ref
