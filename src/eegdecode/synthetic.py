"""Synthetic EEG with a known, recoverable class signal and session-level nuisance shifts.

The generator shapes white noise in the frequency domain:

    log power(trial, channel, band) = class pattern + session shift + trial jitter

on top of a 1/f background. The class pattern lives in a random subset of (channel, band) cells. Each session adds a
broadband per-channel gain (electrode impedance, cap placement) and a smaller per-(channel, band) offset, both
independent of class. Every session is class-balanced. This reproduces the structure that makes cross-session EEG hard:
the session shift is larger than the class effect, so a decoder without session-level normalization sees mostly
session identity.
"""
from __future__ import annotations

import numpy as np

from .dataset import EEGDataset, UnlabeledSplit

SYNTH_BANDS = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))


def make_synthetic(n_sessions: int = 6, trials_per_class: int = 4, n_classes: int = 4, n_channels: int = 8,
                   fs: float = 128.0, duration: tuple[float, float] = (8.0, 12.0), signal: float = 0.35,
                   signal_fraction: float = 0.3, session_shift: float = 1.0, trial_noise: float = 0.5,
                   n_unlabeled_sessions: int = 0, seed: int = 0) -> EEGDataset:
    """Return an `EEGDataset` of synthetic trials.

    signal:          std of the class log-power offsets in the informative cells.
    signal_fraction: fraction of (channel, band) cells that carry class information.
    session_shift:   std of the per-session broadband log gain per channel (the per-band offset is half of it).
    trial_noise:     std of per-trial log-power jitter per (channel, band).
    n_unlabeled_sessions: extra sessions returned as `dataset.unlabeled`, generated with the same class patterns.
    """
    if n_classes < 2 or n_sessions < 2 or trials_per_class < 1 or n_channels < 1:
        raise ValueError("need n_classes >= 2, n_sessions >= 2, trials_per_class >= 1, n_channels >= 1")
    lo_s, hi_s = duration
    if not 0 < lo_s <= hi_s:
        raise ValueError(f"bad duration range {duration}")
    if SYNTH_BANDS[-1][1] >= fs / 2:
        raise ValueError(f"fs={fs} too low: the generator places power up to {SYNTH_BANDS[-1][1]} Hz")
    rng = np.random.default_rng(seed)
    nb = len(SYNTH_BANDS)
    informative = rng.random((n_channels, nb)) < signal_fraction
    informative[rng.integers(n_channels), rng.integers(nb)] = True       # at least one informative cell
    pattern = rng.normal(0, signal, (n_classes, n_channels, nb)) * informative

    def session(sess_id, labels):
        gain = rng.normal(0, session_shift, (n_channels, 1))
        offset = rng.normal(0, session_shift / 2, (n_channels, nb))
        dc = rng.normal(0, 20, (n_channels, 1))
        out = []
        for c in labels:
            n = int(round(fs * rng.uniform(lo_s, hi_s)))
            logp = pattern[c] + gain + offset + rng.normal(0, trial_noise, (n_channels, nb))
            out.append(_shape_noise(rng, n, fs, logp) + dc)
        return out

    trials, labels, sessions = [], [], []
    for s in range(1, n_sessions + 1):
        lab = rng.permutation(np.repeat(np.arange(n_classes), trials_per_class))
        trials += session(s, lab); labels += lab.tolist(); sessions += [s] * len(lab)
    unlabeled = None
    if n_unlabeled_sessions:
        u_trials, u_sess = [], []
        for s in range(n_sessions + 1, n_sessions + n_unlabeled_sessions + 1):
            lab = rng.permutation(np.repeat(np.arange(n_classes), trials_per_class))
            u_trials += session(s, lab); u_sess += [s] * len(lab)
        unlabeled = UnlabeledSplit(trials=u_trials, sessions=np.array(u_sess))
    params = dict(n_sessions=n_sessions, trials_per_class=trials_per_class, n_classes=n_classes, n_channels=n_channels,
                  fs=fs, duration=list(duration), signal=signal, signal_fraction=signal_fraction,
                  session_shift=session_shift, trial_noise=trial_noise, n_unlabeled_sessions=n_unlabeled_sessions, seed=seed)
    return EEGDataset(trials=trials, labels=np.array(labels), sessions=np.array(sessions), fs=fs,
                      ch_names=[f"ch{i + 1:02d}" for i in range(n_channels)],
                      label_names=[f"class_{i}" for i in range(n_classes)], unlabeled=unlabeled,
                      info={"source": "synthetic", "params": params,
                            "informative_cells": [list(map(int, ij)) for ij in np.argwhere(informative)]})


def _shape_noise(rng, n, fs, logp):
    """White noise (channels x n) shaped to a 1/f background times exp(logp) power inside each band."""
    spec = np.fft.rfft(rng.normal(size=(logp.shape[0], n)), axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    amp = np.broadcast_to(1.0 / np.sqrt(np.maximum(f, 1.0)), spec.shape).copy()
    for b, (lo, hi) in enumerate(SYNTH_BANDS):
        m = (f >= lo) & (f < hi)
        amp[:, m] *= np.exp(logp[:, b : b + 1] / 2)                     # amplitude is sqrt of power
    return np.fft.irfft(spec * amp, n=n, axis=1)
