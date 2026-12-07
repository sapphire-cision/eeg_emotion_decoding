"""Spectral features. Window lengths are given in seconds and converted with the dataset's sampling rate, so nothing
here assumes a particular fs, channel count, or trial length.

Default recipe: 2 s Hann windows (0.5 Hz bins), 50% overlap, log band power per window, averaged over windows.
Averaging per-window log power (rather than taking one Welch PSD of the whole trial) weights every 2 s of the
trial equally regardless of trial length.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45), "hgamma": (45, 100)}


def default_bands(fs: float, bands: dict | None = None) -> dict:
    """`bands` (default BANDS) with upper edges clipped to Nyquist; bands starting at or above Nyquist are dropped."""
    nyq = fs / 2
    out = {k: (lo, min(hi, nyq)) for k, (lo, hi) in (bands or BANDS).items() if lo < nyq}
    if not out:
        raise ValueError(f"no band lies below Nyquist ({nyq} Hz)")
    return out


def _nperseg(fs: float, win_sec: float) -> int:
    n = int(round(fs * win_sec))
    if n < 2:
        raise ValueError(f"window of {win_sec} s at {fs} Hz is shorter than 2 samples")
    return n


def trial_psd(x: np.ndarray, fs: float, win_sec: float = 2.0, fmax: float | None = None):
    """Welch PSD of a whole trial (channels x time), 50% overlap -> (freqs, (channels, freqs))."""
    nperseg = _nperseg(fs, win_sec)
    if x.shape[1] < nperseg:
        raise ValueError(f"trial shorter than one window ({x.shape[1]} < {nperseg})")
    f, p = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    keep = f <= (fmax if fmax is not None else fs / 2)
    return f[keep], p[:, keep].astype(np.float32)


def windowed_psd(x: np.ndarray, fs: float, win_sec: float = 2.0, step_sec: float = 1.0, fmax: float | None = None):
    """PSD per window -> (freqs, (n_win, channels, freqs)). Each window is one Hann periodogram."""
    win, step = _nperseg(fs, win_sec), _nperseg(fs, step_sec)
    n = x.shape[1]
    starts = np.arange(0, n - win + 1, step)
    if len(starts) == 0:
        raise ValueError(f"trial shorter than one window ({n} < {win})")
    keep = None
    out = []
    for s in starts:
        f, p = welch(x[:, s : s + win], fs=fs, nperseg=win, noverlap=0, axis=1)
        keep = f <= (fmax if fmax is not None else fs / 2)
        out.append(p[:, keep])
    return f[keep], np.stack(out).astype(np.float32)


def bandpower(psd: np.ndarray, f: np.ndarray, bands: dict, log: bool = True) -> np.ndarray:
    """psd (..., channels, freqs) -> (..., channels, n_bands) mean power per band."""
    cols = []
    for name, (lo, hi) in bands.items():
        m = (f >= lo) & (f < hi)
        if not m.any():
            raise ValueError(f"band {name} ({lo}-{hi} Hz) contains no frequency bins")
        cols.append(psd[..., m].mean(-1))
    bp = np.stack(cols, -1)
    return np.log(bp + 1e-20) if log else bp


def mask_bad_channels(F: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """F (trials, channels, ...); bad (trials, channels) bool. Replace bad-channel rows by the trial's mean over good
    channels. Used instead of dropping channels so that the feature dimension stays fixed across sessions."""
    F = F.copy()
    for i in np.where(bad.any(1))[0]:
        g = ~bad[i]
        if not g.any():
            raise ValueError(f"trial {i}: every channel is marked bad")
        F[i, bad[i]] = F[i, g].mean(0)
    return F
