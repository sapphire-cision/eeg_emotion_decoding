"""Dataset interface. Every loader, synthetic or real, returns an `EEGDataset`; nothing downstream knows where the
data came from.

Trials are a ragged list of (channels x samples) arrays because trial length varies in most emotion paradigms
(one trial per stimulus clip). Trial length is always taken from the array itself, never from event timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class UnlabeledSplit:
    """Trials without labels, e.g. a blind held-out session. They can feed per-session normalization statistics
    (transductive) but are never used for fitting a classifier or selecting hyperparameters."""

    trials: list[np.ndarray]
    sessions: np.ndarray
    subjects: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "sessions", np.asarray(self.sessions))
        if self.subjects is not None:
            object.__setattr__(self, "subjects", np.asarray(self.subjects))
        if len(self.trials) != len(self.sessions):
            raise ValueError(f"unlabeled split: {len(self.trials)} trials but {len(self.sessions)} session ids")
        if self.subjects is not None and len(self.subjects) != len(self.trials):
            raise ValueError(f"unlabeled split: {len(self.trials)} trials but {len(self.subjects)} subject ids")


@dataclass(frozen=True)
class EEGDataset:
    """Labeled EEG trials plus the metadata the pipeline needs.

    trials:      list of float arrays, each (n_channels, n_samples_i); lengths may differ.
    labels:      (n_trials,) integer class indices into `label_names`.
    sessions:    (n_trials,) session ids; the unit of cross-validation and of per-session normalization.
    fs:          sampling rate in Hz.
    ch_names:    channel names, length n_channels.
    label_names: class names, index i is class i.
    subjects:    optional (n_trials,) subject ids.
    unlabeled:   optional `UnlabeledSplit`.
    info:        free-form provenance (source, version, preprocessing already applied).
    """

    trials: list[np.ndarray]
    labels: np.ndarray
    sessions: np.ndarray
    fs: float
    ch_names: list[str]
    label_names: list[str]
    subjects: np.ndarray | None = None
    unlabeled: UnlabeledSplit | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "labels", np.asarray(self.labels))
        object.__setattr__(self, "sessions", np.asarray(self.sessions))
        if self.subjects is not None:
            object.__setattr__(self, "subjects", np.asarray(self.subjects))
        self.validate()

    @property
    def n_trials(self) -> int:
        return len(self.trials)

    @property
    def n_channels(self) -> int:
        return len(self.ch_names)

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    @property
    def lengths(self) -> np.ndarray:
        return np.array([t.shape[1] for t in self.trials])

    def validate(self) -> None:
        """Raise on any inconsistency. Called on construction, so a loader cannot hand over a malformed dataset."""
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        n = len(self.trials)
        if n == 0:
            raise ValueError("dataset has no trials")
        for name, arr in (("labels", self.labels), ("sessions", self.sessions)):
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({n},)")
        if self.subjects is not None and self.subjects.shape != (n,):
            raise ValueError(f"subjects has shape {self.subjects.shape}, expected ({n},)")
        if len(set(self.ch_names)) != len(self.ch_names):
            raise ValueError("channel names are not unique")
        if not np.issubdtype(self.labels.dtype, np.integer):
            raise ValueError(f"labels must be integer class indices, got dtype {self.labels.dtype}")
        if self.labels.min() < 0 or self.labels.max() >= self.n_classes:
            raise ValueError(f"labels outside 0..{self.n_classes - 1}")
        _check_trials(self.trials, self.n_channels, "labeled")
        if self.unlabeled is not None:
            _check_trials(self.unlabeled.trials, self.n_channels, "unlabeled")


def _check_trials(trials, n_channels, where):
    for i, t in enumerate(trials):
        if not isinstance(t, np.ndarray) or t.ndim != 2:
            raise ValueError(f"{where} trial {i}: expected a 2-D array (channels x samples)")
        if t.shape[0] != n_channels:
            raise ValueError(f"{where} trial {i}: {t.shape[0]} channels, expected {n_channels}")
        if not np.isfinite(t).all():
            raise ValueError(f"{where} trial {i}: non-finite samples")


def unpad_trials(X: np.ndarray) -> list[np.ndarray]:
    """Split a padded (trials, channels, time) array into a ragged list.

    Padding is any non-finite value (NaN or -inf) and must be trailing only: a non-finite sample followed by a finite
    one raises, since that is a gap in the recording and silently truncating it would misalign the trial.
    """
    if X.ndim != 3:
        raise ValueError(f"expected (trials, channels, time), got shape {X.shape}")
    fin = np.isfinite(X).all(1)                          # (trials, time): finite on every channel
    lengths = fin.sum(1)
    out = []
    for i, n in enumerate(lengths):
        if not fin[i, :n].all() or fin[i, n:].any():
            raise ValueError(f"trial {i}: padding is not trailing")
        out.append(X[i, :, :n])
    return out
