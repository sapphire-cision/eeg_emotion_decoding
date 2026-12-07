import numpy as np
import pytest

from eegdecode.features import BANDS, bandpower, default_bands, mask_bad_channels, trial_psd, windowed_psd


@pytest.mark.parametrize("fs,n_ch,n", [(200.0, 31, 4000), (128.0, 8, 1500)])
def test_psd_shapes_follow_fs_and_length(fs, n_ch, n):
    x = np.random.default_rng(0).normal(size=(n_ch, n))
    f, p = trial_psd(x, fs)
    n_bins = int(fs) + 1                                          # 2 s window -> 0.5 Hz bins up to Nyquist
    assert p.shape == (n_ch, n_bins) and f[-1] == fs / 2
    fw, W = windowed_psd(x, fs)
    assert W.shape == ((n - int(2 * fs)) // int(fs) + 1, n_ch, n_bins)
    bands = default_bands(fs)
    bp = bandpower(p, f, bands)
    assert bp.shape == (n_ch, len(bands)) and np.isfinite(bp).all()


def test_default_bands_clip_to_nyquist():
    b = default_bands(128.0)
    assert b["hgamma"] == (45, 64.0) and len(b) == len(BANDS)
    assert "hgamma" not in default_bands(80.0) and default_bands(80.0)["gamma"] == (30, 40.0)


def test_empty_band_and_short_trial_raise():
    f = np.arange(0, 10.5, 0.5); psd = np.ones((2, len(f)))
    with pytest.raises(ValueError):
        bandpower(psd, f, {"far": (50, 60)})
    with pytest.raises(ValueError):
        windowed_psd(np.ones((2, 100)), 100.0)


def test_bandpower_recovers_injected_oscillation():
    fs = 128.0; t = np.arange(int(10 * fs)) / fs; rng = np.random.default_rng(1)
    x = rng.normal(size=(2, len(t))) * 0.1; x[0] += np.sin(2 * np.pi * 10 * t)
    f, W = windowed_psd(x, fs)
    bp = bandpower(W, f, default_bands(fs)).mean(0)
    alpha = list(default_bands(fs)).index("alpha")
    assert bp[0].argmax() == alpha and bp[0, alpha] > bp[1, alpha] + 3


def test_mask_bad_channels_replaces_with_good_mean():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(24, 12, 5)); bad = np.zeros((24, 12), bool); bad[:, 11] = True
    Fm = mask_bad_channels(F, bad)
    assert np.allclose(Fm[:, 11], F[:, :11].mean(1)) and np.array_equal(Fm[:, :11], F[:, :11])
    with pytest.raises(ValueError):
        mask_bad_channels(F, np.ones((24, 12), bool))
