import numpy as np
import pytest

from eegdecode.preprocess import apply_car, detect_bad_channels, filter_trial


def test_filter_removes_dc():
    x = np.random.default_rng(0).normal(size=(4, 2000)) + 50
    assert abs(filter_trial(x, 200.0, 1.0, None).mean()) < 0.1


def test_bad_channel_detection_flags_only_the_outlier():
    rng = np.random.default_rng(1)
    logstd = rng.normal(size=(24, 12)); logstd[:, 7] += 6; sess = np.ones(24, int)
    bad = detect_bad_channels(logstd, sess)
    assert bad[1][7] and bad[1].sum() == 1


def test_bad_channel_detection_is_per_session():
    rng = np.random.default_rng(2)
    logstd = rng.normal(size=(40, 10)); sess = np.repeat([1, 2], 20); logstd[sess == 2, 3] += 6
    bad = detect_bad_channels(logstd, sess)
    assert not bad[1].any() and bad[2][3] and bad[2].sum() == 1


def test_car_uses_good_channels_only():
    x = np.arange(12.0).reshape(3, 4); good = np.array([True, True, False])
    y = apply_car(x, good)
    assert np.allclose(y[:2].mean(0), 0) and not np.allclose(y[2], 0)
    with pytest.raises(ValueError):
        apply_car(x, np.zeros(3, bool))
