import numpy as np
import pytest


def make_toy(n_sess=4, per=12, d=10, signal=2.0, seed=0):
    """Sessions with distinct offsets and scales, plus a class signal in the first two features.

    Each call owns its rng, so results do not depend on test order."""
    rng = np.random.default_rng(seed)
    sess = np.repeat(np.arange(1, n_sess + 1), per); y = np.tile(np.array([0, 1, 2]), per * n_sess // 3)
    X = rng.normal(size=(len(y), d)); X[y == 0, 0] += signal; X[y == 1, 1] += signal
    for s in np.unique(sess):
        X[sess == s] = X[sess == s] * (1 + s) + 5 * s
    return X, y, sess


@pytest.fixture
def toy():
    return make_toy()
