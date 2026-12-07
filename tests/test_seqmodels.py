import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eegdecode.augment import compose, feature_dropout, mixup_same_session, random_crop, time_shift  # noqa: E402
from eegdecode.features import bandpower, default_bands, windowed_psd  # noqa: E402
from eegdecode.seqmodels import ResidualSeq, build, pad_batch, predict, train_one  # noqa: E402
from eegdecode.synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def seq_data():
    """Per-window log band-power sequences from synthetic trials of unequal length."""
    ds = make_synthetic(n_sessions=2, trials_per_class=3, n_classes=3, n_channels=4, seed=2)
    bands = default_bands(ds.fs); seqs = []
    for x in ds.trials:
        f, W = windowed_psd(x, ds.fs)
        seqs.append(torch.from_numpy(bandpower(W, f, bands).reshape(len(W), -1).astype(np.float32)))
    return seqs, torch.as_tensor(ds.labels), ds.sessions, ds.n_classes


def test_pad_batch_masks_padding(seq_data):
    seqs = seq_data[0][:3]; X, mask = pad_batch(seqs)
    assert X.shape == (3, max(len(s) for s in seqs), seqs[0].shape[1])
    assert [int((~m).sum()) for m in mask] == [len(s) for s in seqs]


@pytest.mark.parametrize("kind", ["gru", "attn"])
def test_models_take_shapes_from_data(seq_data, kind):
    seqs, y, _, n_cls = seq_data
    net = build(kind, d_in=seqs[0].shape[1], n_cls=n_cls, max_len=max(len(s) for s in seqs)).eval()
    assert net(seqs[:5]).shape == (5, n_cls)


def test_attention_rejects_sequences_longer_than_max_len(seq_data):
    seqs = seq_data[0]
    net = build("attn", d_in=seqs[0].shape[1], n_cls=3, max_len=2).eval()
    with pytest.raises(ValueError):
        net(seqs[:2])


def test_residual_seq_reproduces_linear_solution_at_init(seq_data):
    seqs, _, _, n_cls = seq_data; d = seqs[0].shape[1]
    inp = [torch.cat([s.mean(0, keepdim=True).expand(len(s), d), s - s.mean(0)], 1) for s in seqs[:4]]
    net = ResidualSeq(2 * d, n_cls, max_len=max(len(s) for s in seqs)).eval()
    coef = np.random.default_rng(0).normal(size=(n_cls, d)); b = np.arange(n_cls, dtype=float)
    net.load_ridge(coef, b)
    expected = np.stack([coef @ s.mean(0).numpy() + b for s in seqs[:4]])
    assert np.allclose(net(inp).detach().numpy(), expected, atol=1e-4)


def test_train_one_and_predict_return_probabilities(seq_data):
    seqs, y, _, n_cls = seq_data; idx = np.arange(len(seqs))
    net = train_one("gru", {"epochs": 2}, seqs, y, idx[:12], seed=0, device="cpu", n_cls=n_cls)
    p = predict(net, seqs, idx[12:])
    assert p.shape == (len(idx) - 12, n_cls) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_augmentations_keep_contract(seq_data):
    seqs, y, sess, n_cls = seq_data; rng = np.random.default_rng(0)
    shifted, _ = time_shift(seqs, y, max_shift=2, rng=rng)
    assert all(len(a) - len(b) in (0, 1, 2) for a, b in zip(seqs, shifted, strict=True))
    cropped, _ = random_crop(seqs, y, rng=rng)
    assert all(min(len(s), 4) <= len(c) <= len(s) for s, c in zip(seqs, cropped, strict=True))
    dropped, _ = feature_dropout(seqs, y, p=0.5, rng=rng)
    assert all(d.shape == s.shape for d, s in zip(dropped, seqs, strict=True))
    mixed, soft = mixup_same_session(seqs, y, sess, n_cls=n_cls, rng=rng)
    assert soft.shape == (len(seqs), n_cls) and torch.allclose(soft.sum(1), torch.ones(len(seqs)))
    out, yy = compose(lambda s, t: time_shift(s, t, rng=rng), lambda s, t: feature_dropout(s, t, rng=rng))(seqs, y)
    assert len(out) == len(seqs) and yy is y
