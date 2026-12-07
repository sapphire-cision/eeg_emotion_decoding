"""Sequence models over per-window band-power vectors. Requires torch.

Inputs are lists of (n_win, d_in) float32 tensors of unequal length; outputs are (batch, n_cls) logits. Input width,
class count, and maximum sequence length are always passed in from the data.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def pad_batch(batch, device=None):
    """List of (L_i, d) tensors -> (X (B, Lmax, d), mask (B, Lmax) True where padded)."""
    L = max(len(x) for x in batch); d = batch[0].shape[1]
    X = torch.zeros(len(batch), L, d); mask = torch.ones(len(batch), L, dtype=torch.bool)
    for i, x in enumerate(batch):
        X[i, : len(x)] = x; mask[i, : len(x)] = False
    if device is not None:
        X, mask = X.to(device), mask.to(device)
    return X, mask


def _pool(h, mask, attn):
    """Masked mean and attention pooling over the window axis -> (B, 2d)."""
    valid = (~mask).float()[:, :, None]
    mean = (h * valid).sum(1) / valid.sum(1)
    a = attn(h).masked_fill(mask[:, :, None], -1e9).softmax(1)
    return torch.cat([mean, (h * a).sum(1)], 1)


def _encoder(d, heads, n_layers, p):
    # the nested-tensor fast path is not implemented for padded masks on every backend (e.g. MPS)
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=p, batch_first=True), n_layers,
                                 enable_nested_tensor=False)


class WindowGRU(nn.Module):
    """GRU over the window sequence; mean of hidden states concatenated with the final state."""

    def __init__(self, d_in, n_cls, d=32, n_layers=1, p=0.3):
        super().__init__()
        self.gru = nn.GRU(d_in, d, num_layers=n_layers, batch_first=True, dropout=p if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(p); self.fc = nn.Linear(2 * d, n_cls)

    def forward(self, batch):
        X, mask = pad_batch(batch, next(self.parameters()).device)
        lengths = (~mask).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(X, lengths, batch_first=True, enforce_sorted=False)
        out, hN = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=X.shape[1])
        valid = (~mask).float()[:, :, None]
        mean = (out * valid).sum(1) / valid.sum(1)
        return self.fc(self.drop(torch.cat([mean, hN[-1]], 1)))


class WindowAttention(nn.Module):
    """Linear embed -> learned positional encoding -> Transformer encoder -> mean + attention pooling -> head."""

    def __init__(self, d_in, n_cls, max_len, d=64, heads=4, n_layers=2, p=0.3):
        super().__init__()
        self.embed = nn.Linear(d_in, d); self.pos = nn.Parameter(torch.zeros(max_len, d)); nn.init.normal_(self.pos, std=0.02)
        self.enc = _encoder(d, heads, n_layers, p)
        self.attn = nn.Linear(d, 1); self.drop = nn.Dropout(p); self.fc = nn.Linear(2 * d, n_cls)

    def forward(self, batch):
        X, mask = pad_batch(batch, next(self.parameters()).device)
        if X.shape[1] > self.pos.shape[0]:
            raise ValueError(f"sequence of {X.shape[1]} windows exceeds max_len {self.pos.shape[0]}")
        h = self.enc(self.embed(X) + self.pos[: X.shape[1]], src_key_padding_mask=mask)
        return self.fc(self.drop(_pool(h, mask, self.attn)))


class ResidualSeq(nn.Module):
    """logits = linear(trial mean) + correction(window deviations).

    The linear branch is initialized from the fold's ridge solution and the correction head is zero-initialized, so at
    step 0 this model reproduces the ridge classifier exactly; training can only add a sequence-dependent correction.
    Input sequences are (n_win, 2*d_feat): columns [:d_feat] repeat the trial mean, [d_feat:] are per-window deviations.
    """

    def __init__(self, d_in, n_cls, max_len, d=64, heads=4, n_layers=1, p=0.3, freeze_linear=False):
        super().__init__()
        if d_in % 2:
            raise ValueError(f"d_in must be 2 * d_feat, got {d_in}")
        self.d_feat = d_in // 2
        self.lin = nn.Linear(self.d_feat, n_cls)
        self.freeze_linear = freeze_linear
        self.embed = nn.Linear(self.d_feat, d); self.pos = nn.Parameter(torch.zeros(max_len, d)); nn.init.normal_(self.pos, std=0.02)
        self.enc = _encoder(d, heads, n_layers, p)
        self.attn = nn.Linear(d, 1); self.drop = nn.Dropout(p)
        self.out = nn.Linear(2 * d, n_cls)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)          # correction starts at exactly zero

    def load_ridge(self, coef, intercept):
        with torch.no_grad():
            self.lin.weight.copy_(torch.as_tensor(coef, dtype=self.lin.weight.dtype))
            self.lin.bias.copy_(torch.as_tensor(intercept, dtype=self.lin.bias.dtype))
        if self.freeze_linear:
            for p_ in self.lin.parameters():
                p_.requires_grad = False

    def forward(self, batch):
        X, mask = pad_batch(batch, next(self.parameters()).device)
        m = X[:, 0, : self.d_feat]                                              # the trial mean (identical in every window)
        dev = X[:, :, self.d_feat :]
        h = self.enc(self.embed(dev) + self.pos[: X.shape[1]], src_key_padding_mask=mask)
        return self.lin(m) + self.out(self.drop(_pool(h, mask, self.attn)))


def build(kind, d_in, n_cls, max_len, **hp):
    if kind == "gru":
        return WindowGRU(d_in, n_cls, d=hp.get("width", 32), n_layers=hp.get("depth", 1), p=hp.get("dropout", 0.3))
    if kind == "attn":
        return WindowAttention(d_in, n_cls, max_len, d=hp.get("width", 64), n_layers=hp.get("depth", 2), p=hp.get("dropout", 0.3))
    raise ValueError(f"unknown sequence model {kind!r}")


def train_one(kind, hp, seqs, yi, train_idx, seed, device, n_cls, epochs=None, batch_size=16, augment=None):
    """Train a fresh model on train_idx for a fixed number of epochs (no held-out early stopping). Returns the model.

    n_cls is passed explicitly: inferring it from the training labels would shrink the head whenever a class is absent
    from a fold. max_len is the longest sequence in `seqs`; lengths carry no label information.
    augment: optional callable (list of tensors, labels tensor) -> (list of tensors, targets) applied per batch.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    epochs = epochs or hp.get("epochs", 30); lr = hp.get("lr", 1e-3)
    net = build(kind, d_in=seqs[0].shape[1], n_cls=n_cls, max_len=max(len(s) for s in seqs), **hp).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train(); perm = rng.permutation(train_idx)
        for b in range(0, len(perm), batch_size):
            idx = perm[b : b + batch_size]; xb = [seqs[i] for i in idx]; yb = yi[idx]
            if augment is not None:
                xb, yb = augment(xb, yb)
            opt.zero_grad(); logits = net(xb)
            loss = lossf(logits, yb.to(device)) if yb.dim() == 1 else -(yb.to(device) * logits.log_softmax(1)).sum(1).mean()
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, seqs, idx, batch_size=64):
    out = []
    for b in range(0, len(idx), batch_size):
        out.append(torch.softmax(net([seqs[i] for i in idx[b : b + batch_size]]), 1).cpu().numpy())
    return np.concatenate(out)
