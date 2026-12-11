"""Semiparametric cascade: ST-EBMF followed by local residual correction (LRC), slow band.

Stage 1 (parametric, identifiable): ST-EBMF estimates beatwise amplitudes of a fixed
prefix template with EB shrinkage.
Stage 2 (nonparametric, beat-to-beat unidentifiable part): the 0-5.5 Hz residual after
stage 1 still holds the beat-locked *average* shape error (prefix template noise,
latency/shape drift, the mean effect of latency jitter). For each beat the median of
neighbouring residual epochs (current beat excluded) estimates it. The local template is
James-Stein shrunk toward zero per lead: factor max(0, 1 - 1/snr), snr = mean template
power / sampling variance of the median ((pi/2) * mean epoch variance / n). No per-beat
freedom is added.

Fixed in advance: window +-30 beats (symmetric) or previous 60 beats (past-only template);
epoch -30..+107 samples (ST-EBMF support); 5.5 Hz zero-phase low-pass (ST-EBMF split).
The final low-pass of the correction needs ~0.3 s look-ahead, so the past-only variant is
low-latency rather than strictly causal.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 256
PRE, POST = 30, 107
_SOS = signal.butter(4, 5.5, fs=FS, btype="lowpass", output="sos")
L = PRE + POST
_W = np.ones(L)
_W[:16] = np.sin(np.linspace(0, np.pi / 2, 16)) ** 2
_W[-16:] = _W[:16][::-1]


def local_residual_correction(r, p, causal=False, js=True, half=30, min_beats=10, return_pred=False):
    r = np.asarray(r, float)
    N, C = r.shape
    p = np.asarray(p, int)
    ok = p[(p >= PRE) & (p + POST < N)]
    if len(ok) < min_beats + 1:
        return r.copy()
    rl = signal.sosfiltfilt(_SOS, r, axis=0)
    E = np.stack([rl[k - PRE:k + POST] for k in ok])
    base = np.linspace(0, 1, L)[:, None]
    num = np.zeros_like(r); den = np.zeros(N)
    for i, k in enumerate(ok):
        ids = (np.arange(max(0, i - 2 * half), i) if causal else
               np.r_[np.arange(max(0, i - half), i), np.arange(i + 1, min(len(ok), i + half + 1))])
        if len(ids) < min_beats:
            continue
        Ei = E[ids]
        t = np.median(Ei, axis=0)
        t = t - (t[:5].mean(0) * (1 - base) + t[-5:].mean(0) * base)
        if js:
            var_med = (np.pi / 2) * Ei.var(axis=0, ddof=1).mean(0) / len(ids)
            snr = np.mean(t ** 2, axis=0) / np.maximum(var_med, 1e-12)
            t = t * np.maximum(0.0, 1.0 - 1.0 / np.maximum(snr, 1e-12))[None, :]
        num[k - PRE:k + POST] += t * _W[:, None]
        den[k - PRE:k + POST] += _W
    pred = np.where(den[:, None] > 1e-6, num / np.maximum(den, 1e-6)[:, None], 0.0)
    pred = signal.sosfiltfilt(_SOS, pred, axis=0)
    return (r - pred, pred) if return_pred else r - pred
