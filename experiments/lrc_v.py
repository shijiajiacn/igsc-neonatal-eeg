"""Band-generic LRC with selectable shrinkage (development module; lrc.py unchanged).
shrink: 'js'   per-lead positive-part JS over the whole epoch (lrc.py behaviour)
        'none' plain neighbour median
        'pw'   per-sample positive-part shrinkage t_j * max(0, 1 - v_j / t_j^2)
        'js_k' per-lead JS with factor max(0, 1 - k/snr)"""
import numpy as np
from scipy import signal
FS = 256; PRE, POST = 30, 107; L = PRE + POST
LP = signal.butter(4, 5.5, fs=FS, btype="lowpass", output="sos")
HP = signal.butter(4, 5.5, fs=FS, btype="highpass", output="sos")


def taper(edge):
    w = np.ones(L); w[:edge] = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2; w[-edge:] = w[:edge][::-1]; return w


def lrc(r, p, sos=LP, shrink="js", k=1.0, half=30, min_beats=10, edge=16, pre=PRE, post=POST, detrend=True, smooth=1):
    """detrend: remove the line through the template end points; smooth: samples over which
    t^2 and v are averaged before the per-sample positive-part factor (shrink='pw')."""
    from scipy.ndimage import uniform_filter1d
    r = np.asarray(r, float); N, C = r.shape; p = np.asarray(p, int)
    ok = p[(p >= pre) & (p + post < N)]
    if len(ok) < min_beats + 1: return r.copy()
    Lx = pre + post
    rl = signal.sosfiltfilt(sos, r, axis=0)
    E = np.stack([rl[q - pre:q + post] for q in ok]); base = np.linspace(0, 1, Lx)[:, None]
    W = np.ones(Lx); W[:edge] = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2; W[-edge:] = W[:edge][::-1]
    num = np.zeros_like(r); den = np.zeros(N)
    for i, q in enumerate(ok):
        ids = np.r_[np.arange(max(0, i - half), i), np.arange(i + 1, min(len(ok), i + half + 1))]
        if len(ids) < min_beats: continue
        Ei = E[ids]; t = np.median(Ei, 0)
        if detrend:
            t = t - (t[:5].mean(0) * (1 - base) + t[-5:].mean(0) * base)
        if shrink != "none":
            v = (np.pi / 2) * Ei.var(0, ddof=1) / len(ids)
            if shrink == "pw":
                tt, vv = (t ** 2, v) if smooth <= 1 else (uniform_filter1d(t ** 2, smooth, axis=0, mode='nearest'), uniform_filter1d(v, smooth, axis=0, mode='nearest'))
                t = t * np.maximum(0, 1 - vv / np.maximum(tt, 1e-12))
            else:
                snr = np.mean(t ** 2, 0) / np.maximum(v.mean(0), 1e-12)
                t = t * np.maximum(0, 1 - k / np.maximum(snr, 1e-12))[None, :]
        num[q - pre:q + post] += t * W[:, None]; den[q - pre:q + post] += W
    pred = np.where(den[:, None] > 1e-6, num / np.maximum(den, 1e-6)[:, None], 0.0)
    return r - signal.sosfiltfilt(sos, pred, axis=0)
