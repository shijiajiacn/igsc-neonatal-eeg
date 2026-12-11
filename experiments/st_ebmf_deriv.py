"""ST-EBMF with time-derivative (first-order shift) bases.

A beat whose slow tail is delayed by delta satisfies, to first order,
    s * Phi_slow(t - delta) ~= s * Phi_slow(t) - s * delta * Phi_slow'(t).
We append tau0 * dPhi_slow/dt (and optionally tau0 * dPhi_fast/dt) as extra bases.
Their coefficients c = -g * delta / tau0 are signed, so they are not clipped to [0, 10]
like the amplitude gains; instead |c| <= (delta_max / tau0) * g of the parent basis.
Everything else (prefix-only calibration, AR(12) whitening, joint overlap solve,
MP-thresholded EB shrinkage over D = K*C coordinates, chi2 Huber bound) is unchanged
and reuses the release implementation. Release code is imported read-only.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from experiments import cal, fs
from projection import broadband_gain
from robust_cardiac import fit_overlap_kernel
from run_corrected import render
from st_ebmf import (_build_mv_shrinkage, _solve_beat_gains, apply_whitener, fit_ar_whitener,
                     hp_drift_free, split_template_spectral)

TAU0 = 0.05        # s, scales derivative bases to amplitude-like magnitude
DELTA_MAX = 0.06   # s, largest shift the derivative coefficient may represent
# basis index -> parent amplitude basis for signed derivative coefficients
PARENT = {"none": {}, "slow": {2: 1}, "both": {2: 1, 3: 0}}


def _smooth_window(L, edge=24):
    w = np.ones(L)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, edge))
    w[:edge] = ramp; w[-edge:] = ramp[::-1]
    return w


def make_bases(T, which):
    """Version 2: derivatives are taken from the low-passed template BEFORE the 8-sample
    edge taper and multiplied by a smooth 24-sample raised-cosine window. Version 1
    differentiated the tapered Phi_slow; whitening then concentrated 86-99% of the
    derivative-basis energy in the edge taper (a defect), so v1 results are superseded."""
    Phi = split_template_spectral(T, fs_hz=fs, split_hz=5.5)  # (L, 2, C): fast, slow
    if which == "none":  # reproduces release ST-EBMF (K = 2)
        return Phi
    from scipy import signal as _sg
    sos = _sg.butter(4, 5.5, fs=fs, btype="lowpass", output="sos")
    pad = 64
    Tp = np.vstack([np.zeros((pad, T.shape[1])), T, np.zeros((pad, T.shape[1]))])
    slow_raw = _sg.sosfiltfilt(sos, Tp, axis=0)
    win = _smooth_window(len(T))[:, None]
    d_slow = (TAU0 * fs * np.gradient(slow_raw, axis=0))[pad:pad + len(T)] * win
    extra = [d_slow]
    if which == "both":
        fast_raw = Tp - slow_raw
        extra.append((TAU0 * fs * np.gradient(fast_raw, axis=0))[pad:pad + len(T)] * win)
    return np.concatenate([Phi, np.stack(extra, axis=1)], axis=1)


def calibrate(y_cal_in, p_cal_in, which="slow", pre=30, post=107):
    n_cal_samp = min(int(cal), len(y_cal_in))
    y_cal = np.asarray(y_cal_in[:n_cal_samp], dtype=float).copy()
    C = y_cal.shape[1]; L = pre + post
    p_all = np.asarray(p_cal_in, dtype=int)
    p_all = p_all[(p_all >= 0) & (p_all < n_cal_samp)].copy()
    interior = (p_all >= pre) & (p_all + post < n_cal_samp)
    p_int = p_all[interior]
    if len(p_int) < 10:
        return None
    y_clean = hp_drift_free(y_cal, fs)
    T, _ = fit_overlap_kernel(y_cal, p_all, np.ones((len(p_all), C)), fs, calibration=n_cal_samp / fs, smooth=18.0)
    B0 = broadband_gain(y_cal[p_int[:, None] + np.arange(-pre, post)], T)
    res = hp_drift_free(render(y_cal, p_int, T, 0.5 * (B0 + np.median(B0, 0)), np.ones((len(p_int), C))), fs)
    ar, sig = fit_ar_whitener(res, order=12)
    yw = apply_whitener(y_clean, ar, sig); rw = apply_whitener(res, ar, sig)

    Phi_raw = make_bases(T, which); K = Phi_raw.shape[1]
    L_ext = L + 32
    Phi_w = np.zeros((L_ext, K, C))
    for k in range(K):
        padded = np.vstack([np.zeros((32, C)), Phi_raw[:, k, :], np.zeros((32, C))])
        Phi_w[:, k, :] = apply_whitener(hp_drift_free(padded, fs), ar, sig)[32:32 + L_ext]

    G_cal, grams = _solve_beat_gains(yw, p_all, Phi_w, pre, L_ext, True)
    D = K * C
    Z = np.transpose(G_cal, (0, 2, 1)).reshape(len(p_all), D)[interior]
    starts = np.arange(24, len(rw) - L_ext, max(1, L // 4))
    U = np.zeros((len(starts), D))
    Ginv = [np.linalg.inv(g + 1e-6 * np.eye(K)) for g in grams]
    for i, st in enumerate(starts):
        seg = rw[st:st + L_ext]
        for c in range(C):
            U[i, c * K:(c + 1) * K] = Ginv[c] @ (Phi_w[:, :, c].T @ seg[:, c])
    V_eta = np.cov(U.T, ddof=1)
    mu = np.median(Z, axis=0)
    Zc = Z - mu; mad = 1.4826 * np.median(np.abs(Zc), axis=0) + 1e-6
    S_tot = np.cov(np.clip(Zc, -3.5 * mad, 3.5 * mad).T, ddof=1)
    W_mv, S_inv, snr = _build_mv_shrinkage(S_tot, V_eta, len(Z), c_mp=0.30)
    W_in, S_in = [], []
    for c in range(C):
        s = slice(c * K, (c + 1) * K)
        Wc, Sc, _ = _build_mv_shrinkage(S_tot[s, s], V_eta[s, s], len(Z), c_mp=0.30)
        W_in.append(Wc); S_in.append(Sc)
    return dict(T=T, Phi_raw=Phi_raw, Phi_w=Phi_w, ar=ar, sig=sig, V_eta=V_eta, mu_z=mu, S_tot=S_tot,
                W_mv=W_mv, S_inv=S_inv, W_in=W_in, S_in=S_in, K=K, C=C, pre=pre, post=post, L_ext=L_ext,
                which=which, rad_mv=float(np.sqrt(stats.chi2.ppf(.999, D))),
                rad_in=float(np.sqrt(stats.chi2.ppf(.999, K))), eff_rank=float(np.sum(snr > 0)))


def _clip(G, parents):
    """G: (beats, K, C). Amplitude bases in [0, 10]; derivative bases bounded by parent gain."""
    K = G.shape[1]
    amp = [k for k in range(K) if k not in parents]
    G[:, amp, :] = np.clip(G[:, amp, :], 0, 10)
    lim = DELTA_MAX / TAU0
    for k, par in parents.items():
        bound = lim * G[:, par, :]
        G[:, k, :] = np.clip(G[:, k, :], -bound, bound)
    return G


def apply(y, p, m, mode="mv_eb", use_huber=True):
    if m is None or len(p) < 4:
        return y.copy()
    n, C = y.shape; K = m["K"]; D = K * C
    yw = apply_whitener(hp_drift_free(y, fs), m["ar"], m["sig"])
    G, _ = _solve_beat_gains(yw, p, m["Phi_w"], m["pre"], m["L_ext"], True)
    nb = len(p)
    Z = np.transpose(G, (0, 2, 1)).reshape(nb, D)
    inn = Z - m["mu_z"]
    if mode == "indep_eb":
        Zh = np.zeros_like(Z)
        for c in range(C):
            s = slice(c * K, (c + 1) * K); ic = inn[:, s]
            hw = np.minimum(1, m["rad_in"] / np.maximum(np.sqrt(np.maximum(np.sum((ic @ m["S_in"][c]) * ic, 1), 0)), 1e-6))[:, None] if use_huber else 1.0
            Zh[:, s] = m["mu_z"][s] + (hw * ic) @ m["W_in"][c].T
    else:
        hw = np.minimum(1, m["rad_mv"] / np.maximum(np.sqrt(np.maximum(np.sum((inn @ m["S_inv"]) * inn, 1), 0)), 1e-6))[:, None] if use_huber else 1.0
        Zh = m["mu_z"] + (hw * inn) @ m["W_mv"].T
    Gh = _clip(np.transpose(Zh.reshape(nb, C, K), (0, 2, 1)), PARENT[m["which"]])
    Phi = m["Phi_raw"]; pre, post = m["pre"], m["post"]
    out = y.copy()
    for j, bp_ in enumerate(p):
        a = max(int(bp_) - pre, 0); b = min(int(bp_) + post, n)
        st = slice(a - int(bp_) + pre, b - int(bp_) + pre)
        out[a:b] -= np.einsum("lkc,kc->lc", Phi[st], Gh[j])
    return out


def st_ebmf_deriv(y, p, which="slow", mode="mv_eb"):
    m = calibrate(y[:cal], p[p < cal], which=which)
    return apply(y, p, m, mode=mode)
