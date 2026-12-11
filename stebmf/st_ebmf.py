"""Strictly Prefix-Calibrated (0-30 s Bit-Exact Invariant) Multichannel Empirical Bayes
Cardiac Artifact Subtraction (`ST-EBMF`) and Controlled Mechanism Baselines.

Key software guarantees verified by `verify_prefix_invariance()`:
  1. Strict 0-30 s prefix invariance: `calibrate_st_ebmf` and `calibrate_eeg_only_sb`
     accept ONLY `y[:cal]` and anchors strictly inside `[0, cal)`. Modifying or negating
     any sample or beat anchor at `t >= 30 s` produces exact 0.0 difference across all
     calibrated quantities (`T`, `ar_coefs`, `V_eta`, `mu_z`, `S_tot`, `W_mv`, `alpha_sb`).
  2. Clean single-factor toggles on identical templates and anchors:
     - `use_whitening` (AR(12) pre-whitening On vs Off)
     - `use_overlap` (joint sparse banded overlap solve On vs Off)
     - `mode` (`"mv_eb"` 8x8 multichannel vs `"indep_eb"` 2x2 per-lead vs `"no_eb"` regularized GLS)
     - `use_huber` (Mahalanobis Huber innovation bound On vs Off)
  3. 3-PC OBS-style baselines (`obs_niazy`) supporting both epoch-wise projection
     (`solve_overlap=False`) and joint sparse overlap regression (`solve_overlap=True`).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
import numpy as np
from scipy import linalg, signal, sparse, stats
from scipy.sparse.linalg import spsolve

from experiments import cal, excerpt_dir, fs
from projection import broadband_gain, center_template
from robust_cardiac import fit_overlap_kernel, track
from run_corrected import render


def channel_labels(sid: int) -> list[str]:
    """Read ground-truth EEG channel labels from `eeg{sid}_provenance.json`."""
    pfile = Path(excerpt_dir) / f"eeg{sid}_provenance.json"
    if pfile.exists():
        meta = json.loads(pfile.read_text(encoding="utf-8"))
        ch = [c.replace("EEG ", "").replace("-REF", "-Ref") for c in meta.get("selected_channels", [])[:4]]
        if len(ch) == 4:
            return ch
    return ["F3-Ref", "F4-Ref", "C3-Ref", "C4-Ref"]


def hp_drift_free(X: np.ndarray, fs_hz: float = 256.0) -> np.ndarray:
    """Zero-phase 2nd-order 0.35 Hz Butterworth high-pass filter suppressing ultra-slow drift."""
    sos = signal.butter(2, 0.35, fs=fs_hz, btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, X, axis=0)


def fit_ar_whitener(res_cal: np.ndarray, order: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Fit causal minimum-phase AR(p) pre-whitening filters per lead via Yule-Walker."""
    N, C = res_cal.shape
    coefs = np.zeros((order + 1, C), dtype=float)
    sigmas = np.ones(C, dtype=float)
    for c in range(C):
        x = res_cal[:, c] - np.mean(res_cal[:, c])
        ac = np.correlate(x, x, mode="full")[N - 1 : N + order] / max(N, 1)
        if ac[0] < 1e-12:
            coefs[0, c] = 1.0
            continue
        R_mat = linalg.toeplitz(ac[:order]) + 2e-3 * ac[0] * np.eye(order)
        a = np.linalg.solve(R_mat, ac[1 : order + 1])
        coefs[0, c] = 1.0
        coefs[1:, c] = -a
        sigmas[c] = float(np.sqrt(max(ac[0] - np.dot(a, ac[1 : order + 1]), 1e-12)))
    return coefs, sigmas


def apply_whitener(X: np.ndarray, coefs: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Apply per-lead causal FIR whitening filter A_c(z) / sigma_c."""
    Y = np.empty_like(X, dtype=float)
    for c in range(X.shape[1]):
        Y[:, c] = signal.lfilter(coefs[:, c], [1.0], X[:, c]) / sigmas[c]
    return Y


def split_template_spectral(
    T: np.ndarray, fs_hz: float = 256.0, split_hz: float = 5.5
) -> np.ndarray:
    """Complementary spectral partition T == Phi_fast + Phi_slow identically.
    Returns shape (L, 2, C) with index 0 = fast, index 1 = slow.
    """
    sos_lp = signal.butter(4, split_hz, fs=fs_hz, btype="lowpass", output="sos")
    pad = 64
    T_pad = np.vstack([np.zeros((pad, T.shape[1])), T, np.zeros((pad, T.shape[1]))])
    T_slow_pad = signal.sosfiltfilt(sos_lp, T_pad, axis=0)
    Phi_slow = T_slow_pad[pad : pad + len(T)]
    edge = 8
    w_end = np.ones(len(T), dtype=float)
    w_end[:edge] = np.linspace(0.0, 1.0, edge) ** 2
    w_end[-edge:] = np.linspace(1.0, 0.0, edge) ** 2
    Phi_slow = Phi_slow * w_end[:, None]
    Phi_fast = T - Phi_slow
    return np.stack([Phi_fast, Phi_slow], axis=1)


def obs_niazy(
    y: np.ndarray,
    p: np.ndarray,
    K_pcs: int = 3,
    pre: int = 30,
    post: int = 107,
    solve_overlap: bool = False,
) -> np.ndarray:
    """3-PC OBS-style subspace baseline (inspired by Niazy et al., NeuroImage 2005).

    Calibrates mean template + top (K_pcs - 1) temporal SVD components strictly on
    centered 0-30 s epochs (`y[:cal]`, `p + post < cal`).
    - `solve_overlap=False`: standard per-beat centered OLS projection with 8-sample edge tapers.
    - `solve_overlap=True`: joint sparse banded overlap regression on drift-suppressed data
      using the identical 3-PC basis, isolating basis overfitting from overlap handling.
    """
    n, C = y.shape
    L = pre + post
    p_cal_valid = p[(p >= pre) & (p + post < min(cal, n))]
    if len(p_cal_valid) < 8:
        return y.copy()

    y_cal = y[: min(cal, n)]
    ep_cal = y_cal[p_cal_valid[:, None] + np.arange(-pre, post)]
    ep_cal_c = ep_cal - ep_cal.mean(axis=1, keepdims=True)

    win = np.ones(L, dtype=float)
    edge = 8
    win[:edge] = np.linspace(0.0, 1.0, edge)
    win[-edge:] = np.linspace(1.0, 0.0, edge)

    Q_list = []
    for c in range(C):
        X_cal = ep_cal_c[:, :, c]
        mu = np.mean(X_cal, axis=0)
        Xc = X_cal - mu
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        pcs = Vt[: max(0, K_pcs - 1)]
        B_mat = center_template(np.column_stack([mu] + [pcs[k] for k in range(len(pcs))]))
        Q_b, _ = np.linalg.qr(B_mat)
        Q_b = center_template(Q_b) * win[:, None]
        Q_list.append(Q_b)

    out = y.copy()
    if not solve_overlap:
        valid = np.flatnonzero((p >= pre) & (p + post < n))
        if not len(valid):
            return out
        ep_all = y[p[valid, None] + np.arange(-pre, post)]
        ep_all_c = ep_all - ep_all.mean(axis=1, keepdims=True)
        for c in range(C):
            Q_b = Q_list[c]
            gram = Q_b.T @ Q_b + 1e-8 * np.eye(Q_b.shape[1])
            coefs = np.linalg.solve(gram, Q_b.T @ ep_all_c[:, :, c].T)
            recon = (Q_b @ coefs).T
            for j_idx, beat_i in enumerate(valid):
                k = int(p[beat_i])
                out[k - pre : k + post, c] -= recon[j_idx]
        return out

    # Joint overlap-resolved 3-PC regression
    y_df = hp_drift_free(y, fs)
    n_beats = len(p)
    lags = np.arange(-pre, post)
    for c in range(C):
        Q_b = Q_list[c]
        Kb = Q_b.shape[1]
        rows_sp, cols_sp, vals_sp = [], [], []
        for k_idx in range(Kb):
            phi_vec = Q_b[:, k_idx]
            rr = p[:, None] + lags[None, :]
            keep = (rr >= 0) & (rr < n)
            b_idx = np.broadcast_to(np.arange(n_beats)[:, None], rr.shape)
            vv = np.broadcast_to(phi_vec[None, :], rr.shape)
            rows_sp.append(rr[keep])
            cols_sp.append(b_idx[keep] * Kb + k_idx)
            vals_sp.append(vv[keep])
        A_c = sparse.coo_matrix(
            (np.concatenate(vals_sp), (np.concatenate(rows_sp), np.concatenate(cols_sp))),
            shape=(n, n_beats * Kb),
        ).tocsr()
        G0 = Q_b.T @ Q_b
        reg = 1e-4 * max(np.trace(G0) / Kb, 1e-6) * sparse.eye(n_beats * Kb, format="csr")
        coefs = spsolve(A_c.T @ A_c + reg, A_c.T @ y_df[:, c]).reshape(n_beats, Kb)
        for j, beat_p in enumerate(p):
            a = max(int(beat_p) - pre, 0)
            b = min(int(beat_p) + post, n)
            sl_t = slice(a - int(beat_p) + pre, b - int(beat_p) + pre)
            out[a:b, c] -= Q_b[sl_t] @ coefs[j]
    return out


def _solve_beat_gains(
    yw: np.ndarray,
    p: np.ndarray,
    Phi_w: np.ndarray,
    pre: int,
    L_ext: int,
    use_overlap: bool,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute regularized GLS beat coefficients either jointly across overlapping beats
    (`use_overlap=True`) or epoch-by-epoch (`use_overlap=False`)."""
    n, C = yw.shape
    K = Phi_w.shape[1]
    n_beats = len(p)
    G_gls = np.ones((n_beats, K, C), dtype=float)
    lags_ext = np.arange(-pre, L_ext - pre)
    gram_blocks = []

    for c in range(C):
        G0_c = Phi_w[:, :, c].T @ Phi_w[:, :, c]
        gram_blocks.append(G0_c)
        tr_scale = 1e-4 * max(np.trace(G0_c) / K, 1e-6)
        if np.trace(G0_c) < 1e-12:
            G_gls[:, :, c] = 0.0
            continue

        if use_overlap:
            rows_sp, cols_sp, vals_sp = [], [], []
            for k_idx in range(K):
                phi_vec = Phi_w[:, k_idx, c]
                if np.dot(phi_vec, phi_vec) < 1e-12:
                    continue
                rr = p[:, None] + lags_ext[None, :]
                keep = (rr >= 0) & (rr < n)
                b_idx = np.broadcast_to(np.arange(n_beats)[:, None], rr.shape)
                vv = np.broadcast_to(phi_vec[None, :], rr.shape)
                rows_sp.append(rr[keep])
                cols_sp.append(b_idx[keep] * K + k_idx)
                vals_sp.append(vv[keep])
            A_c = sparse.coo_matrix(
                (np.concatenate(vals_sp), (np.concatenate(rows_sp), np.concatenate(cols_sp))),
                shape=(n, n_beats * K),
            ).tocsr()
            reg_diag = tr_scale * sparse.eye(n_beats * K, format="csr")
            sol = spsolve(A_c.T @ A_c + reg_diag, A_c.T @ yw[:, c])
            G_gls[:, :, c] = sol.reshape(n_beats, K)
        else:
            G0_reg = G0_c + tr_scale * np.eye(K)
            G0_inv = np.linalg.inv(G0_reg)
            for j, beat_p in enumerate(p):
                a = int(beat_p) - pre
                b = a + L_ext
                if a >= 0 and b <= n:
                    seg = yw[a:b, c]
                    G_gls[j, :, c] = G0_inv @ (Phi_w[:, :, c].T @ seg)
                else:
                    a_c = max(a, 0)
                    b_c = min(b, n)
                    sl_p = slice(a_c - a, b_c - a)
                    Phi_sub = Phi_w[sl_p, :, c]
                    gsub = Phi_sub.T @ Phi_sub + tr_scale * np.eye(K)
                    G_gls[j, :, c] = np.linalg.solve(gsub, Phi_sub.T @ yw[a_c:b_c, c])
    return G_gls, gram_blocks


def _build_mv_shrinkage(
    S_tot: np.ndarray, V_eta: np.ndarray, n_cal: int, c_mp: float = 0.30
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct Marchenko-Pastur-inspired eigenvalue-thresholded Wiener shrinkage matrix."""
    d = S_tot.shape[0]
    ev_v, U_v = np.linalg.eigh(0.5 * (V_eta + V_eta.T) + 1e-8 * np.eye(d))
    ev_v = np.maximum(ev_v, 1e-8)
    V_half = U_v @ np.diag(np.sqrt(ev_v)) @ U_v.T
    V_inv_half = U_v @ np.diag(1.0 / np.sqrt(ev_v)) @ U_v.T

    M_wh = 0.5 * ((V_inv_half @ S_tot @ V_inv_half) + (V_inv_half @ S_tot @ V_inv_half).T)
    lam_m, Q_m = np.linalg.eigh(M_wh)
    mp_thresh = 1.0 + c_mp * np.sqrt(d / max(n_cal, 1))
    snr_eigs = np.where(lam_m > mp_thresh, np.maximum(lam_m - 1.0, 0.0), 0.0)
    shrink_eigs = snr_eigs / (snr_eigs + 1.0)
    W_mat = V_half @ Q_m @ np.diag(shrink_eigs) @ Q_m.T @ V_inv_half
    S_innov_inv = V_inv_half @ Q_m @ np.diag(1.0 / (snr_eigs + 1.0)) @ Q_m.T @ V_inv_half
    return W_mat, S_innov_inv, snr_eigs


def calibrate_st_ebmf(
    y_cal_in: np.ndarray,
    p_cal_in: np.ndarray,
    T_fixed: np.ndarray | None = None,
    pre: int = 30,
    post: int = 107,
    use_dual_basis: bool = True,
    use_whitening: bool = True,
    use_overlap: bool = True,
) -> dict | None:
    """Strictly prefix-isolated 0-30 s calibration.

    Slices `y_cal = y_cal_in[:cal]` and `p_cal = p_cal_in[p_cal_in < len(y_cal)]`
    immediately upon entry so NO sample or beat anchor at `t >= 30 s` can ever enter.
    """
    n_cal_samp = min(int(cal), len(y_cal_in))
    y_cal = np.asarray(y_cal_in[:n_cal_samp], dtype=float).copy()
    C = y_cal.shape[1]
    L = pre + post
    p_cal_all = np.asarray(p_cal_in, dtype=int)
    p_cal_all = p_cal_all[(p_cal_all >= 0) & (p_cal_all < n_cal_samp)].copy()
    interior_mask = (p_cal_all >= pre) & (p_cal_all + post < n_cal_samp)
    p_int = p_cal_all[interior_mask]
    if len(p_int) < 10:
        return None

    y_cal_clean = hp_drift_free(y_cal, fs)

    if T_fixed is None:
        T, _ = fit_overlap_kernel(
            y_cal, p_cal_all, np.ones((len(p_cal_all), C)), fs, calibration=n_cal_samp / fs, smooth=18.0
        )
    else:
        T = np.asarray(T_fixed, dtype=float).copy()

    ep_cal = y_cal[p_int[:, None] + np.arange(-pre, post)]
    B_init = broadband_gain(ep_cal, T)
    med_init = np.median(B_init, axis=0)
    res_cal_raw = render(
        y_cal, p_int, T, 0.5 * (B_init + med_init), np.ones((len(p_int), C))
    )
    res_cal = hp_drift_free(res_cal_raw, fs)

    if use_whitening:
        ar_coefs, ar_sigmas = fit_ar_whitener(res_cal, order=12)
        yw_cal = apply_whitener(y_cal_clean, ar_coefs, ar_sigmas)
        rw_cal = apply_whitener(res_cal, ar_coefs, ar_sigmas)
    else:
        ar_coefs = np.zeros((13, C), dtype=float)
        ar_coefs[0, :] = 1.0
        ar_sigmas = np.std(res_cal, axis=0) + 1e-6
        yw_cal = y_cal_clean / ar_sigmas[None, :]
        rw_cal = res_cal / ar_sigmas[None, :]

    if use_dual_basis:
        Phi_raw = split_template_spectral(T, fs_hz=fs, split_hz=5.5)
        K = 2
    else:
        Phi_raw = T[:, None, :]
        K = 1

    pad_pre, pad_post = 32, 32
    L_ext = L + pad_post
    Phi_w = np.zeros((L_ext, K, C), dtype=float)
    for k_idx in range(K):
        padded = np.vstack([np.zeros((pad_pre, C)), Phi_raw[:, k_idx, :], np.zeros((pad_post, C))])
        p_df = hp_drift_free(padded, fs)
        w_pad = apply_whitener(p_df, ar_coefs, ar_sigmas) if use_whitening else (p_df / ar_sigmas[None, :])
        Phi_w[:, k_idx, :] = w_pad[pad_pre : pad_pre + L_ext, :]

    # Solve calibration beat gains STRICTLY inside y_cal (0-30 s only!)
    G_cal_all, gram_blocks = _solve_beat_gains(yw_cal, p_cal_all, Phi_w, pre, L_ext, use_overlap)
    D_dim = K * C
    Z_cal_all = np.transpose(G_cal_all, (0, 2, 1)).reshape(len(p_cal_all), D_dim)
    Z_cal = Z_cal_all[interior_mask]
    if len(Z_cal) < 10:
        return None

    starts = np.arange(24, len(rw_cal) - L_ext, max(1, L // 4))
    U_proj = np.zeros((len(starts), D_dim), dtype=float)
    G0_inv_list = [np.linalg.inv(gb + 1e-6 * np.eye(K)) for gb in gram_blocks]
    for idx_s, st in enumerate(starts):
        seg = rw_cal[st : st + L_ext]
        for c in range(C):
            U_proj[idx_s, c * K : (c + 1) * K] = G0_inv_list[c] @ (Phi_w[:, :, c].T @ seg[:, c])
    V_eta = np.cov(U_proj.T, ddof=1)
    if V_eta.ndim == 0:
        V_eta = np.array([[float(V_eta)]])

    mu_z = np.median(Z_cal, axis=0)
    Z_centered = Z_cal - mu_z
    mad_z = 1.4826 * np.median(np.abs(Z_centered), axis=0) + 1e-6
    Z_clean = np.clip(Z_centered, -3.5 * mad_z, 3.5 * mad_z)
    S_tot = np.cov(Z_clean.T, ddof=1)
    if S_tot.ndim == 0:
        S_tot = np.array([[float(S_tot)]])

    n_c = len(Z_cal)
    W_mv, S_innov_inv, snr_eigs = _build_mv_shrinkage(S_tot, V_eta, n_c, c_mp=0.30)

    # Pre-compute matched block-diagonal per-lead shrinkage operators (using identical chi2 quantile)
    W_indep = []
    S_inv_indep = []
    for c in range(C):
        sl_c = slice(c * K, (c + 1) * K)
        Wc, Sc_inv, _ = _build_mv_shrinkage(S_tot[sl_c, sl_c], V_eta[sl_c, sl_c], n_c, c_mp=0.30)
        W_indep.append(Wc)
        S_inv_indep.append(Sc_inv)

    # Matched chi-square 99.9% innovation bound radius sqrt(chi2.ppf(0.999, df))
    # (For df=8: 5.11; for df=2: 3.72; avoids arbitrary dimension-skewed thresholds!)
    huber_rad_mv = float(np.sqrt(stats.chi2.ppf(0.999, D_dim)))
    huber_rad_in = float(np.sqrt(stats.chi2.ppf(0.999, K)))

    return dict(
        T=T,
        Phi_raw=Phi_raw,
        Phi_w=Phi_w,
        ar_coefs=ar_coefs,
        ar_sigmas=ar_sigmas,
        V_eta=V_eta,
        mu_z=mu_z,
        S_tot=S_tot,
        W_mv=W_mv,
        S_innov_inv=S_innov_inv,
        W_indep=W_indep,
        S_inv_indep=S_inv_indep,
        huber_rad_mv=huber_rad_mv,
        huber_rad_in=huber_rad_in,
        K=K,
        C=C,
        pre=pre,
        post=post,
        L_ext=L_ext,
        use_whitening=use_whitening,
        use_overlap=use_overlap,
        eff_rank=float(np.sum(snr_eigs > 0)),
        mean_shrink=float(np.mean(snr_eigs / (snr_eigs + 1.0))),
    )


def apply_st_ebmf(
    y: np.ndarray,
    p: np.ndarray,
    model: dict | None,
    W_gate: np.ndarray | None = None,
    mode: str = "mv_eb",
    use_huber: bool = True,
) -> np.ndarray:
    """Offline waveform reconstruction using strictly frozen 0-30 s calibration `model`."""
    if model is None or len(p) < 4:
        return y.copy()
    n, C = y.shape
    K = model["K"]
    D_dim = K * C
    pre, post, L_ext = model["pre"], model["post"], model["L_ext"]
    if W_gate is None:
        W_gate = np.ones((len(p), C), dtype=float)

    y_clean = hp_drift_free(y, fs)
    if model["use_whitening"]:
        yw = apply_whitener(y_clean, model["ar_coefs"], model["ar_sigmas"])
    else:
        yw = y_clean / model["ar_sigmas"][None, :]

    G_gls, _ = _solve_beat_gains(yw, p, model["Phi_w"], pre, L_ext, model["use_overlap"])
    n_beats = len(p)
    Z_all = np.transpose(G_gls, (0, 2, 1)).reshape(n_beats, D_dim)
    mu_z = model["mu_z"]
    innov = Z_all - mu_z[None, :]

    if mode == "no_eb":
        G_hat = np.clip(G_gls, 0.0, 10.0)
    elif mode == "indep_eb":
        Z_hat = np.zeros_like(Z_all)
        rad = model["huber_rad_in"]
        for c in range(C):
            sl_c = slice(c * K, (c + 1) * K)
            in_c = innov[:, sl_c]
            if use_huber:
                mh_c = np.sqrt(np.maximum(np.sum((in_c @ model["S_inv_indep"][c]) * in_c, axis=1), 0.0))
                hw_c = np.minimum(1.0, rad / np.maximum(mh_c, 1e-6))[:, None]
            else:
                hw_c = 1.0
            Z_hat[:, sl_c] = np.clip(mu_z[None, sl_c] + (hw_c * in_c) @ model["W_indep"][c].T, 0.0, 10.0)
        G_hat = np.transpose(Z_hat.reshape(n_beats, C, K), (0, 2, 1))
    else:
        if use_huber:
            mahal = np.sqrt(np.maximum(np.sum((innov @ model["S_innov_inv"]) * innov, axis=1), 0.0))
            huber_w = np.minimum(1.0, model["huber_rad_mv"] / np.maximum(mahal, 1e-6))[:, None]
        else:
            huber_w = 1.0
        Z_hat = np.clip(mu_z[None, :] + (huber_w * innov) @ model["W_mv"].T, 0.0, 10.0)
        G_hat = np.transpose(Z_hat.reshape(n_beats, C, K), (0, 2, 1))

    Phi_raw = model["Phi_raw"]
    out = y.copy()
    for j, beat_p in enumerate(p):
        a = max(int(beat_p) - pre, 0)
        b = min(int(beat_p) + post, n)
        sl_t = slice(a - int(beat_p) + pre, b - int(beat_p) + pre)
        for k_idx in range(K):
            out[a:b] -= Phi_raw[sl_t, k_idx, :] * G_hat[j, k_idx, :] * W_gate[j]
    return out


def st_ebmf(
    y: np.ndarray,
    p: np.ndarray,
    T: np.ndarray | None = None,
    W_gate: np.ndarray | None = None,
    pre: int = 30,
    post: int = 107,
    use_dual_basis: bool = True,
    use_whitening: bool = True,
    use_overlap: bool = True,
    use_huber: bool = True,
    return_ablation: bool = False,
    return_model: bool = False,
):
    """Public entry wrapper: strictly calibrates on `y[:cal], p[p < cal]`, then reconstructs `y`."""
    model = calibrate_st_ebmf(
        y[:cal],
        p[p < cal],
        T_fixed=T,
        pre=pre,
        post=post,
        use_dual_basis=use_dual_basis,
        use_whitening=use_whitening,
        use_overlap=use_overlap,
    )
    out_mv = apply_st_ebmf(y, p, model, W_gate=W_gate, mode="mv_eb", use_huber=use_huber)
    if return_model and not return_ablation:
        return out_mv, model
    if not return_ablation:
        return out_mv
    out_indep = apply_st_ebmf(y, p, model, W_gate=W_gate, mode="indep_eb", use_huber=use_huber)
    out_no_eb = apply_st_ebmf(y, p, model, W_gate=W_gate, mode="no_eb", use_huber=False)
    out_no_hub = apply_st_ebmf(y, p, model, W_gate=W_gate, mode="mv_eb", use_huber=False)
    diag = dict(
        eff_rank=0.0 if model is None else model["eff_rank"],
        mean_shrink=0.0 if model is None else model["mean_shrink"],
    )
    if return_model:
        return (
            dict(st_ebmf=out_mv, st_indep=out_indep, st_no_eb=out_no_eb, st_no_huber=out_no_hub),
            diag,
            model,
        )
    return (
        dict(st_ebmf=out_mv, st_indep=out_indep, st_no_eb=out_no_eb, st_no_huber=out_no_hub),
        diag,
    )


def spearman_brown_reliability_cal(
    y_cal_in: np.ndarray, p_cal_in: np.ndarray, fs_hz: float = 256.0, pre: int = 30, post: int = 107
) -> np.ndarray:
    """Strictly prefix-isolated split-half whitened template reliability weight on 0-30 s."""
    n_c = min(int(cal), len(y_cal_in))
    yc_raw = np.asarray(y_cal_in[:n_c], dtype=float).copy()
    C = yc_raw.shape[1]
    cal_b = np.asarray(p_cal_in, dtype=int)
    cal_b = cal_b[(cal_b >= pre) & (cal_b + post < n_c)]
    if len(cal_b) < 10:
        return np.zeros(C, dtype=float)
    yc = hp_drift_free(yc_raw, fs_hz)
    ar_c, ar_s = fit_ar_whitener(yc, order=10)
    yw = apply_whitener(yc, ar_c, ar_s)
    ep = yw[cal_b[:, None] + np.arange(-pre, post)]
    even_m = np.median(ep[::2], axis=0)
    odd_m = np.median(ep[1::2], axis=0)
    num = np.sum(even_m * odd_m, axis=0)
    den = np.sqrt(np.sum(even_m**2, axis=0) * np.sum(odd_m**2, axis=0)) + 1e-12
    r_eo = num / den
    r_clean = np.maximum(0.0, (r_eo - 0.12) / 0.88)
    return 2.0 * r_clean / (1.0 + r_clean)


def st_ebmf_eeg_only(
    y: np.ndarray, p_full_eeg: np.ndarray | None = None, use_sb: bool = True
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly prefix-calibrated EEG-only subtraction (`ST-EBMF + SB`).

    Calibration runs `track(y[:cal], fs)` EXCLUSIVELY on `0-30 s` so that `T`, `W_mv`
    and `alpha_sb` have zero dependence on post-30 s EEG! Offline reconstruction then
    applies the frozen 0-30 s model to the full-excerpt EEG path `p_full_eeg`.
    """
    y_cal_prefix = y[:cal].copy()
    p_cal_prefix, d_cal = track(y_cal_prefix, fs)
    model = calibrate_st_ebmf(y_cal_prefix, p_cal_prefix, T_fixed=None)
    alpha = spearman_brown_reliability_cal(y_cal_prefix, p_cal_prefix, fs_hz=fs) if use_sb else np.ones(y.shape[1])

    if p_full_eeg is None:
        p_full_eeg, _ = track(y, fs)
    rec = apply_st_ebmf(y, p_full_eeg, model)
    if not use_sb:
        return rec, np.ones(y.shape[1], dtype=float), dict(p_cal=p_cal_prefix, model=model, cal_score=d_cal["score"])
    return y - (y - rec) * alpha[None, :], alpha, dict(p_cal=p_cal_prefix, model=model, cal_score=d_cal["score"])


def verify_prefix_invariance(sids: tuple[int, ...] = (9, 73), n_timing_reps: int = 20) -> dict:
    """End-to-end adversarial suffix-mutation test via public wrappers (`st_ebmf` and
    `st_ebmf_eeg_only`) on specified recordings, plus multi-run timing statistics."""
    import platform
    from experiments import overlay_inputs

    per_sid = {}
    keys = ("T", "ar_coefs", "ar_sigmas", "V_eta", "mu_z", "S_tot", "W_mv", "S_innov_inv")
    cal_times_ms = []
    rec_times_ms = []

    for sid in sids:
        x, p, h, wave = overlay_inputs(sid)
        y1 = x + wave(h)
        y2 = y1.copy()
        y2[cal:] = -y2[cal:]
        p2 = np.unique(np.concatenate([p[p < cal], p[p >= cal] + 7]))

        # Exercise public ECG wrapper `st_ebmf(..., return_model=True)` directly on full y1 vs y2!
        _, m1 = st_ebmf(y1, p, return_model=True)
        _, m2 = st_ebmf(y2, p2, return_model=True)
        ecg_diffs = {k: float(np.max(np.abs(m1[k] - m2[k]))) for k in keys}
        for k, v in ecg_diffs.items():
            assert v == 0.0, f"Public ECG wrapper prefix invariance violated on sid={sid}, {k}: {v}"

        # Exercise public EEG-only wrapper `st_ebmf_eeg_only` directly on full y1 vs y2!
        _, a1, info1 = st_ebmf_eeg_only(y1, use_sb=True)
        _, a2, info2 = st_ebmf_eeg_only(y2, use_sb=True)
        assert np.array_equal(info1["p_cal"], info2["p_cal"]), f"Prefix anchor array mismatch on sid={sid}"
        eeg_diffs = {
            "alpha_sb": float(np.max(np.abs(a1 - a2))),
            "p_cal_max_abs_diff": int(np.max(np.abs(info1["p_cal"] - info2["p_cal"]))),
            "W_mv": float(np.max(np.abs(info1["model"]["W_mv"] - info2["model"]["W_mv"]))),
            "mu_z": float(np.max(np.abs(info1["model"]["mu_z"] - info2["model"]["mu_z"]))),
        }
        for k, v in eeg_diffs.items():
            assert v == 0.0, f"Public EEG-only wrapper prefix invariance violated on sid={sid}, {k}: {v}"
        per_sid[str(sid)] = dict(ecg_diffs=ecg_diffs, eeg_diffs=eeg_diffs)

    # Multi-run timing benchmark on infant 73 (after warm-up above; single-thread BLAS)
    x, p, h, wave = overlay_inputs(sids[-1])
    yb = x + wave(h)
    for _ in range(n_timing_reps):
        t0 = time.perf_counter()
        mb = calibrate_st_ebmf(yb[:cal], p[p < cal])
        cal_times_ms.append(1000.0 * (time.perf_counter() - t0))
        t1 = time.perf_counter()
        _ = apply_st_ebmf(yb, p, mb)
        rec_times_ms.append(1000.0 * (time.perf_counter() - t1))

    cal_arr = np.array(cal_times_ms)
    rec_arr = np.array(rec_times_ms)
    return dict(
        sids_tested=list(sids),
        per_sid=per_sid,
        platform=platform.platform(),
        processor=platform.processor(),
        python_version=platform.python_version(),
        n_timing_reps=n_timing_reps,
        cal_ms_median=float(np.median(cal_arr)),
        cal_ms_iqr=[float(np.percentile(cal_arr, 25)), float(np.percentile(cal_arr, 75))],
        recon_ms_median=float(np.median(rec_arr)),
        recon_ms_iqr=[float(np.percentile(rec_arr, 25)), float(np.percentile(rec_arr, 75))],
    )


if __name__ == "__main__":
    res = verify_prefix_invariance((9, 73), n_timing_reps=20)
    print("PREFIX INVARIANCE VERIFIED (PUBLIC WRAPPERS, SIDS 9 & 73):", res)
