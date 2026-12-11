"""Prefix-only Cramer-Rao bounds for beatwise cardiac parameters in whitened neonatal EEG.

Single-beat model on lead c (after the frozen drift filter and AR(12) whitener, so the
background is approximately white with unit variance):
    y_c = a_c * w_fast,c + g_c * w_slow,c(t - delta) + e_c
With w_d = whitened tau0 * dPhi_slow/dt (from st_ebmf_deriv), the Fisher matrix of
(a_c, g_c, delta) is J^T J with columns [w_fast, w_slow, -(g_c / tau0) w_d]. The latency
delta is shared by the four leads, so its information is the sum over leads of the Schur
complement after removing the two amplitudes. Amplitude bounds use [w_fast, w_slow] only.
All quantities come from the 0-30 s calibration (prefix invariance is inherited).
Beat overlap is ignored, so the bound is optimistic (a lower bound on the true bound).
"""
from __future__ import annotations

import numpy as np

import st_ebmf_deriv as sd


def prefix_bounds(y, p):
    """Returns dict with latency CRB (s), per-lead slow/core gain CRB and gain-signal variances."""
    m = sd.calibrate(y[:sd.cal], p[p < sd.cal], which="slow")
    if m is None:
        return None
    C = m["C"]; K = m["K"]
    Pw = m["Phi_w"]                           # (L_ext, 3, C): fast, slow, tau0*d slow
    mu = m["mu_z"].reshape(C, K)               # per lead [fast, slow, deriv]
    tot = np.diag(m["S_tot"]).reshape(C, K)
    noise = np.diag(m["V_eta"]).reshape(C, K)
    info_delta = 0.0
    crb_gain = np.zeros((C, 2))
    for c in range(C):
        g = max(mu[c, 1], 1e-6)
        J = np.column_stack([Pw[:, 0, c], Pw[:, 1, c], -(g / sd.TAU0) * Pw[:, 2, c]])
        F = J.T @ J
        Faa = F[:2, :2]
        schur = F[2, 2] - F[2, :2] @ np.linalg.solve(Faa + 1e-12 * np.eye(2), F[:2, 2])
        info_delta += max(schur, 0.0)
        crb_gain[c] = np.diag(np.linalg.inv(Faa + 1e-12 * np.eye(2)))
    sig2 = np.maximum(tot[:, :2] - noise[:, :2], 0.0)   # EB signal variance of (fast, slow) gains
    return dict(crb_delta=1.0 / np.sqrt(max(info_delta, 1e-30)), crb_gain=crb_gain,
                emp_gain_noise=noise[:, :2], gain_sig2=sig2, mu_gain=mu[:, :2], model=m)


def predicted_latency_corr(crb_delta, sd_delta):
    """Best achievable corr(delta_hat, delta) for an efficient unbiased estimator."""
    return np.sqrt(sd_delta ** 2 / (sd_delta ** 2 + crb_delta ** 2))


def gain_reliability(b):
    """Per-lead reliability tau^2 / (tau^2 + v) of beatwise (fast, slow) gains, empirical v."""
    v = b["emp_gain_noise"]; s2 = b["gain_sig2"]
    return s2 / np.maximum(s2 + v, 1e-12)
