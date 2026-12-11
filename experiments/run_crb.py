"""Validate prefix CRB predictions against known semi-simulated latency jitter (70 infants).

For each infant, R in {0.5, 1, 2}, shared core-tail amplitudes and tail-latency jitter
sd in {10, 20, 40} ms (the supplementary tl* conditions):
  * crb_ms  : prefix-only latency CRB (all four leads, amplitudes as nuisance)
  * r_pred  : sqrt(sd^2 / (sd^2 + crb^2)), best achievable corr(delta_hat, delta)
  * r_emp   : corr between the true delta and the beatwise GLS estimate (no EB shrinkage)
              delta_hat = -tau0 * sum_c I_c c_d,c / g_c / sum_c I_c on scoring-window beats
  * eff     : crb^2 / var(delta_hat - delta), statistical efficiency of the GLS estimate
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_supplement as rs
import st_ebmf_deriv as sd
from crb import prefix_bounds, predicted_latency_corr
from st_ebmf import _solve_beat_gains, apply_whitener, hp_drift_free

CONDS = {"tl10": .010, "tl20": .020, "tl40": .040}


def eval_infant(sid):
    x, p, h, _ = rs.overlay_inputs(sid)
    sp = rs.static_scale(sid); s = rs.tails_for(sid, h, p)[1]
    sel = (p > 60 * rs.fs) & (p < 175 * rs.fs)
    rows = []
    for cond, sdl in CONDS.items():
        P = rs.mismatch_params(cond, sid, p)
        unit = rs.render_pulse(x, p, h, s, sp, P)
        for R in rs.RATIOS:
            y = x + R * unit
            b = prefix_bounds(y, p)
            m = b["model"]
            G, _ = _solve_beat_gains(apply_whitener(hp_drift_free(y, rs.fs), m["ar"], m["sig"]), p, m["Phi_w"], 30, m["L_ext"], True)
            C = m["C"]
            w = np.zeros(C); est = np.zeros((len(p), C))
            for c in range(C):
                g = max(b["mu_gain"][c, 1], 1e-6)
                J = np.column_stack([m["Phi_w"][:, 0, c], m["Phi_w"][:, 1, c], -(g / sd.TAU0) * m["Phi_w"][:, 2, c]])
                F = J.T @ J
                w[c] = max(F[2, 2] - F[2, :2] @ np.linalg.solve(F[:2, :2], F[:2, 2]), 0)
                est[:, c] = -sd.TAU0 * G[:, 2, c] / g
            dh = (est * w).sum(1) / max(w.sum(), 1e-12)
            # Truth: latency shift scaled by the beat's relative tail amplitude (first-order model)
            d_true = P["tlat"] * s / np.mean(s)
            r_emp = float(np.corrcoef(dh[sel], d_true[sel])[0, 1])
            err = dh[sel] - d_true[sel]
            rows.append(dict(sid=sid, cond=cond, sd_ms=1000 * sdl, R=R, crb_ms=1000 * b["crb_delta"],
                             r_pred=float(predicted_latency_corr(b["crb_delta"], np.std(d_true[sel]))), r_emp=r_emp,
                             emp_err_ms=1000 * float(np.std(err)),
                             slow_rel=float(np.median(b["gain_sig2"][:, 1] / np.maximum(b["gain_sig2"][:, 1] + b["emp_gain_noise"][:, 1], 1e-12))),
                             slow_crb_vs_emp=float(np.median(b["crb_gain"][:, 1] / np.maximum(b["emp_gain_noise"][:, 1], 1e-12)))))
    return rows


if __name__ == "__main__":
    if "--check" in sys.argv:
        t0 = time.time()
        for r in eval_infant(9):
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        print(round(time.time() - t0), "s"); sys.exit()
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(10) as ex:
        rows = [r for b in ex.map(eval_infant, ids) for r in b]
    rs.write(rs.HERE / "crb_validation.csv", rows)
    print("rows", len(rows))
