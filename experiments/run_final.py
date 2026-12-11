"""Final estimator: identifiability-gated latency basis + slow-band composition + LRC.

1. K2  = release ST-EBMF (fast + slow amplitude bases).
2. D1  = ST-EBMF with the smooth slow-tail derivative basis (st_ebmf_deriv v2).
3. Gate (prefix only): latency reliability rho = s2 / (s2 + CRB^2) > 0.5, where s2 is the
   EB signal variance of the derivative coefficient converted to latency
   (mean over leads of max(S_tot - V_eta, 0) * (tau0 / g)^2) and CRB is the four-lead
   latency Cramer-Rao bound from crb.prefix_bounds. Threshold fixed in advance.
4. Composition: z = K2 + LP_5.5Hz(D1 - K2) if gate else K2 (core band always from K2).
5. Output: LRC(z) (local residual correction, JS-shrunk, +-30 beats).
Also reports the always-on variant and the gate quantities.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal

import run_supplement as rs
import st_ebmf_deriv as sd
from comparators import ensemble
from crb import prefix_bounds
from lrc import local_residual_correction as lrc
from st_ebmf import st_ebmf

SOS = signal.butter(4, 5.5, fs=rs.fs, btype="lowpass", output="sos")
ANN = rs.os.environ["CGCS_EDFS"]
CONSENSUS = sum(np.genfromtxt(f"{ANN}/annotations_2017_{t}.csv", delimiter=",", skip_header=1, max_rows=785, filling_values=0)
                for t in ("A", "B", "C")) >= 2


def final_estimator(y, p):
    k2 = st_ebmf(y, p)
    b = prefix_bounds(y, p)
    if b is None:
        return dict(final=lrc(k2, p), always=lrc(k2, p)), dict(rho=np.nan, crb_ms=np.nan, sig_ms=np.nan, gate=0)
    m = b["model"]; C, K = m["C"], m["K"]
    S = np.diag(m["S_tot"]).reshape(C, K)[:, 2]; V = np.diag(m["V_eta"]).reshape(C, K)[:, 2]
    g = np.maximum(b["mu_gain"][:, 1], 1e-6)
    s2 = float(np.mean(np.maximum(S - V, 0) * (sd.TAU0 / g) ** 2))
    rho = s2 / (s2 + b["crb_delta"] ** 2)
    d1 = sd.apply(y, p, m)
    comp = k2 + signal.sosfiltfilt(SOS, d1 - k2, axis=0)
    gate = rho > 0.5
    out = dict(final=lrc(comp if gate else k2, p), always=lrc(comp, p), k2=k2)
    return out, dict(rho=rho, crb_ms=1000 * b["crb_delta"], sig_ms=1000 * np.sqrt(s2), gate=int(gate))


def eval_infant(sid):
    x, p, h, _ = rs.overlay_inputs(sid)
    sp = rs.static_scale(sid); tails = rs.tails_for(sid, h, p)
    sz = CONSENSUS[660:775, sid - 1] > 0; mask = np.repeat(sz, rs.fs); xw = rs.bp(x, .5, 40)[rs.sl]
    grid, ictal = [], []
    for cond in rs.CONDS:
        P = rs.mismatch_params(cond, sid, p)
        for rho, s in tails.items():
            unit = rs.render_pulse(x, p, h, s, sp, P)
            Rs = rs.RATIOS + ((4.0,) if (sz.any() and cond in ("none", "combo")) else ())
            for R in Rs:
                ov = R * unit; y = x + ov
                recs, gq = final_estimator(y, p)
                if R in rs.RATIOS:
                    for band, (lo, hi) in rs.BANDS.items():
                        Pw = rs.energy(ov, lo, hi)
                        grid.append(dict(sid=sid, cond=cond, R=R, rho_ct=rho, band=band, **gq,
                                         **{k: float(10 * np.log10(Pw / max(rs.energy(v - x, lo, hi), 1e-24))) for k, v in recs.items()}))
                if sz.any() and cond in ("none", "combo"):
                    ow = rs.bp(ov, .5, 40)[rs.sl][mask]; xi = xw[mask]
                    row = dict(sid=sid, cond=cond, R=R, rho_ct=rho, **gq)
                    for k, v in recs.items():
                        ri = rs.bp(v, .5, 40)[rs.sl][mask]
                        row[f"er_{k}"] = float(10 * np.log10(np.mean(ow ** 2) / max(np.mean((ri - xi) ** 2), 1e-24)))
                        row[f"corr_{k}"] = float(np.corrcoef(ri.ravel(), xi.ravel())[0, 1])
                    ictal.append(row)
    recs, gq = final_estimator(x, p)
    nat = dict(sid=sid, **gq)
    for band, (lo, hi) in rs.BANDS.items():
        ref = np.sqrt(rs.energy(x, lo, hi))
        for k, v in recs.items():
            nat[f"{band}_{k}"] = float(100 * np.sqrt(rs.energy(v - x, lo, hi)) / ref)
    return grid, ictal, [nat]


if __name__ == "__main__":
    if "--check" in sys.argv:
        t0 = time.time(); g, i, n = eval_infant(9)
        for r in g:
            if r["R"] == 1.0 and r["rho_ct"] == 1 and r["band"] == "low":
                print(r["cond"], {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items() if k in ("rho", "crb_ms", "sig_ms", "gate", "final", "always", "k2")})
        print("native", n[0]); print(round(time.time() - t0), "s"); sys.exit()
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(eval_infant, ids))
    rs.write(rs.HERE / "final_grid_scores.csv", [r for g, _, _ in res for r in g])
    rs.write(rs.HERE / "final_ictal_scores.csv", [r for _, i, _ in res for r in i])
    rs.write(rs.HERE / "final_native_scores.csv", [r for _, _, n in res for r in n])
    print("done")
