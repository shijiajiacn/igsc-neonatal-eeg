"""Final estimator v3 (slow-branch identifiability gate added; see estimators()).

Based on v2 = CRB-gated derivative stage (run_final.py) + two-band LRC with
per-sample positive-part shrinkage and +-60-beat window (lrc_v: shrink='pw', half=60).
The shrinkage/window were selected on the 35 TRAIN infants only (dev_native*.py);
test infants are reported separately. Outputs grid, ictal and native (locked-power) scores."""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal
import run_supplement as rs
import st_ebmf_deriv as sd
from crb import prefix_bounds
from lrc_v import lrc, LP, HP
from run_final import CONSENSUS
from run_native import locked_power
from st_ebmf import st_ebmf

SOS = signal.butter(4, 5.5, fs=rs.fs, btype="lowpass", output="sos")


REL_G = 0.25   # slow-gain reliability threshold, chosen on TRAIN infants (dev_slowgate.py crossover)
PAR = dict(shrink="pw", half=60, detrend=False)    # parametric slow branch residual correction
NON = dict(shrink="none", half=60, detrend=False)  # nonparametric slow branch (local median)
CORE = dict(shrink="pw", half=60)                  # >5.5 Hz residual correction (as v2)


def estimators(y, p):
    k2 = st_ebmf(y, p); b = prefix_bounds(y, p)
    if b is None:
        z = y - signal.sosfiltfilt(HP, y - k2, axis=0)
        return dict(v3=lrc(lrc(z, p, sos=LP, **NON), p, sos=HP, **CORE)), dict(rho=np.nan, gate=0, rel_g=np.nan, slow_param=0)
    m = b["model"]; C, K = m["C"], m["K"]
    rel_g = float(np.median(b["gain_sig2"][:, 1] / np.maximum(b["gain_sig2"][:, 1] + b["crb_gain"][:, 1], 1e-12)))
    S = np.diag(m["S_tot"]).reshape(C, K)[:, 2]; V = np.diag(m["V_eta"]).reshape(C, K)[:, 2]
    g = np.maximum(b["mu_gain"][:, 1], 1e-6)
    s2 = float(np.mean(np.maximum(S - V, 0) * (sd.TAU0 / g) ** 2)); rho = s2 / (s2 + b["crb_delta"] ** 2)
    gate = rho > 0.5; slow_param = rel_g > REL_G
    if slow_param:
        z = k2 + signal.sosfiltfilt(SOS, sd.apply(y, p, m) - k2, axis=0) if gate else k2
        z = lrc(z, p, sos=LP, **PAR)
    else:
        z = lrc(y - signal.sosfiltfilt(HP, y - k2, axis=0), p, sos=LP, **NON)
    return dict(v3=lrc(z, p, sos=HP, **CORE)), dict(rho=rho, gate=int(gate and slow_param), rel_g=rel_g, slow_param=int(slow_param))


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
                ov = R * unit; y = x + ov; recs, gq = estimators(y, p)
                if R in rs.RATIOS:
                    for band, (lo, hi) in rs.BANDS.items():
                        Pw = rs.energy(ov, lo, hi)
                        grid.append(dict(sid=sid, cond=cond, R=R, rho_ct=rho, band=band, **gq,
                                         **{k: float(10 * np.log10(Pw / max(rs.energy(v - x, lo, hi), 1e-24))) for k, v in recs.items()}))
                if sz.any() and cond in ("none", "combo"):
                    ow = rs.bp(ov, .5, 40)[rs.sl][mask]; xi = xw[mask]; row = dict(sid=sid, cond=cond, R=R, rho_ct=rho, **gq)
                    for k, v in recs.items():
                        ri = rs.bp(v, .5, 40)[rs.sl][mask]
                        row[f"er_{k}"] = float(10 * np.log10(np.mean(ow ** 2) / max(np.mean((ri - xi) ** 2), 1e-24)))
                        row[f"corr_{k}"] = float(np.corrcoef(ri.ravel(), xi.ravel())[0, 1])
                    ictal.append(row)
    recs, gq = estimators(x, p)
    s0, s1 = rs.sl.start, rs.sl.stop; pw = p[(p >= s0) & (p < s1)] - s0
    lags = np.random.default_rng(424242 + sid).integers(2 * rs.fs, s1 - s0 - 2 * rs.fs, 100)  # as run_native
    nat = dict(sid=sid, **gq)
    for band, (lo, hi) in rs.BANDS.items():
        xb = rs.bp(x, lo, hi)[rs.sl]; ref = np.sqrt(np.mean(xb ** 2))
        for k, v in recs.items():
            z = rs.bp(v, lo, hi)[rs.sl]; null = np.array([locked_power(np.roll(z, int(l), 0), pw)[0] for l in lags])
            nat[f"{band}_{k}_plock"] = locked_power(z, pw)[0]; nat[f"{band}_{k}_null_mean"] = float(null.mean())
            nat[f"{band}_{k}_null_p95"] = float(np.percentile(null, 95)); nat[f"{band}_{k}_change_pct"] = float(100 * np.sqrt(np.mean((z - xb) ** 2)) / ref)
    return grid, ictal, nat


if __name__ == "__main__":
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(eval_infant, ids))
    rs.write(rs.HERE / "final3_grid_scores.csv", [r for g, _, _ in res for r in g])
    rs.write(rs.HERE / "final3_ictal_scores.csv", [r for _, i, _ in res for r in i])
    rs.write(rs.HERE / "final3_native_scores.csv", [n for _, _, n in res])
    print("done")
