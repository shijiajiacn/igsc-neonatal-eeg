"""TRAIN only: does prefix slow-gain reliability rel = sig2/(sig2+CRB_g) separate when the
parametric slow branch (ST slow + LRC pw, no detrend) beats the nonparametric one
(ST fast only + local median, no shrink, no detrend)?"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal as sg
import run_supplement as rs
from st_ebmf import st_ebmf
from crb import prefix_bounds
from lrc_v import lrc, LP, HP
PAR = dict(shrink="pw", half=60, detrend=False); NON = dict(shrink="none", half=60, detrend=False)
def branches(y, p):
    k2 = st_ebmf(y, p); kf = y - sg.sosfiltfilt(HP, y - k2, axis=0)
    b = prefix_bounds(y, p); rel = b["gain_sig2"][:, 1] / np.maximum(b["gain_sig2"][:, 1] + b["crb_gain"][:, 1], 1e-12)
    return lrc(k2, p, sos=LP, **PAR), lrc(kf, p, sos=LP, **NON), rel
def run(sid):
    x, p, h, _ = rs.overlay_inputs(sid); sp = rs.static_scale(sid); out = []
    for rho, s in rs.tails_for(sid, h, p).items():
        for cond in ("none", "tl20", "tl40", "drift", "combo"):
            ov0 = rs.render_pulse(x, p, h, s, sp, rs.mismatch_params(cond, sid, p))
            for R in rs.RATIOS:
                ov = R * ov0; a, n, rel = branches(x + ov, p)
                er = lambda v: 10 * np.log10(rs.energy(ov, .5, 4) / rs.energy(v - x, .5, 4))
                # per-lead ER difference as well
                el = lambda v: 10 * np.log10(np.sum(rs.bp(ov, .5, 4)[rs.sl] ** 2, 0) / np.sum(rs.bp(v - x, .5, 4)[rs.sl] ** 2, 0))
                out.append(dict(sid=sid, rho=rho, cond=cond, R=R, rel=float(np.median(rel)), d=er(a) - er(n), rel_c=rel, d_c=el(a) - el(n)))
    a, n, rel = branches(x, p); out.append(dict(sid=sid, cond="native", R=0, rel=float(np.median(rel)), d=np.nan, rel_c=rel, d_c=None))
    return out
if __name__ == "__main__":
    ids = sorted(rs.read("frozen_model.json")["train"])
    with ProcessPoolExecutor(10) as ex: res = [r for b in ex.map(run, ids) for r in b]
    import pickle; pickle.dump(res, open("dev_slowgate.pkl", "wb"))
    for R in (0, .5, 1, 2):
        rr = [r for r in res if r["R"] == R]; rel = np.array([r["rel"] for r in rr])
        print(f"R={R}: rel median {np.median(rel):.2f} IQR [{np.percentile(rel,25):.2f},{np.percentile(rel,75):.2f}], frac>0.5 {np.mean(rel>.5):.2f}")
    rr = [r for r in res if r["R"] > 0]; rel = np.array([r["rel"] for r in rr]); d = np.array([r["d"] for r in rr])
    print("corr(rel, d_param-nonparam):", np.corrcoef(rel, d)[0, 1])
    for th in (.3, .4, .5, .6, .7):
        g = np.where(rel > th, 0, -d)  # gain of gated vs always-param (choose nonparam when rel<=th)
        print(f"th {th}: median gated−param {np.median(g):+.2f}; gated−nonparam {np.median(np.where(rel>th, d, 0)):+.2f}; oracle−param {np.median(np.maximum(0,-d)):+.2f}")
    relc = np.concatenate([r["rel_c"] for r in rr]); dc = np.concatenate([r["d_c"] for r in rr])
    print("per-lead corr:", np.corrcoef(relc, dc)[0, 1])
    for th in (.3, .5, .7):
        print(f"per-lead th {th}: gated−param mean {np.mean(np.where(relc > th, 0, -dc)):+.2f}  gated−nonparam {np.mean(np.where(relc > th, dc, 0)):+.2f}")
