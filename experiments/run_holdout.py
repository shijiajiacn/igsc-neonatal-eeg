"""Clean holdout run (protocol: HOLDOUT_PROTOCOL.md, frozen before execution).
H1: unseen infants {1,5,14,38,39,41,50,63,69} at 600-780 s.
H2: 70 study infants at 1800-1980 s and 2700-2880 s.
Frozen v3 (run_final3.estimators) vs ST-EBMF, AAS and ARLS."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run_supplement as rs
import run_final3 as f3
from baselines2 import arls
from comparators import ensemble, ecg_anchors
from run_native import locked_power
from experiments import SEED
from st_ebmf import st_ebmf

FULL = rs.os.environ.get("IGSC_HELSINKI_FULL", str(rs.DATA / "helsinki_full"))   # eeg{sid}_full.npz (tools/fetch_full.py)
H1 = (1, 5, 14, 38, 39, 41, 50, 63, 69)
WINDOWS = {"H1": 600, "H2a": 1800, "H2b": 2700}
CONDS = ("none", "tl20", "leadhet", "combo")


def inputs(sid, t0):
    """Same construction as experiments.overlay_inputs, from the full recording."""
    X = np.load(f"{FULL}/eeg{sid}_full.npz")["X"][t0 * rs.fs:(t0 + 180) * rs.fs].astype(float)
    x = X[:, :4]; ecg = X[:, 4]; p = ecg_anchors(ecg, rs.fs)
    rng = np.random.default_rng(SEED + sid); rng.normal(1, .15, 4); t = p / rs.fs
    h = (1 + .45 * np.cos(2 * np.pi * .3 * t + .5)) * rng.lognormal(-.5 * .15 ** 2, .15, len(t)) * (1 + .3 * np.sin(2 * np.pi * t / 420 + .7))
    return x, ecg, p, h


def recover(y, ecg, p):
    v3, gq = f3.estimators(y, p)
    return dict(v3=v3["v3"], st=st_ebmf(y, p), aas=ensemble(y, rs.fs, p, neighbors=False), arls=arls(y, ecg)), gq


def run(job):
    set_, sid = job; t0 = WINDOWS[set_]
    try:
        x, ecg, p, h = inputs(sid, t0)
        s0, s1 = rs.sl.start, rs.sl.stop
        if np.sum((p >= s0) & (p < s1)) < 60: return dict(set=set_, sid=sid, skipped="fewer than 60 beats"), []
        sp = rs.static_scale(sid); tails = rs.tails_for(sid, h, p); grid = []
        for cond in CONDS:
            P = rs.mismatch_params(cond, sid, p)
            for rho, s in tails.items():
                unit = rs.render_pulse(x, p, h, s, sp, P)
                for R in rs.RATIOS:
                    ov = R * unit; recs, gq = recover(x + ov, ecg, p)
                    for band, (lo, hi) in rs.BANDS.items():
                        Pw = rs.energy(ov, lo, hi)
                        grid.append(dict(set=set_, sid=sid, cond=cond, R=R, rho_ct=rho, band=band, slow_param=gq["slow_param"],
                                         **{k: float(10 * np.log10(Pw / max(rs.energy(v - x, lo, hi), 1e-24))) for k, v in recs.items()}))
        recs, gq = recover(x, ecg, p); recs["raw"] = x
        pw = p[(p >= s0) & (p < s1)] - s0
        lags = np.random.default_rng(424242 + sid).integers(2 * rs.fs, s1 - s0 - 2 * rs.fs, 100)
        nat = dict(set=set_, sid=sid, slow_param=gq["slow_param"])
        for band, (lo, hi) in rs.BANDS.items():
            xb = rs.bp(x, lo, hi)[rs.sl]; ref = np.sqrt(np.mean(xb ** 2))
            for k, v in recs.items():
                z = rs.bp(v, lo, hi)[rs.sl]; null = np.array([locked_power(np.roll(z, int(l), 0), pw)[0] for l in lags])
                nat[f"{band}_{k}_plock"] = locked_power(z, pw)[0]; nat[f"{band}_{k}_null_p95"] = float(np.percentile(null, 95))
                nat[f"{band}_{k}_change_pct"] = float(100 * np.sqrt(np.mean((z - xb) ** 2)) / ref)
        return nat, grid
    except Exception as e:
        return dict(set=set_, sid=sid, skipped=repr(e)), []


if __name__ == "__main__":
    study = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    jobs = [("H1", s) for s in H1] + [(w, s) for w in ("H2a", "H2b") for s in study]
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(run, jobs))
    rs.write(rs.HERE / "holdout_grid_scores.csv", [r for _, g in res for r in g])
    nat = [n for n, _ in res]; keys = sorted({k for n in nat for k in n}, key=lambda k: (k not in ("set", "sid", "skipped", "slow_param"), k))
    rs.write(rs.HERE / "holdout_native_scores.csv", [{k: n.get(k, "") for k in keys} for n in nat])
    print("done; skipped:", [(n["set"], n["sid"], n["skipped"]) for n in nat if "skipped" in n])
