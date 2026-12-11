"""TRAIN-only screen of the v3 nonparametric slow branch (native slow-band gap vs AAS).

Selection rule (fixed before running): among variants whose median semi-sim slow-band ER
(rho_ct=1; none/tl40/combo x R 0.5/2) is within 0.1 dB of the current v3 NON setting in every cell,
pick the lowest train native slow still-detectable count; ties -> lower median change %.
Only the nonparametric slow branch changes; the parametric branch and the core stage are untouched."""
import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import signal
import run_supplement as rs
import run_final3 as f3
from lrc_v import lrc, LP, HP
from comparators import ensemble
from run_native import locked_power

VAR = {
    "cur_h60": dict(shrink="none", half=60, detrend=False),
    "h30": dict(shrink="none", half=30, detrend=False),
    "h30_dt": dict(shrink="none", half=30, detrend=True),
    "h60_dt": dict(shrink="none", half=60, detrend=True),
    "h20": dict(shrink="none", half=20, detrend=False),
    "h30_pw": dict(shrink="pw", half=30, detrend=False),
    "h60_then_h30": "iter",
}


def variants(y, p):
    """Return {variant: estimate}; the parametric branch ignores the variant."""
    out = {}
    base, gq = f3.estimators(y, p)
    if gq["slow_param"]:
        return {k: base["v3"] for k in VAR}, gq
    from st_ebmf import st_ebmf
    k2 = st_ebmf(y, p); z0 = y - signal.sosfiltfilt(HP, y - k2, axis=0)
    for k, kw in VAR.items():
        if kw == "iter":
            z = lrc(lrc(z0, p, sos=LP, **VAR["cur_h60"]), p, sos=LP, **VAR["h30"])
        else:
            z = lrc(z0, p, sos=LP, **kw)
        out[k] = lrc(z, p, sos=HP, **f3.CORE)
    return out, gq


def stats(z, x, pw, lags):
    pl = locked_power(z, pw)[0]; null = np.array([locked_power(np.roll(z, int(l), 0), pw)[0] for l in lags])
    return pl / np.percentile(null, 95), pl > np.percentile(null, 95), 100 * np.sqrt(np.mean((z - x) ** 2)) / np.sqrt(np.mean(x ** 2))


def run(sid):
    x, p, h, _ = rs.overlay_inputs(sid); s0, s1 = rs.sl.start, rs.sl.stop; pw = p[(p >= s0) & (p < s1)] - s0
    lags = np.random.default_rng(424242 + sid).integers(2 * rs.fs, s1 - s0 - 2 * rs.fs, 100)
    xb = rs.bp(x, .5, 4)[rs.sl]
    recs, gq = variants(x, p); recs["aas"] = ensemble(x, rs.fs, p, neighbors=False)
    out = dict(sid=sid, slow_param=gq["slow_param"], raw=stats(xb, xb, pw, lags))
    for k, v in recs.items(): out[k] = stats(rs.bp(v, .5, 4)[rs.sl], xb, pw, lags)
    sp = rs.static_scale(sid); s = rs.tails_for(sid, h, p)[1]; er = {}
    for cond in ("none", "tl40", "combo"):
        ov = rs.render_pulse(x, p, h, s, sp, rs.mismatch_params(cond, sid, p))
        for R in (0.5, 2.0):
            y = x + R * ov; recs, _ = variants(y, p); recs["aas"] = ensemble(y, rs.fs, p, neighbors=False)
            for k, v in recs.items():
                for b, (lo, hi) in rs.BANDS.items(): er[cond, R, k, b] = 10 * np.log10(rs.energy(R * ov, lo, hi) / rs.energy(v - x, lo, hi))
    out["er"] = er; return out


if __name__ == "__main__":
    ids = sorted(rs.read("frozen_model.json")["train"])
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(run, ids))
    pickle.dump(res, open(rs.HERE / "dev_slow4.pkl", "wb"))
    det = [r for r in res if r["raw"][1]]; cl = [r for r in res if not r["raw"][1]]
    print(f"train: native slow detectable {len(det)}/{len(res)}; nonparametric-branch infants {sum(1 - r['slow_param'] for r in res)}")
    cells = [(c, R) for c in ("none", "tl40", "combo") for R in (0.5, 2.0)]
    ref = {cR: np.median([r["er"][cR + ("cur_h60", "low")] for r in res]) for cR in cells}
    for k in list(VAR) + ["aas"]:
        slow = {cR: np.median([r["er"][cR + (k, "low")] for r in res]) for cR in cells}
        worst = min(slow[cR] - ref[cR] for cR in cells)
        print(f"{k:13s} still {sum(r[k][1] for r in det):2d}/{len(det)} intro {sum(r[k][1] for r in cl):2d}/{len(cl)} "
              f"change {np.median([r[k][2] for r in res]):5.1f}% | slowER " + " ".join(f"{c}{R}:{slow[c, R]:5.2f}" for c, R in cells)
              + f" | worst vs cur {worst:+.2f} | core none0.5 {np.median([r['er']['none', 0.5, k, 'high'] for r in res]):5.2f}")
