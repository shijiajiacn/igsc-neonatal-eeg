"""ARLS (ECG-reference RLS) and ICA baselines on the supplementary grid and on native recordings."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run_supplement as rs
from experiments import excerpt_dir
from baselines2 import arls, ica_ecg
from run_native import locked_power


def eval_infant(sid):
    x0 = np.load(excerpt_dir / f"eeg{sid}_600to780.npz")["X"]; ecg = x0[:, 4].astype(float)
    x, p, h, _ = rs.overlay_inputs(sid); sp = rs.static_scale(sid); tails = rs.tails_for(sid, h, p)
    grid = []
    for cond in rs.CONDS:
        P = rs.mismatch_params(cond, sid, p)
        for rho, s in tails.items():
            unit = rs.render_pulse(x, p, h, s, sp, P)
            for R in rs.RATIOS:
                ov = R * unit; y = x + ov; recs = dict(arls=arls(y, ecg), ica=ica_ecg(y, p))
                for band, (lo, hi) in rs.BANDS.items():
                    Pw = rs.energy(ov, lo, hi)
                    grid.append(dict(sid=sid, cond=cond, R=R, rho_ct=rho, band=band,
                                     **{k: float(10 * np.log10(Pw / max(rs.energy(v - x, lo, hi), 1e-24))) for k, v in recs.items()}))
    recs = dict(arls=arls(x, ecg), ica=ica_ecg(x, p))
    s0, s1 = rs.sl.start, rs.sl.stop; pw = p[(p >= s0) & (p < s1)] - s0
    lags = np.random.default_rng(424242 + sid).integers(2 * rs.fs, s1 - s0 - 2 * rs.fs, 100)
    nat = dict(sid=sid)
    for band, (lo, hi) in rs.BANDS.items():
        xb = rs.bp(x, lo, hi)[rs.sl]; ref = np.sqrt(np.mean(xb ** 2))
        for k, v in recs.items():
            z = rs.bp(v, lo, hi)[rs.sl]; null = np.array([locked_power(np.roll(z, int(l), 0), pw)[0] for l in lags])
            nat[f"{band}_{k}_plock"] = locked_power(z, pw)[0]; nat[f"{band}_{k}_null_mean"] = float(null.mean())
            nat[f"{band}_{k}_null_p95"] = float(np.percentile(null, 95)); nat[f"{band}_{k}_change_pct"] = float(100 * np.sqrt(np.mean((z - xb) ** 2)) / ref)
    return grid, nat


if __name__ == "__main__":
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(11) as ex: res = list(ex.map(eval_infant, ids))
    rs.write(rs.HERE / "baselines2_grid_scores.csv", [r for g, _ in res for r in g])
    rs.write(rs.HERE / "baselines2_native_scores.csv", [n for _, n in res])
    print("done")
