"""Native cardiac artifacts on the 70 unaugmented recordings (no superimposed pulse).

No clean reference exists, so two observable quantities are reported on 60-175 s:
  * ECG-locked power P_lock(z, band): mean square of the beat-locked average epoch
    (-0.12..+0.42 s, all four leads) of output z. Null: the same statistic after circularly
    shifting z within the scoring window by 100 random lags (>= 2 s), anchors fixed.
    Excess E = P_lock - mean(null). A recording has a detectable native artifact in a band
    when P_lock(raw) exceeds the 95th null percentile.
  * Total change: relative RMS of (z - raw) in the band (smaller = less alteration).
For each method: residual locked excess relative to raw (dB), total change (%), and the
share of the change that is beat-locked (locked power of z - raw / its total power).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import run_supplement as rs
from comparators import ensemble
from lrc import local_residual_correction as lrc
from st_ebmf import obs_niazy, st_ebmf
from st_ebmf_deriv import st_ebmf_deriv

A, B = int(.12 * rs.fs), int(.42 * rs.fs)


def locked_power(z, p):
    """z: (n, C) scoring-window band-filtered signal; p: anchors relative to window."""
    ok = p[(p >= A) & (p + B < len(z))]
    avg = np.mean([z[k - A:k + B] for k in ok], axis=0)
    return float(np.mean(avg ** 2)), len(ok)


def eval_infant(sid, n_null=100):
    x, p, _, _ = rs.overlay_inputs(sid)
    st = st_ebmf(x, p)
    d1 = st_ebmf_deriv(x, p, which="slow")
    bb_g, bb_u = rs.broadband_pair(x, p)
    recs = dict(raw=x, st=st, st_lrc=lrc(st, p), st_d1=d1, st_d1_lrc=lrc(d1, p),
                aas=ensemble(x, rs.fs, p, neighbors=False), bb_ungated=bb_u,
                obs_ov=obs_niazy(x, p, K_pcs=3, solve_overlap=True))
    s0, s1 = rs.sl.start, rs.sl.stop
    pw = p[(p >= s0) & (p < s1)] - s0
    rng = np.random.default_rng(424242 + sid)
    n = s1 - s0
    lags = rng.integers(2 * rs.fs, n - 2 * rs.fs, n_null)
    row = dict(sid=sid)
    for band, (lo, hi) in rs.BANDS.items():
        F = {k: rs.bp(v, lo, hi)[rs.sl] for k, v in recs.items()}
        ref = np.sqrt(np.mean(F["raw"] ** 2))
        for k, z in F.items():
            pl, nb = locked_power(z, pw)
            null = np.array([locked_power(np.roll(z, int(l), axis=0), pw)[0] for l in lags])
            row[f"{band}_{k}_plock"] = pl
            row[f"{band}_{k}_null_mean"] = float(null.mean())
            row[f"{band}_{k}_null_p95"] = float(np.percentile(null, 95))
            if k != "raw":
                dz = z - F["raw"]
                row[f"{band}_{k}_change_pct"] = float(100 * np.sqrt(np.mean(dz ** 2)) / ref)
                row[f"{band}_{k}_change_locked_share"] = float(locked_power(dz, pw)[0] / max(np.mean(dz ** 2), 1e-24))
        row[f"{band}_nbeats"] = nb
    return row


if __name__ == "__main__":
    if "--check" in sys.argv:
        r = eval_infant(9, n_null=30)
        for band in rs.BANDS:
            print(band, "raw plock", round(r[f"{band}_raw_plock"], 3), "null mean/p95", round(r[f"{band}_raw_null_mean"], 3), round(r[f"{band}_raw_null_p95"], 3))
            for k in ("st", "st_lrc", "st_d1_lrc", "aas", "bb_ungated", "obs_ov"):
                print("  ", k, "plock", round(r[f"{band}_{k}_plock"], 3), "change%", round(r[f"{band}_{k}_change_pct"], 1), "locked share", round(r[f"{band}_{k}_change_locked_share"], 2))
        sys.exit()
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(10) as ex:
        rows = list(ex.map(eval_infant, ids))
    rs.write(rs.HERE / "native_scores.csv", rows)
    print("rows", len(rows))
