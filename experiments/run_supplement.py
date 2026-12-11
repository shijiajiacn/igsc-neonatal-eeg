"""Supplementary experiments: standard baselines and generator/model mismatch.

Adds to the 2026-12-08 release (imports its analysis code read-only):
  * Baselines: Broadband without the quality gate W (same template and gains as the
    archived gated Broadband) and local-median AAS (comparators.ensemble, +-15 s,
    leave-current-beat-out), alongside archived OBS-3PC / OBS-Overlap.
  * Mismatch: the archived generator places a fixed two-Gaussian pulse exactly at the
    ECG anchors with identical morphology in every lead. Here we perturb it while every
    method still receives the unmodified ECG anchors:
      det4 / det8      whole-beat timing error, iid N(0, sigma) ms (anchor detection)
      tl10/tl20/tl40   tail latency jitter, iid N(0, sigma) ms (pulse transit variability)
      tlresp           tail latency +-20 ms at 0.3 Hz respiration + iid 10 ms
      twvar            tail width iid lognormal (sd 0.15)
      leadhet          static per-lead tail latency (sd 30 ms), width (lognormal 0.2),
                       core/tail ratio (lognormal 0.5) and core polarity flip on two leads
      drift            tail latency +40 ms and width x1.3, linear across 180 s
      combo            det4 + tl20 + leadhet + drift
Everything else follows the stationary benchmark: original pulse, per-lead slow-band
ratio R on 60-175 s, core-tail shared (rho_ct=1) or shuffled (rho_ct=0, identical
shuffle to the archive), calibration 0-30 s, scoring 60-175 s, 70 evaluation infants.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # repository root
ANA = ROOT / "stebmf"                   # parametric stage and comparators
DATA = Path(os.environ.get("IGSC_DATA", ROOT / "data"))   # see README: Data
os.environ.setdefault("CGCS_EXCERPTS", str(DATA / "helsinki_excerpts"))    # 600-780 s excerpts (stebmf/fetch_official_excerpts.py)
os.environ.setdefault("CGCS_EDFS", str(DATA / "helsinki_annotations"))     # annotations_2017_{A,B,C}.csv from Zenodo 2547147
sys.path.insert(0, str(ANA))

from comparators import ensemble  # noqa: E402
from experiments import bp, cal, fit, fs, overlay_inputs, sl, SEED  # noqa: E402
from projection import broadband_gain  # noqa: E402
from run_corrected import energy, read, render  # noqa: E402
from st_ebmf import obs_niazy, st_ebmf  # noqa: E402

CONDS = ("none", "det4", "det8", "tl10", "tl20", "tl40", "tlresp", "twvar", "leadhet", "drift", "combo")
RATIOS = (0.5, 1.0, 2.0)
METHODS = ("st_ebmf", "st_indep", "bb_gated", "bb_ungated", "aas", "obs3", "obs_ov")
BANDS = {"low": (0.5, 4.0), "high": (8.0, 40.0)}


def static_scale(sid):
    """Per-lead scale drawn first in overlay_inputs (cancels after per-lead RMS scaling)."""
    rng = np.random.default_rng(SEED + sid)
    return np.clip(rng.normal(1, .15, 4), .5, 1.5)


def mismatch_params(cond, sid, p):
    """Per-beat and per-lead perturbations; one realization per infant and condition."""
    nb = len(p)
    rng = np.random.default_rng(7_770_000 + 100 * sid + CONDS.index(cond))
    t = p / fs
    P = dict(shift=np.zeros(nb), tlat=np.zeros(nb), twid=np.ones(nb),
             llat=np.zeros(4), lwid=np.ones(4), lratio=np.ones(4), lpol=np.ones(4))
    parts = {"combo": ("det4", "tl20", "leadhet", "drift")}.get(cond, (cond,))
    for c in parts:
        if c in ("det4", "det8"):
            sd = (4 if c == "det4" else 8) / 1000
            P["shift"] += np.clip(rng.normal(0, sd, nb), -3 * sd, 3 * sd)
        elif c in ("tl10", "tl20", "tl40"):
            sd = int(c[2:]) / 1000
            P["tlat"] += np.clip(rng.normal(0, sd, nb), -3 * sd, 3 * sd)
        elif c == "tlresp":
            P["tlat"] += .020 * np.sin(2 * np.pi * .3 * t + rng.uniform(0, 2 * np.pi)) + np.clip(rng.normal(0, .010, nb), -.03, .03)
        elif c == "twvar":
            P["twid"] *= rng.lognormal(-.5 * .15 ** 2, .15, nb)
        elif c == "leadhet":
            P["llat"] += np.clip(rng.normal(0, .030, 4), -.06, .06)
            P["lwid"] *= rng.lognormal(0, .2, 4)
            P["lratio"] *= rng.lognormal(0, .5, 4)
            P["lpol"][rng.choice(4, 2, replace=False)] = -1
        elif c == "drift":
            frac = t / (len_sec := 180.0)
            P["tlat"] += .040 * frac
            P["twid"] *= 1 + .3 * frac
    return P


def render_pulse(x, p, h, s, sp, P, support=(40, 230)):
    """Unit-ratio pulse train (before multiplying by R), per-lead slow-band RMS matched on 60-175 s."""
    N = len(x)
    V = np.zeros((N, 4))
    for i, k in enumerate(p):
        lo = max(0, k - support[0]); hi = min(N, k + support[1])
        u = (np.arange(lo, hi) - k) / fs
        d = P["shift"][i]
        core = .35 * h[i] * np.exp(-((u - d) / .022) ** 2)
        mu = .17 + d + P["tlat"][i] + P["llat"]
        w = .10 * P["twid"][i] * P["lwid"]
        tail = 1.4 * s[i] * np.exp(-((u[:, None] - mu[None, :]) / w[None, :]) ** 2)
        V[lo:hi] += core[:, None] * (P["lpol"] * P["lratio"])[None, :] + tail
    V *= sp[None, :]
    V *= np.sqrt(np.mean(bp(x, .5, 4)[sl] ** 2, 0)) / np.maximum(1e-12, np.sqrt(np.mean(bp(V, .5, 4)[sl] ** 2, 0)))
    return V


def broadband_pair(y, p):
    """Archived Broadband (template x centred gain x quality gate W) and the same without W."""
    T, H, W = fit(y, fs, p)
    if isinstance(H, dict) or not np.any(W):
        # Archived pipeline bypasses; ungated still subtracts if a template exists.
        return y, y
    valid = (p >= 30) & (p + 107 < len(y))
    B = H.copy()
    B[valid] = broadband_gain(y[p[valid, None] + np.arange(-30, 107)], T)
    return render(y, p, T, B, W), render(y, p, T, B, np.ones_like(W))


def recover_all(y, p):
    abl, _ = st_ebmf(y, p, T=None, W_gate=None, use_dual_basis=True, return_ablation=True)
    bb_g, bb_u = broadband_pair(y, p)
    return dict(st_ebmf=abl["st_ebmf"], st_indep=abl["st_indep"], bb_gated=bb_g, bb_ungated=bb_u,
                aas=ensemble(y, fs, p, neighbors=False),
                obs3=obs_niazy(y, p, K_pcs=3, solve_overlap=False),
                obs_ov=obs_niazy(y, p, K_pcs=3, solve_overlap=True))


def tails_for(sid, h, p):
    from scipy.stats import norm, rankdata
    z0 = np.random.default_rng(331700 + sid * 10).normal(size=len(p))
    ranks = norm.ppf((rankdata(h) - 0.5) / len(h))
    out = {}
    for rho in (0, 1):
        mix = rho * ranks + np.sqrt(1.0 - rho * rho) * z0
        l = np.empty_like(h); l[np.argsort(mix)] = np.sort(h)
        out[rho] = l
    return out


def eval_infant(sid, conds=CONDS):
    x, p, h, wave = overlay_inputs(sid)
    sp = static_scale(sid)
    tails = tails_for(sid, h, p)
    rows = []
    for cond in conds:
        P = mismatch_params(cond, sid, p)
        for rho, s in tails.items():
            unit = render_pulse(x, p, h, s, sp, P)
            for R in RATIOS:
                ov = R * unit
                recs = recover_all(x + ov, p)
                for band, (lo, hi) in BANDS.items():
                    Pw = energy(ov, lo, hi)
                    rows.append(dict(sid=sid, cond=cond, R=R, rho_ct=rho, band=band,
                                     **{m: float(10 * np.log10(Pw / max(energy(v - x, lo, hi), 1e-24)))
                                        for m, v in recs.items()}))
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def smoke(sid=9):
    """Renderer reproduces the archive at zero mismatch; ST-EBMF ER matches archived score."""
    x, p, h, wave = overlay_inputs(sid)
    tails = tails_for(sid, h, p)
    zero = mismatch_params("none", sid, p)
    a = wave(tails[0]); b = render_pulse(x, p, h, tails[0], static_scale(sid), zero, support=(25, 179))
    print("renderer max |diff| vs archive wave():", float(np.max(np.abs(a - b))), "scale", float(np.max(np.abs(a))))
    ov = 1.0 * a
    rec = st_ebmf(x + ov, p, T=None, W_gate=None)
    for band, (lo, hi) in BANDS.items():
        er = 10 * np.log10(energy(ov, lo, hi) / energy(rec - x, lo, hi))
        print(f"infant {sid} original R=1 rho=0 {band}: ST-EBMF ER = {er:.4f} dB")
    with open(ANA / "q1_stationary_scores.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if int(r["sid"]) == sid and r["profile"] == "original" and float(r["R"]) == 1 and int(r["rho"]) == 0:
                print("  archived", r["band"], r["st_ebmf"], "broad", r["broad"])
    t0 = time.time(); eval_infant(sid, conds=("combo",)); print("one condition x 2 rho x 3 R:", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.smoke:
        smoke(); sys.exit()
    split = read("frozen_model.json")
    ids = sorted(split["train"] + split["test"])
    assert len(ids) == 70
    if a.limit:
        ids = ids[: a.limit]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = [r for block in ex.map(eval_infant, ids) for r in block]
    write(HERE / "supplement_scores.csv", rows)
    print("rows", len(rows), "infants", len(ids), "elapsed", round(time.time() - t0), "s")
