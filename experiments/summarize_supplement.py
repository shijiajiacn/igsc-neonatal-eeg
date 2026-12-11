"""Summaries for run_supplement.py: infant medians with 95% percentile bootstrap intervals
(10 000 resamples of infants, seed 570181, as in the manuscript)."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("st_ebmf", "st_indep", "bb_gated", "bb_ungated", "aas", "obs3", "obs_ov")
VERSUS = ("bb_gated", "bb_ungated", "aas", "obs_ov", "st_indep")
CONDS = ("none", "det4", "det8", "tl10", "tl20", "tl40", "tlresp", "twvar", "leadhet", "drift", "combo")


def boot(v):
    v = np.asarray(v, float)
    rng = np.random.default_rng(570181)
    idx = rng.integers(len(v), size=(10000, len(v)))
    lo, hi = np.percentile(np.median(v[idx], axis=1), [2.5, 97.5])
    return float(np.median(v)), float(lo), float(hi)


def main():
    with open(HERE / "supplement_scores.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = defaultdict(dict)  # (cond,R,rho,band) -> sid -> {method: er}
    for r in rows:
        data[r["cond"], float(r["R"]), int(r["rho_ct"]), r["band"]][int(r["sid"])] = {m: float(r[m]) for m in METHODS}
    out = []
    for (cond, R, rho, band), by in sorted(data.items(), key=lambda kv: (CONDS.index(kv[0][0]), kv[0][1:])):
        sids = sorted(by)
        other = data[cond, R, rho, "high" if band == "low" else "low"]
        base = data["none", R, rho, band]
        row = dict(cond=cond, R=R, rho_ct=rho, band=band, n=len(sids))
        for m in METHODS:
            row[f"med_{m}"] = float(np.median([by[s][m] for s in sids]))
        for v in VERSUS:
            med, lo, hi = boot([by[s]["st_ebmf"] - by[s][v] for s in sids])
            row[f"d_{v}"], row[f"d_{v}_lo"], row[f"d_{v}_hi"] = med, lo, hi
            row[f"dual_{v}"] = sum(by[s]["st_ebmf"] > by[s][v] and other[s]["st_ebmf"] > other[s][v] for s in sids)
        for m in METHODS:  # loss relative to the matched no-mismatch condition, paired within infant
            med, lo, hi = boot([by[s][m] - base[s][m] for s in sids])
            row[f"loss_{m}"], row[f"loss_{m}_lo"], row[f"loss_{m}_hi"] = med, lo, hi
        row["bb_gated_bypass"] = sum(abs(by[s]["bb_gated"]) < 1e-9 for s in sids)
        out.append(row)
    with open(HERE / "supplement_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    def fmt(r, k):
        return f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"

    lines = []
    for R in (0.5, 1.0, 2.0):
        for rho in (0, 1):
            lines.append(f"\n### R = {R}, rho_ct = {rho}\n")
            lines.append("| Condition | Band | ST-EBMF | BB gated | BB ungated | AAS | OBS-Ov | ST−BB ungated | ST−AAS | ST−BB gated | ST loss vs none | Dual>BBu | Dual>AAS | BB gated bypass |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in out:
                if r["R"] == R and r["rho_ct"] == rho:
                    lines.append(f"| {r['cond']} | {r['band']} | {r['med_st_ebmf']:+.2f} | {r['med_bb_gated']:+.2f} | {r['med_bb_ungated']:+.2f} | "
                                 f"{r['med_aas']:+.2f} | {r['med_obs_ov']:+.2f} | {fmt(r, 'd_bb_ungated')} | {fmt(r, 'd_aas')} | {fmt(r, 'd_bb_gated')} | "
                                 f"{fmt(r, 'loss_st_ebmf')} | {r['dual_bb_ungated']}/70 | {r['dual_aas']}/70 | {r['bb_gated_bypass']}/70 |")
    (HERE / "supplement_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("summary rows", len(out))


if __name__ == "__main__":
    main()
