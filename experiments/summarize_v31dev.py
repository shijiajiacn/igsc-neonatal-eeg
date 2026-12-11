"""v3.1 on the Helsinki development set (600-780 s, 70 infants): manuscript tables -> v31dev_tables.md."""
import numpy as np
import summarize_final as S
from summarize_supplement import boot, CONDS

G = S.load("final31_grid_scores.csv")
v3 = {S.key(r): r for r in S.load("final3_grid_scores.csv")}
sup = {S.key(r): r for r in S.load("supplement_scores.csv")}
b2 = {S.key(r): r for r in S.load("baselines2_grid_scores.csv")}
for r in G:
    k = S.key(r); r["v31"] = r["v3"]; r["v3"] = v3[k]["v3"]
    for c in ("st_ebmf", "aas", "obs_ov", "bb_ungated", "st_indep"): r[c] = sup[k][c]
    for c in ("arls", "ica"): r[c] = b2[k][c]
md = ["# v3.1 development-set summary (Helsinki 600–780 s, N = 70)\n"]

# 1. absolute ER, no mismatch
meths = ("bb_ungated", "aas", "arls", "ica", "obs_ov", "st_ebmf", "v31")
md += ["## Median ER (dB), condition none, ρ=0 / ρ=1\n", "| band | R | " + " | ".join(meths) + " |", "|---" * (len(meths) + 2) + "|"]
for band in ("low", "high"):
    for R in (0.5, 1.0, 2.0):
        cells = []
        for m in meths:
            v = [np.median([float(r[m]) for r in G if r["band"] == band and r["cond"] == "none" and float(r["R"]) == R and int(r["rho_ct"]) == rho]) for rho in (0, 1)]
            cells.append(f"{v[0]:+.2f} / {v[1]:+.2f}")
        md.append(f"| {band} | {R} | " + " | ".join(cells) + " |")

# 2. paired v3.1 - comparator: per-condition medians and win/loss counts
comps = [("v31−aas", "v31", "aas"), ("v31−st", "v31", "st_ebmf"), ("v31−obs_ov", "v31", "obs_ov"),
         ("v31−arls", "v31", "arls"), ("v31−ica", "v31", "ica"), ("v31−v3", "v31", "v3")]
for band in ("low", "high"):
    m, cnt = S.cells(G, None, comps, band)
    md += [f"\n## Paired Δ per cell, {band} band (median [95% CI])\n", "| cell | " + " | ".join(c[0] for c in comps) + " |", "|---" * (len(comps) + 1) + "|"] + m
    md.append("\nCI>0 / CI<0 (all 70; test 35): " + "; ".join(f"{k}: {v[0]}/{v[1]} ; {v[2]}/{v[3]}" for k, v in cnt.items()))

# 3. ictal
I = S.load("final31_ictal_scores.csv"); L = {(r["sid"], r["cond"], r["R"], r["rho_ct"]): r for r in S.load("lrc_ictal_scores.csv")}
md += ["\n## Ictal 0.5–40 Hz ER (N = 11 infants × 2 ρ), median [95% CI]\n", "| cond | R | v3.1 | AAS | ST | v3.1−AAS | v3.1−ST | corr v3.1 / AAS / ST |", "|---|---|---|---|---|---|---|---|"]
for cond in ("none", "combo"):
    for R in sorted({float(r["R"]) for r in I}):
        rr = [r for r in I if r["cond"] == cond and float(r["R"]) == R and (r["sid"], r["cond"], r["R"], r["rho_ct"]) in L]
        if not rr: continue
        a = [float(r["er_v3"]) for r in rr]; o = [L[r["sid"], r["cond"], r["R"], r["rho_ct"]] for r in rr]
        aa = [float(x["er_aas"]) for x in o]; st = [float(x["er_st"]) for x in o]
        c = [np.median([float(r["corr_v3"]) for r in rr]), np.median([float(x["corr_aas"]) for x in o]), np.median([float(x["corr_st"]) for x in o])]
        md.append(f"| {cond} | {R} | {np.median(a):+.2f} | {np.median(aa):+.2f} | {np.median(st):+.2f} | {S.fmt(boot(np.subtract(a, aa)))} | {S.fmt(boot(np.subtract(a, st)))} | {c[0]:.3f} / {c[1]:.3f} / {c[2]:.3f} |")

# 4. native
N = S.load("final31_native_scores.csv"); N0 = {r["sid"]: r for r in S.load("native_scores.csv")}
N3 = {r["sid"]: r for r in S.load("final3_native_scores.csv")}; NB = {r["sid"]: r for r in S.load("baselines2_native_scores.csv")}
for r in N:
    for k in [k for k in r if k.startswith(("low_v3_", "high_v3_"))]: r[k.replace("_v3_", "_v31_")] = r.pop(k)
    r.update({k: v for k, v in N0[r["sid"]].items() if k != "sid"})
    r.update({k: v for k, v in N3[r["sid"]].items() if k.startswith(("low_v3_", "high_v3_"))})
    r.update({k: v for k, v in NB[r["sid"]].items() if k != "sid"})
md.append("\n## Native (R = 0), 60–175 s")
md += S.native(N, ("raw", "st", "v3", "v31", "aas", "arls", "ica", "obs_ov", "bb_ungated"))
md.append(f"\nslow parametric branch chosen: {sum(int(r['slow_param']) for r in N)}/70; latency gate on: {sum(int(r['gate']) for r in N)}/70")
open(S.HERE / "v31dev_tables.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
