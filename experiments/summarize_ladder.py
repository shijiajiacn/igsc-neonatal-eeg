"""Component ladder on the Helsinki development set (N = 70) and v3.1 gate usage -> ladder_tables.md.
A ST-EBMF -> B +two-band pw LRC (st_v2) -> C +latency gate (v2) -> D +slow-branch gate (v3) -> E +centring (v3.1)."""
import time
import numpy as np
import summarize_final as S
from summarize_supplement import boot, CONDS

G = S.load("final31_grid_scores.csv")
src = {"A": ("supplement_scores.csv", "st_ebmf"), "B": ("final2_grid_scores.csv", "st_v2"),
       "C": ("final2_grid_scores.csv", "v2"), "D": ("final3_grid_scores.csv", "v3"), "E": ("final31_grid_scores.csv", "v3")}
tabs = {f: {S.key(r): r for r in S.load(f)} for f in {v[0] for v in src.values()}}
for r in G:
    k = S.key(r)
    for st, (f, c) in src.items(): r[st] = tabs[f][k][c]
    r["aas"] = tabs["supplement_scores.csv"][k]["aas"]
md = ["# Component ladder (development set, N = 70)\n",
      "| stage | slow ER none R=0.5/1/2 (ρ=0) | core ER none R=0.5/1/2 (ρ=0) | vs previous: slow CI>0/CI<0 | core CI>0/CI<0 | vs AAS slow CI>0/CI<0 | vs AAS core |",
      "|---|---|---|---|---|---|---|"]
prev = None
for st in "ABCDE":
    med = {b: [np.median([float(r[st]) for r in G if r["band"] == b and r["cond"] == "none" and float(r["R"]) == R and int(r["rho_ct"]) == 0]) for R in (0.5, 1, 2)] for b in ("low", "high")}
    cnt = {}
    for b in ("low", "high"):
        _, c = S.cells(G, None, [("p", st, prev or st), ("a", st, "aas")], b); cnt[b] = c
    pv = lambda b: f"{cnt[b]['p'][0]}/{cnt[b]['p'][1]}" if prev else "—"
    md.append(f"| {st} | " + " / ".join(f"{x:+.2f}" for x in med["low"]) + " | " + " / ".join(f"{x:+.2f}" for x in med["high"]) +
              f" | {pv('low')} | {pv('high')} | {cnt['low']['a'][0]}/{cnt['low']['a'][1]} | {cnt['high']['a'][0]}/{cnt['high']['a'][1]} |")
    prev = st

# native ladder
N0 = {r["sid"]: r for r in S.load("native_scores.csv")}; N2 = {r["sid"]: r for r in S.load("final2_native_scores.csv")}
N3 = {r["sid"]: r for r in S.load("final3_native_scores.csv")}; N31 = {r["sid"]: r for r in S.load("final31_native_scores.csv")}
nat = {"A": (N0, "st"), "B": (N2, "st_v2"), "C": (N2, "v2"), "D": (N3, "v3"), "E": (N31, "v3"), "AAS": (N0, "aas")}
md += ["\n## Native (R = 0): still detectable / introduced / change %\n", "| stage | slow | core |", "|---|---|---|"]
sids = list(N0)
for st, (T, m) in nat.items():
    cells = []
    for b in ("low", "high"):
        det = [s for s in sids if float(N0[s][f"{b}_raw_plock"]) > float(N0[s][f"{b}_raw_null_p95"])]
        sig = lambda s: float(T[s][f"{b}_{m}_plock"]) > float(T[s][f"{b}_{m}_null_p95"])
        still = sum(sig(s) for s in det); intro = sum(sig(s) for s in sids if s not in det)
        ch = np.median([float(T[s][f"{b}_{m}_change_pct"]) for s in sids])
        cells.append(f"{still}/{len(det)} / {intro}/{len(sids) - len(det)} / {ch:.1f}%")
    md.append(f"| {st} | {cells[0]} | {cells[1]} |")

# gate usage (v3.1)
md += ["\n## v3.1 gate usage (fraction of infant-conditions)\n", "| cond | R | slow parametric branch | latency gate on |", "|---|---|---|---|"]
for cond in CONDS:
    for R in (0.5, 1.0, 2.0):
        rr = [r for r in G if r["cond"] == cond and float(r["R"]) == R and r["band"] == "low"]
        md.append(f"| {cond} | {R} | {np.mean([int(r['slow_param']) for r in rr]):.2f} | {np.mean([int(r['gate']) for r in rr]):.2f} |")

# runtime: one 180 s excerpt, single thread, after warm-up
import run_v31  # noqa: F401  (installs the centred estimator)
import run_final3 as f3, run_supplement as rs
x, p, h, _ = rs.overlay_inputs(9)
f3.estimators(x, p); ts = []
for _ in range(5):
    t0 = time.perf_counter(); f3.estimators(x, p); ts.append(time.perf_counter() - t0)
md.append(f"\nRuntime, infant 9, 180 s × 4 ch, full v3.1 (calibration + reconstruction): median {np.median(ts):.2f} s over 5 runs (range {min(ts):.2f}–{max(ts):.2f})")
open(S.HERE / "ladder_tables.md", "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
