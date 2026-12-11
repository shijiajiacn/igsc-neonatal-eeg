"""Summaries: gated final estimator (final_*.csv) and two-band LRC (lrc2_*.csv)."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from summarize_supplement import boot, CONDS
HERE = Path(__file__).resolve().parent
import run_supplement as _rs
TEST = set(_rs.read("frozen_model.json")["test"])
def load(n): return list(csv.DictReader(open(HERE / n, encoding="utf-8-sig")))
def key(r): return (int(r["sid"]), r["cond"], float(r["R"]), int(r["rho_ct"]), r["band"])
def fmt(t): return f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
def cells(rows, cols, comps, band):
    """comps: list of (name, a, b). Returns md lines and counts of CI>0 / CI<0 per comp (all and test-only)."""
    D = defaultdict(list)
    for r in rows:
        if r["band"] == band: D[r["cond"], float(r["R"]), int(r["rho_ct"])].append(r)
    cnt = {c[0]: [0, 0, 0, 0] for c in comps}; md = []
    for (cond, R, rho), rs_ in sorted(D.items(), key=lambda k: (CONDS.index(k[0][0]), k[0][1], k[0][2])):
        line = [f"{cond} R={R} ρ={rho}"]
        for name, a, b in comps:
            d = [float(r[a]) - float(r[b]) for r in rs_]; t = boot(d); line.append(fmt(t))
            cnt[name][0] += t[1] > 0; cnt[name][1] += t[2] < 0
            dt = [float(r[a]) - float(r[b]) for r in rs_ if int(r["sid"]) in TEST]
            if dt: tt = boot(dt); cnt[name][2] += tt[1] > 0; cnt[name][3] += tt[2] < 0
        md.append("| " + " | ".join(line) + " |")
    return md, cnt
def native(rows, methods):
    md = []
    for band in ("low", "high"):
        det = [r for r in rows if float(r[f"{band}_raw_plock"]) > float(r[f"{band}_raw_null_p95"])]
        cl = [r for r in rows if r not in det]
        md.append(f"\n**{band}**：原生锁相伪迹可检出 {len(det)}/70\n\n| 方法 | 可检出者中锁相/零分布均值（中位） | 仍可检出 | 干净者中新引入 | 总改动 % |\n|---|---|---|---|---|")
        for m in methods:
            ratio = np.median([float(r[f"{band}_{m}_plock"]) / float(r[f"{band}_{m}_null_mean"]) for r in det])
            still = sum(float(r[f"{band}_{m}_plock"]) > float(r[f"{band}_{m}_null_p95"]) for r in det)
            intro = sum(float(r[f"{band}_{m}_plock"]) > float(r[f"{band}_{m}_null_p95"]) for r in cl)
            ch = boot([float(r[f"{band}_{m}_change_pct"]) for r in rows]) if m != "raw" else (0, 0, 0)
            md.append(f"| {m} | {ratio:.2f} | {still}/{len(det)} | {intro}/{len(cl)} | {ch[0]:.1f} [{ch[1]:.1f},{ch[2]:.1f}] |")
    return md
def main(which):
    md = []
    if which == "final":
        G = load("final_grid_scores.csv"); base = {key(r): r for r in load("lrc_grid_scores.csv")}
        for r in G:
            b = base[key(r)]
            for c in ("st_lrc", "aas", "obs_ov", "bb_ungated"): r[c] = b[c]
        md.append("## 门控激活率（按条件，R）\n\n| 条件 | R=0.5 | R=1 | R=2 |\n|---|---|---|---|")
        for cond in CONDS:
            v = [np.mean([float(r["gate"]) for r in G if r["cond"] == cond and float(r["R"]) == R and r["band"] == "low"]) for R in (0.5, 1.0, 2.0)]
            md.append(f"| {cond} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
        md.append("\nCRB 中位 (ms) / 信号潜伏期 sd 中位 (ms)：" + ", ".join(
            f"{c}: {np.median([float(r['crb_ms']) for r in G if r['cond']==c and r['band']=='low']):.0f}/{np.median([float(r['sig_ms']) for r in G if r['cond']==c and r['band']=='low']):.0f}" for c in CONDS))
        comps = [("final−st_lrc", "final", "st_lrc"), ("always−st_lrc", "always", "st_lrc"), ("final−aas", "final", "aas"), ("final−obs_ov", "final", "obs_ov")]
        for band in ("low", "high"):
            m, cnt = cells(G, None, comps, band)
            md += [f"\n## {band} band\n", "| 格子 | " + " | ".join(c[0] for c in comps) + " |", "|---" * (len(comps) + 1) + "|"] + m
            md.append("\n显著正/负（全体；测试组）：" + "；".join(f"{k}: {v[0]}/{v[1]} ; {v[2]}/{v[3]}" for k, v in cnt.items()))
        I = load("final_ictal_scores.csv"); bi = {(r["sid"], r["cond"], r["R"], r["rho_ct"]): r for r in load("lrc_ictal_scores.csv")}
        md.append("\n## 发作段（final − st_lrc，ER dB；中位 [区间]，不劣例数）\n")
        for cond in ("none", "combo"):
            for R in sorted({float(r["R"]) for r in I}):
                d = [float(r["er_final"]) - float(bi[r["sid"], r["cond"], r["R"], r["rho_ct"]]["er_st_lrc"]) for r in I if r["cond"] == cond and float(r["R"]) == R]
                if d: md.append(f"- {cond} R={R}: {fmt(boot(d))}，{sum(x >= -0.05 for x in d)}/{len(d)}")
        N = load("final_native_scores.csv")
        md.append("\n## 原生记录（R=0）总改动 %：" + "；".join(f"{b}-{k}: {np.median([float(r[f'{b}_{k}']) for r in N]):.1f}" for b in ("low", "high") for k in ("final", "always", "k2")))
        md.append(f"门控开启 {sum(int(float(r['gate'])) for r in N)}/70")
        out = "final_tables.md"
    else:
        G = load("lrc2_grid_scores.csv"); base = {key(r): r for r in load("supplement_scores.csv")}
        for r in G:
            b = base[key(r)]
            for c in ("aas", "obs_ov"): r[c] = b[c]
        comps = [("lrc2−lrc", "st_lrc2", "st_lrc"), ("lrc2−st", "st_lrc2", "st"), ("lrc2−aas", "st_lrc2", "aas")]
        for band in ("low", "high"):
            m, cnt = cells(G, None, comps, band)
            md += [f"\n## {band} band\n", "| 格子 | " + " | ".join(c[0] for c in comps) + " |", "|---" * (len(comps) + 1) + "|"] + m
            md.append("\n显著正/负（全体；测试组）：" + "；".join(f"{k}: {v[0]}/{v[1]} ; {v[2]}/{v[3]}" for k, v in cnt.items()))
        md += native(load("lrc2_native_scores.csv"), ("raw", "st", "st_lrc", "st_lrc2"))
        out = "lrc2_tables.md"
    open(HERE / out, "w", encoding="utf-8").write("\n".join(md)); print("\n".join(md))
if __name__ == "__main__": main(sys.argv[1])
