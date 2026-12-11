"""Summaries for the clean holdout (endpoints as fixed in HOLDOUT_PROTOCOL.md)."""
import sys
import numpy as np
import pandas as pd
import run_supplement as rs

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "holdout"
G = pd.read_csv(rs.HERE / f"{PREFIX}_grid_scores.csv", encoding="utf-8-sig")
N = pd.read_csv(rs.HERE / f"{PREFIX}_native_scores.csv", encoding="utf-8-sig")
TEST = set(rs.read("frozen_model.json")["test"])
COMP = [c for c in ("aas", "st", "arls") if c in G]


def boot_ci(d, ids, B=2000):
    rng = np.random.default_rng(570181); u = np.unique(ids); m = {i: d[ids == i].mean() for i in u}
    v = np.array([m[i] for i in u]); bs = np.median(v[rng.integers(0, len(v), (B, len(v)))], 1)
    return np.median(v), *np.percentile(bs, [2.5, 97.5])


def subsets(df):
    out = {}
    for s in df["set"].unique():
        d = df[df["set"] == s]; out[s] = d
        if s.startswith("H2"):
            out[s + "-test"] = d[d.sid.isin(TEST)]; out[s + "-train"] = d[~d.sid.isin(TEST)]
    return out


md = [f"# {PREFIX} summary", "", "## Semi-sim ER differences per cell (median over infants, 95% infant bootstrap)", ""]
for name, d in subsets(G).items():
    md.append(f"### {name} (n={d.sid.nunique()})"); md.append("")
    md.append("| comparison | band | wins | losses | ties | median Δ range |"); md.append("|---|---|---|---|---|---|")
    for c in COMP:
        for band in ("low", "high"):
            w = l = t = 0; meds = []
            for _, cell in d[d.band == band].groupby(["cond", "rho_ct", "R"]):
                med, lo, hi = boot_ci((cell.v3 - cell[c]).values, cell.sid.values); meds.append(med)
                w += lo > 0; l += hi < 0; t += lo <= 0 <= hi
            md.append(f"| v3 − {c} | {band} | {w} | {l} | {t} | {min(meds):+.2f} … {max(meds):+.2f} |")
    md.append("")
md += ["## Native ECG-locked artifact", "", "| set | band | n | raw detectable | still: v3 | still: AAS | still: ST | still: ARLS | introduced v3/AAS | change% v3 / AAS |", "|---|---|---|---|---|---|---|---|---|---|"]
N = N[N.get("skipped").isna()] if "skipped" in N else N
for name, d in subsets(N).items():
    for band in ("low", "high"):
        det = d[f"{band}_raw_plock"] > d[f"{band}_raw_null_p95"]
        st = {k: int(((d[f"{band}_{k}_plock"] > d[f"{band}_{k}_null_p95"]) & det).sum()) for k in ("v3", "aas", "st", "arls")}
        it = {k: int(((d[f"{band}_{k}_plock"] > d[f"{band}_{k}_null_p95"]) & ~det).sum()) for k in ("v3", "aas")}
        md.append(f"| {name} | {band} | {len(d)} | {int(det.sum())} | {st['v3']} | {st['aas']} | {st['st']} | {st['arls']} | {it['v3']}/{it['aas']} | "
                  f"{d[f'{band}_v3_change_pct'].median():.1f} / {d[f'{band}_aas_change_pct'].median():.1f} |")
txt = "\n".join(md); print(txt); open(rs.HERE / f"{PREFIX}_tables.md", "w", encoding="utf-8").write(txt + "\n")
