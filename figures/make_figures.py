"""Figures of the manuscript (IGSC = locked v3.1 estimator). Reads the result tables in ../experiments
and writes PNG (300 dpi) + PDF to ./output. No raw EEG is needed."""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
SUP = HERE.parent / "experiments"
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SUP))
from summarize_supplement import boot  # infant bootstrap (10 000, seed 570181)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
TXT, TXT2 = "#191919", "#666666"
# fixed categorical order (reference palette, light): method identity never changes colour
COL = {"IGSC": "#257de0", "AAS": "#f47230", "ST-EBMF": "#00b894", "ARLS": "#f2a600", "ICA": "#ee7fac", "OBS-Ov": "#008a17", "BB": "#6a4ce2"}
MRK = {"IGSC": "o", "AAS": "s", "ST-EBMF": "^", "ARLS": "D", "ICA": "v", "OBS-Ov": "P", "BB": "X"}
CONDS = ("none", "det4", "det8", "tl10", "tl20", "tl40", "tlresp", "twvar", "leadhet", "drift", "combo")


def load(n): return list(csv.DictReader(open(SUP / n, encoding="utf-8-sig")))
def key(r): return (int(r["sid"]), r["cond"], float(r["R"]), int(r["rho_ct"]), r["band"])
def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


# ---------- development grid (merged) ----------
G = load("final31_grid_scores.csv")
sup = {key(r): r for r in load("supplement_scores.csv")}; b2 = {key(r): r for r in load("baselines2_grid_scores.csv")}
for r in G:
    k = key(r); r["IGSC"] = float(r["v3"]); r["AAS"] = float(sup[k]["aas"]); r["ST-EBMF"] = float(sup[k]["st_ebmf"])
    r["OBS-Ov"] = float(sup[k]["obs_ov"]); r["BB"] = float(sup[k]["bb_ungated"]); r["ARLS"] = float(b2[k]["arls"]); r["ICA"] = float(b2[k]["ica"])
def sel(cond, R, rho, band): return [r for r in G if r["cond"] == cond and float(r["R"]) == R and int(r["rho_ct"]) == rho and r["band"] == band]


# ---------- Fig 1: pipeline schematic + gate usage ----------
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
INK, MUTE, LINE = "#1d2733", "#5f6b78", "#8b97a3"
# stage hues: calibration = slate, parametric = method blue, gates = amber, nonparametric/LRC = teal
HUE = {"cal": ("#4a5a6a", "#f3f5f8"), "par": ("#1f6fcf", "#edf4fd"), "gate": ("#c27a12", "#fdf4e6"),
       "np": ("#0d8a78", "#e9f6f3"), "out": ("#1d2733", "#ffffff")}
fig = plt.figure(figsize=(7.16, 3.35))
AW = 0.665
ax = fig.add_axes([0, 0, AW, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
rng = np.random.default_rng(3)
BODY = 5.3


def card(x, y, w, h, kind, num, title, body=None, body_x=None, body_dy=6.2):
    ec, fc = HUE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=0.75, zorder=2))
    ax.add_patch(plt.Circle((x + 2.5, y + h - 2.9), 1.65, fc=ec, ec="none", zorder=4))
    ax.text(x + 2.5, y + h - 2.95, num, ha="center", va="center", fontsize=5.0 if len(num) > 1 else 5.5, color="white", weight="bold", zorder=5)
    ax.text(x + 5.0, y + h - 2.9, title, ha="left", va="center", fontsize=6.3, color=ec, weight="bold", zorder=5)
    if body:
        ax.text(body_x if body_x is not None else x + 1.8, y + h - body_dy, body, ha="left", va="top", fontsize=BODY,
                color=INK, linespacing=1.35, zorder=5)


def inset(x, y, w, h):
    (fx0, fy0) = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    (fx1, fy1) = fig.transFigure.inverted().transform(ax.transData.transform((x + w, y + h)))
    a = fig.add_axes([fx0, fy0, fx1 - fx0, fy1 - fy0]); a.axis("off"); a.patch.set_alpha(0); return a


def arrow(p0, p1, color=LINE, ls="-", lw=0.9, rad=0.0):
    ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=lw, color=color, ls=ls,
                                             shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"), zorder=1)


def path(pts, color=LINE, lw=0.9):
    ax.plot(*zip(*pts[:-1]), color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=1)
    arrow(pts[-2], pts[-1], color=color, lw=lw)


def diamond(cx, cy, w, h, text):
    ec, fc = HUE["gate"]
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], closed=True, fc=fc, ec=ec, lw=0.8, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=6.0, color=ec, weight="bold", zorder=4)


def trace(a, with_art):
    x = np.linspace(0, 6, 900); beats = np.arange(0.35, 6, 0.75)
    bg = np.convolve(rng.normal(0, 1, x.size), np.ones(25) / 25, "same") * 0.9 + rng.normal(0, 0.06, x.size)
    art = sum(1.2 * np.exp(-((x - b) / 0.022) ** 2) + 0.35 * np.exp(-((x - b - 0.18) / 0.08) ** 2) for b in beats) if with_art else 0
    a.plot(x, bg + art, lw=0.45, color=INK); a.set_xlim(0, 6); a.set_ylim(-0.9, 1.5)
    if with_art:
        for b in beats: a.plot([b, b], [-0.9, -0.65], color=HUE["np"][0], lw=0.8)


# synthetic waveforms for the glyphs (illustrative only)
tt = np.linspace(-0.12, 0.42, 300)
fast = np.exp(-(tt / 0.012) ** 2) - 0.25 * np.exp(-((tt - 0.025) / 0.012) ** 2)
slow = 0.33 * np.exp(-((tt - 0.17) / 0.07) ** 2)

# lanes
ax.add_patch(FancyBboxPatch((0.6, 49.0), 98.8, 20.4, boxstyle="round,pad=0,rounding_size=1.2", fc="#f6f7f9", ec="none", zorder=0))
ax.text(5.2, 67.6, "CALIBRATION  ·  first 30 s", fontsize=4.9, color=MUTE, weight="bold", va="center")
ax.text(53.2, 47.9, "RECONSTRUCTION  ·  whole segment", fontsize=4.9, color=MUTE, weight="bold", va="center")
ax.text(0.3, 69.8, "A", fontsize=10, weight="bold", va="top")

# 1 input
card(2, 50.6, 27, 15.4, "cal", "1", "Input", "4-ch EEG + ECG R peaks,\neach channel centred", body_dy=10.6)
trace(inset(3.4, 58.2, 24.2, 3.6), True)

# 2 prefix calibration
card(33, 50.6, 65, 15.4, "cal", "2", "Prefix calibration",
     "overlap-kernel template $T=\\Phi_{\\mathrm{fast}}+\\Phi_{\\mathrm{slow}}$\nAR(12) whitener · EB gain covariance\nCramér–Rao bounds → reliabilities $\\varrho_g$, $\\varrho_\\delta$",
     body_x=61.5, body_dy=4.6)
a = inset(35.5, 51.8, 23, 10.0)
a.fill_between(tt, 0, slow, color=HUE["np"][0], alpha=0.22, lw=0); a.plot(tt, slow, color=HUE["np"][0], lw=0.8)
a.plot(tt, fast, color=HUE["par"][0], lw=0.8)
a.axhline(0, color=LINE, lw=0.4); a.set_xlim(tt[0], tt[-1]); a.set_ylim(-0.35, 1.08)
a.text(0.27, 0.84, "$\\Phi_{\\mathrm{fast}}$", color=HUE["par"][0], fontsize=5.6, transform=a.transAxes)
a.text(0.66, 0.42, "$\\Phi_{\\mathrm{slow}}$", color=HUE["np"][0], fontsize=5.6, transform=a.transAxes)
arrow((29, 58.3), (33, 58.3))

# 3 parametric stage
card(2, 25.5, 27, 18.0, "par", "3", "Parametric stage",
     "joint overlap GLS of\nwhitened beat gains,\nEB shrinkage across channels\n→ $\\hat u_{K2}$ (fast + slow)")
arrow((15.5, 50.6), (15.5, 43.5))

# gate (bounds come from the calibration lane)
diamond(40.5, 34.5, 14.5, 12.5, "$\\varrho_g>0.25$")
ax.text(40.5, 26.2, "slow-gain gate", fontsize=5.1, color=HUE["gate"][0], ha="center", style="italic")
arrow((29, 34.5), (33.25, 34.5))
arrow((40.5, 50.6), (40.5, 40.75), color=HUE["cal"][0], ls=(0, (2.2, 1.6)), lw=0.7)
ax.text(41.6, 45.2, "bounds", fontsize=5.0, color=HUE["cal"][0], style="italic", va="center")

# 4a / 4b branches
card(53, 36.0, 45, 10.8, "par", "4a", "Parametric slow branch", "beatwise slow gains; derivative latency term\nadded only where $\\varrho_\\delta>0.5$")
card(53, 22.6, 45, 10.8, "np", "4b", "Nonparametric slow branch", "slow artifact = local median of ±60 beats;\nkeep only the >5.5 Hz part of $\\hat u_{K2}$")
path([(47.75, 34.5), (49.5, 34.5), (49.5, 41.4), (53, 41.4)], color=HUE["par"][0])
path([(49.5, 34.5), (49.5, 28.0), (53, 28.0)], color=HUE["np"][0])
ax.text(50.3, 43.0, "yes", fontsize=5.1, color=HUE["par"][0], style="italic")
ax.text(50.3, 25.4, "no", fontsize=5.1, color=HUE["np"][0], style="italic")

# merge -> 5 LRC (right) -> 6 output (left)
path([(98, 41.4), (99.4, 41.4), (99.4, 17.5), (98, 17.5)])
ax.plot([98, 99.4], [28.0, 28.0], color=LINE, lw=0.9, zorder=1)
card(40, 1.5, 58, 18.5, "np", "5", "Two-band local residual correction",
     "median residual of the ±60\nneighbouring beats (current one\nexcluded), per-sample positive-\npart shrinkage, slow + core bands", body_x=66.5)
a = inset(41.5, 2.6, 23, 11.8)
for k in range(9):
    jit = rng.normal(0, 0.006); amp = 1 + rng.normal(0, 0.15)
    r = 0.12 * np.sin(2 * np.pi * (tt + jit) * 6) * np.exp(-((tt - 0.05) / 0.08) ** 2) * amp + rng.normal(0, 0.02, tt.size)
    a.plot(tt, r, color=LINE, lw=0.3, alpha=0.75)
a.plot(tt, 0.12 * np.sin(2 * np.pi * tt * 6) * np.exp(-((tt - 0.05) / 0.08) ** 2), color=HUE["np"][0], lw=1.2)
a.set_xlim(tt[0], tt[-1]); a.text(0.99, 0.97, "median", color=HUE["np"][0], fontsize=5.1, transform=a.transAxes, ha="right", va="top")
card(2, 1.5, 34, 18.5, "out", "6", "Output", "subtract the estimate and\nrestore the channel means", body_dy=12.2)
trace(inset(3.4, 9.4, 31, 3.6), False)
arrow((40, 10.75), (36, 10.75))

# B: gate usage (direct labels; line style = mismatch condition)
ax2 = fig.add_axes([AW + 0.075, 0.15, 1 - AW - 0.095, 0.72])
xs = np.arange(3)
for j, cond in enumerate(("none", "tl20")):
    sp = [np.mean([int(r["slow_param"]) for r in sel(cond, R, 0, "low") + sel(cond, R, 1, "low")]) for R in (0.5, 1, 2)]
    gt = [np.mean([int(r["gate"]) for r in sel(cond, R, 0, "low") + sel(cond, R, 1, "low")]) for R in (0.5, 1, 2)]
    ls = "-" if j == 0 else (0, (3, 1.6))
    for vals, kind, mk in ((sp, "par", "o"), (gt, "gate", "s")):
        ax2.plot(xs, vals, marker=mk, ms=4, lw=1.4, color=HUE[kind][0], ls=ls, mec="white", mew=0.6, zorder=3)
ax2.text(-0.1, 0.97, "slow-gain\ngate open", color=HUE["par"][0], fontsize=5.8, ha="left", va="top", weight="bold")
ax2.text(2.1, 0.20, "latency term\nadded", color=HUE["gate"][0], fontsize=5.8, ha="right", va="center", weight="bold")
ax2.set_xticks(xs, ["0.5", "1", "2"]); ax2.set_xlabel("artifact-to-background ratio $R$", fontsize=7)
ax2.set_ylabel("fraction of infant–condition pairs", fontsize=7); ax2.set_ylim(-0.03, 1.05); ax2.set_xlim(-0.15, 2.15)
ax2.legend(handles=[Line2D([], [], color=MUTE, lw=1.2, ls="-"), Line2D([], [], color=MUTE, lw=1.2, ls=(0, (3, 1.6)))],
           labels=["no mismatch", "20 ms latency jitter"], fontsize=5.8, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
           handlelength=2.2, columnspacing=1.0)
ax2.text(-0.30, 1.13, "B", transform=ax2.transAxes, fontsize=10, weight="bold", va="top")
save(fig, "fig1_pipeline")

# ---------- Fig 2: development ER vs R ----------
meths = ("IGSC", "AAS", "ST-EBMF", "ARLS", "ICA", "OBS-Ov", "BB")
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.7))
for ax, band, ttl in zip(axs, ("low", "high"), ("Slow band 0.5–4 Hz", "Core band 8–40 Hz")):
    for i, m in enumerate(meths):
        med, lo, hi = zip(*[boot([r[m] for r in sel("none", R, 0, band)]) for R in (0.5, 1, 2)])
        x = np.arange(3) + (i - 3) * 0.07
        ax.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], color=COL[m], marker=MRK[m], ms=5 if m != "IGSC" else 6,
                    lw=2 if m == "IGSC" else 1.2, capsize=0, elinewidth=0.8, label=m, mec="white", mew=0.6, zorder=5 if m == "IGSC" else 3)
    ax.axhline(0, color="#999999", lw=0.8, zorder=1); ax.set_xticks(range(3), ["0.5", "1", "2"]); ax.set_xlabel("$R$")
    ax.set_title(ttl, fontsize=8.5, loc="left", color=TXT); ax.set_ylabel("ER (dB), median [95% CI]")
axs[1].legend(fontsize=6.5, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
save(fig, "fig2_dev_er")

# ---------- Fig 3: IGSC − AAS heatmap over mismatch grid ----------
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.4), sharey=True)
cols = [(R, rho) for R in (0.5, 1, 2) for rho in (0, 1)]
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#c4521a", "#f6c7ad", "#f2f2f2", "#a9c9f0", "#1f5fb0"])
for ax, band, ttl in zip(axs, ("low", "high"), ("Slow band: IGSC − AAS (dB)", "Core band: IGSC − AAS (dB)")):
    M = np.zeros((len(CONDS), len(cols))); sig = np.zeros_like(M, bool)
    for i, c in enumerate(CONDS):
        for j, (R, rho) in enumerate(cols):
            t = boot([r["IGSC"] - r["AAS"] for r in sel(c, R, rho, band)]); M[i, j] = t[0]; sig[i, j] = t[1] > 0 or t[2] < 0
    im = ax.imshow(M, cmap=cmap, vmin=-8, vmax=8, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.1f}" + ("" if sig[i, j] else "ᵗ"), ha="center", va="center", fontsize=5.8, color=TXT)
    ax.set_xticks(range(len(cols)), [f"{R:g}/{rho}" for R, rho in cols], fontsize=6.5); ax.set_xlabel("$R$ / core–tail coupling $\\rho$")
    ax.set_yticks(range(len(CONDS)), CONDS); ax.grid(False); ax.set_title(ttl, fontsize=8.5, loc="left")
    for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label("median paired difference (dB)"); cb.outline.set_visible(False)
fig.text(0.01, -0.02, "ᵗ 95% infant-bootstrap interval includes 0 (tie); all other cells favour IGSC.", fontsize=6.5, color=TXT2)
save(fig, "fig3_mismatch_heatmap")

# ---------- Fig 4: native artifact ----------
def native_counts(rows, m, band):
    det = [r for r in rows if float(r[f"{band}_raw_plock"]) > float(r[f"{band}_raw_null_p95"])]
    cl = [r for r in rows if r not in det]
    f = lambda r: float(r[f"{band}_{m}_plock"]) > float(r[f"{band}_{m}_null_p95"])
    return sum(map(f, det)), len(det), sum(map(f, cl)), len(cl), np.median([float(r[f"{band}_{m}_change_pct"]) for r in rows])
N0 = {r["sid"]: r for r in load("native_scores.csv")}; NB = {r["sid"]: r for r in load("baselines2_native_scores.csv")}
dev = []
for r in load("final31_native_scores.csv"):
    r = dict(r); r.update({k: v for k, v in N0[r["sid"]].items() if k != "sid"}); r.update({k: v for k, v in NB[r["sid"]].items() if k != "sid"}); dev.append(r)
for r in dev:
    for b in ("low", "high"): r[f"{b}_raw_change_pct"] = 0
H = [r for r in load("v31holdout_native_scores.csv") if not r["skipped"]]
X = [r for r in load("v31external_native_scores.csv") if r["set"] == "siena" and not r["skipped"]]
sets = [("Dev\n(n=70)", dev, {"IGSC": "v3", "AAS": "aas", "ST-EBMF": "st", "ARLS": "arls"}),
        ("H1\n(n=7)", [r for r in H if r["set"] == "H1"], None), ("H2a\n(n=69)", [r for r in H if r["set"] == "H2a"], None),
        ("H2b\n(n=70)", [r for r in H if r["set"] == "H2b"], None), ("Siena\n(n=14)", X, None)]
std = {"IGSC": "v3", "AAS": "aas", "ST-EBMF": "st", "ARLS": "arls"}
fig, axs = plt.subplots(2, 2, figsize=(7.16, 4.6))
nm = list(std)
for col, band, ttl in ((0, "low", "Slow band"), (1, "high", "Core band")):
    for i, (lab, rows, mp) in enumerate(sets):
        mp = mp or std
        for j, m in enumerate(nm):
            s, n, intro, ncl, ch = native_counts(rows, mp[m], band)
            x = i + (j - 1.5) * 0.19
            axs[0, col].bar(x, s / n if n else 0, 0.17, color=COL[m], label=m if i == 0 else None, edgecolor="white", lw=0.5)
            axs[0, col].text(x, (s / n if n else 0) + 0.02, f"{s}", ha="center", fontsize=5, color=TXT2)
            axs[1, col].bar(x, ch, 0.17, color=COL[m], edgecolor="white", lw=0.5)
        axs[0, col].text(i, 1.08, f"det. {n}", ha="center", fontsize=5.5, color=TXT2)
    for a in axs[:, col]: a.set_xticks(range(len(sets)), [s[0] for s in sets], fontsize=6.5)
    axs[0, col].set_ylim(0, 1.15); axs[0, col].set_title(f"{ttl}: still detectable after cleaning", fontsize=8, loc="left")
    axs[1, col].set_title(f"{ttl}: RMS change of the recording (%)", fontsize=8, loc="left")
axs[0, 0].set_ylabel("fraction of raw-detectable\nrecordings"); axs[1, 0].set_ylabel("median change (%)")
axs[0, 1].legend(fontsize=6.5, ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.28))
fig.tight_layout(); save(fig, "fig4_native")

# ---------- Fig 5: generalisation (wins / ties / losses vs AAS) ----------
# counts copied from v31dev_tables.md, v31holdout_tables.md and v31external_tables.md (cells whose 95% CI excludes 0)
W = [("Development (Helsinki, 66 scenarios)", (47, 19, 0), (66, 0, 0)), ("H1 unseen infants (24)", (11, 13, 0), (24, 0, 0)),
     ("H2a later window (24)", (16, 8, 0), (24, 0, 0)), ("H2b later window (24)", (16, 7, 1), (24, 0, 0)),
     ("Cork, external neonatal (24)", (16, 5, 3), (24, 0, 0)), ("Siena, external adult (24)", (8, 7, 9), (24, 0, 0))]
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
for ax, idx, ttl in zip(axs, (1, 2), ("Slow band", "Core band")):
    for i, row in enumerate(W):
        w, t, l = row[idx]; n = w + t + l
        ax.barh(i, w / n, color=COL["IGSC"], edgecolor="white", lw=1, label="IGSC better" if i == 0 else None)
        ax.barh(i, t / n, left=w / n, color="#cfcfcf", edgecolor="white", lw=1, label="tie" if i == 0 else None)
        ax.barh(i, l / n, left=(w + t) / n, color=COL["AAS"], edgecolor="white", lw=1, label="AAS better" if i == 0 else None)
        ax.text(1.01, i, f"{w}/{t}/{l}", va="center", fontsize=6, color=TXT2)
    ax.set_yticks(range(len(W)), [r[0] for r in W]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False)
    ax.set_title(f"{ttl}: IGSC vs AAS, fraction of scenarios", fontsize=8, loc="left"); ax.set_xticks([0, .5, 1])
axs[0].legend(fontsize=6.5, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.42))
fig.tight_layout(); save(fig, "fig5_generalisation")

# ---------- Fig 6: seizure detection ----------
def seizure_rows():
    """Parse seizure table; prefer the centred (v3.1) rerun where 'v3' is IGSC."""
    f = SUP / "seizure_v31_out" / "seizure_tables.md"
    f = f if f.exists() else SUP / "seizure_tables.md"
    name = {"raw": "raw", "aas": "AAS", "arls": "ARLS", "ica": "ICA", "st": "ST-EBMF", "v3": "IGSC"}
    auc, dlt = {"native": {}, "augmented": {}}, {"native": {}, "augmented": {}}
    for ln in f.read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in ln.strip("|").split("|")]
        if len(c) < 8 or c[0] not in auc or c[1] not in name: continue
        m = name[c[1]]; num = lambda t: [float(v) for v in t.replace("[", " ").replace("]", " ").replace(",", " ").split()]
        auc[c[0]][m] = tuple(num(c[2])); dlt[c[0]][m] = tuple(num(c[7]))
    print("seizure table:", f)
    return auc, dlt
auc, dlt = seizure_rows()
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
order = ["raw", "ICA", "ARLS", "ST-EBMF", "AAS"]
for ax, sc in zip(axs, ("native", "augmented")):
    for i, m in enumerate(order):
        d, lo, hi = dlt[sc][m]; c = "#999999" if m == "raw" else COL[m]
        ax.errorbar(-d, i, xerr=[[hi * -1 - (-d) if False else (-d) - (-hi)], [(-lo) - (-d)]], fmt=MRK.get(m, "o"), color=c, ms=6, mec="white", mew=0.6, elinewidth=1)
    ax.axvline(0, color="#999999", lw=0.8); ax.set_yticks(range(len(order)), [f"vs {m}" for m in order])
    ax.set_title(f"{sc} recordings: AUC(IGSC) − AUC(comparator)", fontsize=8, loc="left"); ax.set_xlabel("ΔAUC, 95% infant bootstrap")
    ax.text(0.99, 0.02, f"IGSC AUC {auc[sc]['IGSC'][0]:.3f}", transform=ax.transAxes, ha="right", fontsize=6.5, color=TXT2)
save(fig, "fig6_seizure")
print("figures written to", OUT)
