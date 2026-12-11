"""Seizure detection with each cleaning method's output (seizure_features.py).

Detector (fixed a priori): HistGradientBoosting (300 iterations, lr 0.05, balanced class
weights, seed 0) on 114 epoch features; probabilities smoothed per infant over 3 epochs (16 s).
Protocol: grouped 5-fold cross-validation over infants (folds fixed by seed 0, identical for
every method), so every infant gets out-of-fold predictions; one detector per method and scenario.
Metrics on pooled out-of-fold epochs: AUC, AUPRC, sensitivity at 95% specificity (threshold from
the training folds). 95% intervals and paired method differences: infant-level bootstrap
(10 000 resamples, seed 570181). Also reported on the 35 frozen test infants only."""
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
import run_supplement as rs

FEAT = Path(rs.os.environ.get("IGSC_HELSINKI_FULL", rs.DATA / "helsinki_full")) / "features"
METHODS = ("raw", "aas", "arls", "ica", "st", "v3"); SCEN = ("native", "augmented")


def load():
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    D = {i: np.load(FEAT / f"feat{i}.npz") for i in ids if (FEAT / f"feat{i}.npz").exists()}
    return D


def oof(D, key, folds):
    ids = sorted(D); g = np.concatenate([np.full(len(D[i]["labels"]), i) for i in ids])
    X = np.vstack([D[i][key] for i in ids]); y = np.concatenate([D[i]["labels"] for i in ids]).astype(int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    prob = np.zeros(len(y)); sens_thr = np.zeros(len(y))
    for tr, te in folds:
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
        pt = clf.predict_proba(X[tr])[:, 1]; thr = np.quantile(pt[y[tr] == 0], .95)
        prob[te] = clf.predict_proba(X[te])[:, 1]; sens_thr[te] = thr
    for i in ids:   # 3-epoch moving average per infant
        m = g == i; prob[m] = np.convolve(prob[m], np.ones(3) / 3, mode="same")
    return y, prob, sens_thr, g


def metrics(y, p, thr, g, sel):
    m = np.isin(g, sel)
    if y[m].min() == y[m].max(): return (np.nan,) * 3
    return roc_auc_score(y[m], p[m]), average_precision_score(y[m], p[m]), float(np.mean(p[m][y[m] == 1] > thr[m][y[m] == 1]))


def main():
    D = load(); ids = np.array(sorted(D)); print("infants", len(ids), "seizure infants", sum(D[i]["labels"].any() for i in ids))
    g = np.concatenate([np.full(len(D[i]["labels"]), i) for i in ids])
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=0).split(g, groups=g)) if "shuffle" in GroupKFold.__init__.__code__.co_varnames else \
        list(GroupKFold(n_splits=5).split(g, groups=np.random.default_rng(0).permutation(ids)[np.searchsorted(ids, g)]))
    R = {}
    for sc in SCEN:
        for m in METHODS:
            R[sc, m] = oof(D, f"{sc}_{m}", folds); print(sc, m, "done", flush=True)
    test = set(rs.read("frozen_model.json")["test"]); rng = np.random.default_rng(570181)
    sz_ids = ids  # bootstrap over all infants (seizure-free infants contribute false positives)
    boots = [rng.choice(sz_ids, len(sz_ids)) for _ in range(2000)]
    md = ["| 场景 | 方法 | AUC | AUPRC | 灵敏度@特异度95% | AUC 测试组 | ΔAUC vs raw [95%] | ΔAUC vs v3 [95%] |", "|---|---|---|---|---|---|---|---|"]
    def bm(sc, m, sel_list):
        y, p, t, gg = R[sc, m]; out = []
        for sel in sel_list:
            idx = np.concatenate([np.flatnonzero(gg == i) for i in sel]); yy = y[idx]
            out.append(roc_auc_score(yy, p[idx]) if 0 < yy.sum() < len(yy) else np.nan)
        return np.array(out)
    for sc in SCEN:
        base_raw = bm(sc, "raw", boots); base_v3 = bm(sc, "v3", boots)
        for m in METHODS:
            y, p, t, gg = R[sc, m]
            a, ap, se = metrics(y, p, t, gg, ids); at = metrics(y, p, t, gg, sorted(test & set(ids)))[0]
            b = bm(sc, m, boots)
            d1 = np.nanpercentile(b - base_raw, [2.5, 97.5]); d2 = np.nanpercentile(b - base_v3, [2.5, 97.5])
            ci = np.nanpercentile(b, [2.5, 97.5])
            md.append(f"| {sc} | {m} | {a:.3f} [{ci[0]:.3f},{ci[1]:.3f}] | {ap:.3f} | {se:.3f} | {at:.3f} | {a - metrics(*R[sc, 'raw'], ids)[0]:+.3f} [{d1[0]:+.3f},{d1[1]:+.3f}] | {a - metrics(*R[sc, 'v3'], ids)[0]:+.3f} [{d2[0]:+.3f},{d2[1]:+.3f}] |")
    txt = "\n".join(md); print(txt); open(rs.HERE / "seizure_tables.md", "w", encoding="utf-8").write(txt + "\n")
    np.savez_compressed(rs.HERE / "seizure_oof.npz", **{f"{sc}_{m}_{k}": v for (sc, m), r in R.items() for k, v in zip(("y", "p", "thr", "g"), r)})


if __name__ == "__main__":
    main()
