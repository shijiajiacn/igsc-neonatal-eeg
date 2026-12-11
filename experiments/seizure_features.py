"""Downstream task: neonatal seizure detection on full Helsinki recordings (70 study infants).

Each recording (F3,F4,C3,C4 + ECG, from fetch_full.py) is cut into consecutive 180 s blocks
(the validated excerpt length; a trailing block < 180 s is dropped). Every block is cleaned
independently by each method (prefix-calibrated methods use the block's first 30 s):
  raw, aas, arls, ica, st (release ST-EBMF), v3 (final estimator).
Two scenarios:
  native    : the recording as acquired;
  augmented : + synthetic cardiac artifact (combo mismatch, shuffled core-tail, R = 1 relative to
              the infant's median per-lead 0.5-4 Hz RMS over all blocks; amplitudes do not follow
              seizure-related EEG power).
Features (8 s epochs, 4 s step, 0.5-30 Hz) are saved per infant; labels = expert consensus
(>= 2 of 3 annotators) covering >= 50% of the epoch."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import signal, stats
import run_supplement as rs
from comparators import ecg_anchors, ensemble
from baselines2 import arls, ica_ecg
from st_ebmf import st_ebmf
from run_final3 import estimators as v3est

FULL = Path(os.environ.get("IGSC_HELSINKI_FULL", rs.DATA / "helsinki_full")); OUT = FULL / "features"; OUT.mkdir(parents=True, exist_ok=True)
FS = 256; BLK = 180 * FS; EP = 8 * FS; STEP = 4 * FS
BP = signal.butter(4, [0.5, 30], fs=FS, btype="bandpass", output="sos")
ANN = os.environ["CGCS_EDFS"]
CONS = sum(np.nan_to_num(np.genfromtxt(f"{ANN}/annotations_2017_{t}.csv", delimiter=",", skip_header=1, filling_values=np.nan)) for t in "ABC") >= 2
METHODS = ("raw", "aas", "arls", "ica", "st", "v3")
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30)]


def features(z):
    """z: (n, C) 0.5-30 Hz filtered block -> (n_epochs, n_feat)."""
    starts = np.arange(0, len(z) - EP + 1, STEP); f, P = signal.welch(np.stack([z[s:s + EP] for s in starts]), FS, nperseg=2 * FS, axis=1)
    out = []
    for j, s in enumerate(starts):
        e = z[s:s + EP]; d1 = np.diff(e, axis=0); d2 = np.diff(d1, axis=0)
        var = e.var(0) + 1e-12; mob = np.sqrt(d1.var(0) / var); comp = np.sqrt(d2.var(0) / (d1.var(0) + 1e-12)) / (mob + 1e-12)
        Pj = P[j]; tot = Pj[(f >= .5) & (f <= 30)].sum(0) + 1e-12
        bp_ = np.array([Pj[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS])
        cum = np.cumsum(Pj[(f >= .5) & (f <= 30)], 0) / tot; fr = f[(f >= .5) & (f <= 30)]
        sef = fr[np.argmax(cum >= .9, axis=0)]
        pn = Pj[(f >= .5) & (f <= 30)] / tot; sent = -(pn * np.log(pn + 1e-12)).sum(0) / np.log(len(fr))
        ec = e - e.mean(0); ac = np.array([np.correlate(ec[:, c], ec[:, c], "full")[EP - 1:] for c in range(e.shape[1])]).T / (var * EP)
        rhy = ac[int(.25 * FS):2 * FS].max(0)
        ll = np.abs(d1).mean(0); nle = (e[1:-1] ** 2 - e[:-2] * e[2:]).mean(0); zc = (np.diff(np.sign(ec), axis=0) != 0).mean(0)
        per = np.vstack([np.log(var), np.log(ll + 1e-12), mob, comp, stats.skew(e, 0), stats.kurtosis(e, 0), np.log(bp_ + 1e-12),
                         bp_ / tot, sef, sent, rhy, np.sign(nle) * np.log1p(np.abs(nle)), zc])   # (17, C)
        out.append(np.r_[per.ravel(), per.max(1), per.mean(1)])
    return np.array(out), starts


def augment_unit(sid, b, x, p):
    """Unit (R = 1 before infant-level rescaling) combo-mismatch pulse train for block b."""
    fake = 1000 * sid + b
    rng = np.random.default_rng(rs.SEED + fake); sp = np.clip(rng.normal(1, .15, 4), .5, 1.5); t = p / FS
    h = (1 + .45 * np.cos(2 * np.pi * .3 * t + .5)) * rng.lognormal(-.5 * .15 ** 2, .15, len(t)) * (1 + .3 * np.sin(2 * np.pi * t / 420 + .7))
    s = rs.tails_for(fake, h, p)[0]
    V = rs.render_pulse(x, p, h, s, sp, rs.mismatch_params("combo", fake, p))
    return V / np.sqrt(np.mean(rs.bp(x, .5, 4)[rs.sl] ** 2, 0))[None, :]   # unit slow RMS per lead


def clean_all(y, ecg, p):
    k = dict(raw=y, aas=ensemble(y, FS, p, neighbors=False), arls=arls(y, ecg), ica=ica_ecg(y, p), st=st_ebmf(y, p))
    k["v3"] = v3est(y, p)[0]["v3"]; return k


def run(sid):
    path = OUT / (f"feat{sid}.npz" if "MAXB" not in os.environ else f"check{sid}.npz")
    if path.exists(): return sid, "exists"
    X = np.load(FULL / f"eeg{sid}_full.npz")["X"].astype(float); x_all, ecg_all = X[:, :4], X[:, 4]
    nb = min(len(X) // BLK, int(os.environ.get("MAXB", 10 ** 6))); lab = CONS[:, sid - 1]
    target = np.median([np.sqrt(np.mean(rs.bp(x_all[b * BLK:(b + 1) * BLK], .5, 4)[rs.sl] ** 2, 0)) for b in range(nb)], axis=0)
    res = {f"{sc}_{m}": [] for sc in ("native", "augmented") for m in METHODS}; labels, times = [], []
    for b in range(nb):
        x = x_all[b * BLK:(b + 1) * BLK]; ecg = ecg_all[b * BLK:(b + 1) * BLK]; p = ecg_anchors(ecg, FS)
        if len(p) < 60:  # unusable ECG in this block: skip it for all methods
            continue
        ov = augment_unit(sid, b, x, p) * target[None, :]
        for sc, y in (("native", x), ("augmented", x + ov)):
            for m, z in clean_all(y, ecg, p).items():
                F, starts = features(signal.sosfiltfilt(BP, z, axis=0)); res[f"{sc}_{m}"].append(F)
        sec0 = b * 180 + starts / FS
        labels.append(np.array([lab[int(s):int(s) + 8].mean() >= .5 if int(s) + 8 <= len(lab) else False for s in sec0])); times.append(sec0)
    np.savez_compressed(path, labels=np.concatenate(labels), times=np.concatenate(times), **{k: np.vstack(v) for k, v in res.items()})
    return sid, f"blocks {len(labels)}/{nb} epochs {sum(map(len, labels))} seizure {int(np.concatenate(labels).sum())}"


if __name__ == "__main__":
    if "--check" in sys.argv:
        import time; t0 = time.time(); print(run(int(sys.argv[2]))); print(round(time.time() - t0), "s"); sys.exit()
    ids = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    ids = [i for i in ids if (FULL / f"eeg{i}_full.npz").exists()]
    with ProcessPoolExecutor(int(os.environ.get("NW", 10))) as ex:
        for sid, msg in ex.map(run, ids): print(sid, msg, flush=True)
