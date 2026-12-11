"""External validation (protocol: EXTERNAL_PROTOCOL.md, frozen before execution).
cork:  semi-sim only; beat times and ECG borrowed from Helsinki (1800-1980 s window).
siena: adult, native EKG; semi-sim + native locked power."""
import glob
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import signal
import run_supplement as rs
import run_holdout as rh
import edf_read

CORK = Path(rs.os.environ.get("IGSC_CORK", rs.DATA / "cork")); SIENA = Path(rs.os.environ.get("IGSC_SIENA", rs.DATA / "siena"))
CH = ("F3", "F4", "C3", "C4")


def cork_ids():
    return sorted({Path(p).stem.split("_")[0] for p in glob.glob(str(CORK / "edf" / "EDF_format" / "*_epoch1.edf"))})


def cork_inputs(k, bid):
    path = CORK / "edf" / "EDF_format" / f"{bid}_epoch1.edf"; d = edf_read.header(path)
    idx = [d["label"].index(c) for c in CH]; X, fs = edf_read.read(path, idx, 600, 780)
    if fs == 200: X = signal.resample_poly(X, 32, 25, axis=0)
    elif fs != 256: raise ValueError(f"fs {fs}")
    study = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"]); hid = study[k % 70]
    _, ecg, p, h = rh.inputs(hid, 1800)
    return X[:180 * rs.fs], ecg, p, h, hid


def _clock(s):
    a = [int(v) for v in re.findall(r"\d+", s)][:3]; return a[0] * 3600 + a[1] * 60 + a[2]


def siena_seizures(subj, fname):
    """Seizure intervals (s from file start) for one EDF file."""
    lines = (SIENA / subj / f"Seizures-list-{subj}.txt").read_text(encoding="latin-1").splitlines(); out = []; cur = False; reg = None; st = None
    for ln in lines:
        l = ln.lower()
        if "file name" in l: cur = fname.lower() in l
        elif cur and "registration start" in l: reg = _clock(ln.split(":", 1)[1])
        elif cur and "start time" in l and "registration" not in l: st = _clock(ln.split(":", 1)[1])
        elif cur and "end time" in l and "registration" not in l and st is not None:
            en = _clock(ln.split(":", 1)[1]); a, b = (st - reg) % 86400, (en - reg) % 86400; out.append((a, b)); st = None
    return out


def siena_files():
    return sorted(glob.glob(str(SIENA / "PN*" / "*.edf")))


def siena_inputs(path):
    path = Path(path); d = edf_read.header(path); lab = [l.upper() for l in d["label"]]
    ek = [i for i, l in enumerate(lab) if l.startswith("EKG")]
    if not ek:  # unlabeled EKG: use the official channel table in Seizures-list ("Channel n: EKG 1")
        txt = (SIENA / path.parent.name / f"Seizures-list-{path.parent.name}.txt").read_text(encoding="latin-1")
        ek = [int(m) - 1 for m in re.findall(r"Channel\s+(\d+)\s*:\s*EKG\s*1", txt)]
    idx = [lab.index(f"EEG {c}") for c in CH] + [ek[0]]
    dur = d["n_records"] * d["record_seconds"]; sz = siena_seizures(path.parent.name, path.name)
    t0 = 600
    while any(a < t0 + 180 + 30 and b > t0 - 30 for a, b in sz): t0 += 60
    if t0 + 180 > dur: raise ValueError("no seizure-free window")
    X, fs = edf_read.read(path, idx, t0, t0 + 180)
    if fs != 512: raise ValueError(f"fs {fs}")
    X = signal.resample_poly(X, 1, 2, axis=0)[:180 * rs.fs]
    from comparators import ecg_anchors
    from experiments import SEED
    x, ecg = X[:, :4], X[:, 4]; p = ecg_anchors(ecg, rs.fs); sid = int(path.parent.name[2:])
    rng = np.random.default_rng(SEED + sid); rng.normal(1, .15, 4); t = p / rs.fs
    h = (1 + .45 * np.cos(2 * np.pi * .3 * t + .5)) * rng.lognormal(-.5 * .15 ** 2, .15, len(t)) * (1 + .3 * np.sin(2 * np.pi * t / 420 + .7))
    return x, ecg, p, h, sid, t0


def evaluate(set_, sid, x, ecg, p, h, native=True, extra=None):
    """Same scoring as run_holdout.run (semi-sim grid + optional native)."""
    s0, s1 = rs.sl.start, rs.sl.stop
    if np.sum((p >= s0) & (p < s1)) < 60: return dict(set=set_, sid=sid, skipped="fewer than 60 beats", **(extra or {})), []
    sp = rs.static_scale(sid); tails = rs.tails_for(sid, h, p); grid = []
    for cond in rh.CONDS:
        P = rs.mismatch_params(cond, sid, p)
        for rho, s in tails.items():
            unit = rs.render_pulse(x, p, h, s, sp, P)
            for R in rs.RATIOS:
                ov = R * unit; recs, gq = rh.recover(x + ov, ecg, p)
                for band, (lo, hi) in rs.BANDS.items():
                    Pw = rs.energy(ov, lo, hi)
                    grid.append(dict(set=set_, sid=sid, cond=cond, R=R, rho_ct=rho, band=band, slow_param=gq["slow_param"],
                                     **{k: float(10 * np.log10(Pw / max(rs.energy(v - x, lo, hi), 1e-24))) for k, v in recs.items()}))
    nat = dict(set=set_, sid=sid, **(extra or {}))
    if native:
        recs, gq = rh.recover(x, ecg, p); recs["raw"] = x; nat["slow_param"] = gq["slow_param"]
        pw = p[(p >= s0) & (p < s1)] - s0
        lags = np.random.default_rng(424242 + sid).integers(2 * rs.fs, s1 - s0 - 2 * rs.fs, 100)
        for band, (lo, hi) in rs.BANDS.items():
            xb = rs.bp(x, lo, hi)[rs.sl]; ref = np.sqrt(np.mean(xb ** 2))
            for k, v in recs.items():
                z = rs.bp(v, lo, hi)[rs.sl]; null = np.array([rh.locked_power(np.roll(z, int(l), 0), pw)[0] for l in lags])
                nat[f"{band}_{k}_plock"] = rh.locked_power(z, pw)[0]; nat[f"{band}_{k}_null_p95"] = float(np.percentile(null, 95))
                nat[f"{band}_{k}_change_pct"] = float(100 * np.sqrt(np.mean((z - xb) ** 2)) / ref)
    return nat, grid


PARTS = rs.HERE / "external_parts"


def job(j):
    import pickle
    PARTS.mkdir(exist_ok=True); f = PARTS / ("_".join(str(Path(str(v)).stem) for v in j) + ".pkl")
    if f.exists(): return pickle.load(open(f, "rb"))
    r = _job(j)
    if "skipped" not in r[0] or "fewer" in r[0].get("skipped", ""): pickle.dump(r, open(f, "wb"))
    return r


def _job(j):
    try:
        if j[0] == "cork":
            k, bid = j[1], j[2]; x, ecg, p, h, hid = cork_inputs(k, bid)
            return evaluate("cork", hid, x, ecg, p, h, native=False, extra=dict(baby=bid))
        x, ecg, p, h, sid, t0 = siena_inputs(j[1]); return evaluate("siena", sid, x, ecg, p, h, native=True, extra=dict(t0=t0))
    except Exception as e:
        return dict(set=j[0], sid=-1, skipped=repr(e), item=str(j[-1])), []


def summarize_inputs():
    for k, b in enumerate(cork_ids()[:2]): x, ecg, p, h, hid = cork_inputs(k, b); print(b, x.shape, np.std(x, 0).round(1), len(p), hid)
    for f in siena_files():
        try: x, ecg, p, h, sid, t0 = siena_inputs(f); print(Path(f).name, "t0", t0, x.shape, np.std(x, 0).round(1), "beats", len(p), "HR", round(len(p) / 3, 1), "/min")
        except Exception as e: print(Path(f).name, "ERR", e)


if __name__ == "__main__":
    if "--check" in sys.argv: summarize_inputs(); sys.exit()
    jobs = [("cork", k, b) for k, b in enumerate(cork_ids())] + [("siena", f) for f in siena_files()]
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(job, jobs))
    rs.write(rs.HERE / "external_grid_scores.csv", [r for _, g in res for r in g])
    nat = [n for n, _ in res]; keys = sorted({k for n in nat for k in n}, key=lambda k: (k not in ("set", "sid", "baby", "t0", "skipped", "slow_param", "item"), k))
    rs.write(rs.HERE / "external_native_scores.csv", [{k: n.get(k, "") for k in keys} for n in nat])
    print("done; skipped:", [(n["set"], n.get("item", n["sid"]), n["skipped"]) for n in nat if "skipped" in n])
