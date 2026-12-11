"""v3.1 = v3 applied to per-channel demeaned input (the mean is added back afterwards).

Motivation (recorded before rerunning): a cardiac artifact has no DC component, so the estimator
should be invariant to a constant per-channel offset. Frozen v3 is not, because its nonparametric
slow branch (local median without detrend, 5.5 Hz lowpass keeps DC) turns the DC level into a
beat-locked step. This was found on Siena (external_tables.md). Nothing else changes.

Stages (each job cached under v31_parts/<stage>/ so the run is resumable):
  dev       run_final3.eval_infant on the 70 study infants (600-780 s) -> final31_{grid,ictal,native}_scores.csv
  holdout   run_holdout.run on H1/H2a/H2b                              -> v31holdout_{grid,native}_scores.csv
  external  run_external._job on Cork/Siena                            -> v31external_{grid,native}_scores.csv
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import run_supplement as rs
import run_final3 as f3

_v3 = f3.estimators


def estimators31(y, p):
    m = y.mean(0, keepdims=True); out, gq = _v3(y - m, p)
    return {k: v + m for k, v in out.items()}, gq


f3.estimators = estimators31          # run_final3.eval_infant and run_holdout.recover look this up at call time
import run_holdout as rh              # noqa: E402
import run_external as rx             # noqa: E402

PARTS = rs.HERE / "v31_parts"


def cached(stage, key, fn, arg):
    d = PARTS / stage; d.mkdir(parents=True, exist_ok=True); f = d / f"{key}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    r = fn(arg); pickle.dump(r, open(f, "wb")); return r


def dev_job(sid): return cached("dev", sid, f3.eval_infant, sid)
def hold_job(j): return cached("holdout", f"{j[0]}_{j[1]}", rh.run, j)
def ext_job(j): return cached("external", "_".join(str(v).replace("\\", "/").split("/")[-1].split(".")[0] for v in j), rx._job, j)


def write_nat(path, nat, first):
    keys = sorted({k for n in nat for k in n}, key=lambda k: (k not in first, k))
    rs.write(path, [{k: n.get(k, "") for k in keys} for n in nat])


if __name__ == "__main__":
    stage = sys.argv[1]; W = 11
    study = sorted(rs.read("frozen_model.json")["train"] + rs.read("frozen_model.json")["test"])
    with ProcessPoolExecutor(W) as ex:
        if stage == "dev":
            res = list(ex.map(dev_job, study))
            rs.write(rs.HERE / "final31_grid_scores.csv", [r for g, _, _ in res for r in g])
            rs.write(rs.HERE / "final31_ictal_scores.csv", [r for _, i, _ in res for r in i])
            rs.write(rs.HERE / "final31_native_scores.csv", [n for _, _, n in res])
        elif stage == "holdout":
            jobs = [("H1", s) for s in rh.H1] + [(w, s) for w in ("H2a", "H2b") for s in study]
            res = list(ex.map(hold_job, jobs))
            rs.write(rs.HERE / "v31holdout_grid_scores.csv", [r for _, g in res for r in g])
            write_nat(rs.HERE / "v31holdout_native_scores.csv", [n for n, _ in res], ("set", "sid", "skipped", "slow_param"))
        elif stage == "external":
            jobs = [("cork", k, b) for k, b in enumerate(rx.cork_ids())] + [("siena", f) for f in rx.siena_files()]
            res = list(ex.map(ext_job, jobs))
            rs.write(rs.HERE / "v31external_grid_scores.csv", [r for _, g in res for r in g])
            write_nat(rs.HERE / "v31external_native_scores.csv", [n for n, _ in res], ("set", "sid", "baby", "t0", "skipped", "slow_param", "item"))
    print(stage, "done", flush=True)
