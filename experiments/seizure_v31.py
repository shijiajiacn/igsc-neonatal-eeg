"""Downstream seizure detection rerun with the centred estimator v3.1 (IGSC).

  python seizure_v31.py features   -> $IGSC_HELSINKI_FULL/features_v31/feat{sid}.npz (v3.1 only; resumable)
  python seizure_v31.py detect     -> seizure_v31_out/seizure_tables.md, seizure_oof.npz

Everything (blocks, augmentation, features, detector, folds, bootstrap) is identical to
seizure_features.py / seizure_detect.py. In the detection table, 'v3' is v3.1 and 'v3old' is
the earlier uncentred v3, so the existing 'ΔAUC vs v3' column is relative to v3.1.
The original seizure_tables.md / seizure_oof.npz are not touched."""
import sys
import types
from pathlib import Path
import numpy as np
import run_v31  # noqa: F401  installs the centred estimator into run_final3
import run_final3 as f3
import seizure_features as SF

OUT = SF.FULL / "features_v31"; OUT.mkdir(exist_ok=True)
SF.OUT = OUT
SF.METHODS = ("v3",)
SF.clean_all = lambda y, ecg, p: {"v3": f3.estimators(y, p)[0]["v3"]}

if __name__ == "__main__":
    if sys.argv[1] == "features":
        import os
        from concurrent.futures import ProcessPoolExecutor
        ids = sorted(SF.rs.read("frozen_model.json")["train"] + SF.rs.read("frozen_model.json")["test"])
        ids = [i for i in ids if (SF.FULL / f"eeg{i}_full.npz").exists()]
        with ProcessPoolExecutor(int(os.environ.get("NW", 11))) as ex:
            for sid, msg in ex.map(SF.run, ids): print(sid, msg, flush=True)
    else:
        import seizure_detect as SD
        here = SD.rs.HERE / "seizure_v31_out"; here.mkdir(exist_ok=True)
        SD.rs = types.SimpleNamespace(read=SD.rs.read, HERE=here)
        SD.METHODS = ("raw", "aas", "arls", "ica", "st", "v3old", "v3")
        _load = SD.load
        def load():
            D = {}
            for i, d in _load().items():
                n = np.load(OUT / f"feat{i}.npz"); dd = dict(d)
                assert np.array_equal(n["labels"], d["labels"])
                for sc in ("native", "augmented"): dd[f"{sc}_v3old"] = d[f"{sc}_v3"]; dd[f"{sc}_v3"] = n[f"{sc}_v3"]
                D[i] = dd
            return D
        SD.load = load
        SD.main()
