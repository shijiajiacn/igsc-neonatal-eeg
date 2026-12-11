"""Download Helsinki neonatal EEG EDFs (Zenodo 2547147) one at a time, keep F3/F4/C3/C4 + ECG
as compressed float32 npz (uV), verify MD5 against Zenodo metadata, discard the EDF bytes."""
import hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import os
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("IGSC_HELSINKI_FULL", HERE.parent / "data" / "helsinki_full")); OUT.mkdir(parents=True, exist_ok=True)
files = [f for f in json.load(open(HERE / "record.json"))["files"] if f["key"].endswith(".edf")]

def decode_header(h):
    ns = int(h[252:256]); o = 256; d = {}
    for k, w in [("label", 16), ("transducer", 80), ("dimension", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("spr", 8), ("reserved", 32)]:
        d[k] = [h[o + j * w:o + (j + 1) * w].decode("ascii").strip() for j in range(ns)]; o += w * ns
    d.update(header_bytes=int(h[184:192]), n_records=int(h[236:244]), record_seconds=float(h[244:252])); return d

def fetch(f):
    sid = int(f["key"][3:-4]); path = OUT / f"eeg{sid}_full.npz"
    if path.exists(): return sid, "exists"
    for attempt in range(4):
        try:
            req = urllib.request.Request(f["links"]["self"], headers={"User-Agent": "NeonatalEEGReproducibility/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
            break
        except Exception as e:
            if attempt == 3: return sid, f"FAILED {e}"
            time.sleep(20 * (attempt + 1))
    md5 = hashlib.md5(data).hexdigest(); ok = f.get("checksum", "").endswith(md5)
    d = decode_header(data[:int(data[184:192])]); spr = np.array([int(s) for s in d["spr"]]); rs = int(spr.sum())
    dig = np.frombuffer(data[d["header_bytes"]:d["header_bytes"] + d["n_records"] * rs * 2], dtype="<i2").reshape(d["n_records"], rs)
    idx = []
    for el in ["F3", "F4", "C3", "C4"]:
        m = [i for i, l in enumerate(d["label"]) if l.split()[0].upper() == "EEG" and l.split()[1].split("-")[0].upper() == el]
        if len(m) != 1: return sid, f"channel {el} missing"
        idx.append(m[0])
    ecg = [i for i, l in enumerate(d["label"]) if l.upper().startswith("ECG")]
    if len(ecg) != 1: return sid, "ECG missing"
    idx += ecg; off = np.r_[0, np.cumsum(spr)]; cols = []
    for i in idx:
        if spr[i] / d["record_seconds"] != 256: return sid, "fs mismatch"
        x = dig[:, off[i]:off[i + 1]].astype(float).reshape(-1)
        cols.append((x - float(d["dmin"][i])) * (float(d["pmax"][i]) - float(d["pmin"][i])) / (float(d["dmax"][i]) - float(d["dmin"][i])) + float(d["pmin"][i]))
    np.savez_compressed(path, X=np.column_stack(cols).astype(np.float32), fs=np.array(256.), ch_names=np.array([d["label"][i] for i in idx]),
                        md5=np.array(md5), md5_ok=np.array(ok))
    return sid, f"ok md5_ok={ok} {len(cols[0]) / 256 / 60:.1f} min"

if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        for sid, msg in ex.map(fetch, files): print(sid, msg, flush=True)
