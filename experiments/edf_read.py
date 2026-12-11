"""Minimal EDF reader (header + physical scaling); reads only requested channels."""
import numpy as np


def header(path):
    with open(path, "rb") as f:
        h0 = f.read(256); ns = int(h0[252:256]); h = h0 + f.read(256 * ns)
    o = 256; d = {}
    for k, w in [("label", 16), ("transducer", 80), ("dimension", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("spr", 8), ("reserved", 32)]:
        d[k] = [h[o + j * w:o + (j + 1) * w].decode("latin-1").strip() for j in range(ns)]; o += w * ns
    d.update(header_bytes=int(h[184:192]), n_records=int(h[236:244]), record_seconds=float(h[244:252]))
    d["spr"] = [int(s) for s in d["spr"]]; d["fs"] = [s / d["record_seconds"] for s in d["spr"]]
    return d


def read(path, idx, t0=None, t1=None):
    """Return (samples x len(idx)) physical values; all requested channels must share fs."""
    d = header(path); spr = np.array(d["spr"]); rs = int(spr.sum()); off = np.r_[0, np.cumsum(spr)]
    fs = d["fs"][idx[0]]; rec = d["record_seconds"]
    r0 = 0 if t0 is None else int(t0 // rec); r1 = d["n_records"] if t1 is None else min(d["n_records"], int(np.ceil(t1 / rec)))
    if d["n_records"] < 0: raise ValueError("unknown record count")
    with open(path, "rb") as f:
        f.seek(d["header_bytes"] + r0 * rs * 2); raw = np.frombuffer(f.read((r1 - r0) * rs * 2), dtype="<i2").reshape(r1 - r0, rs)
    cols = []
    for i in idx:
        x = raw[:, off[i]:off[i + 1]].astype(float).reshape(-1)
        cols.append((x - float(d["dmin"][i])) * (float(d["pmax"][i]) - float(d["pmin"][i])) / (float(d["dmax"][i]) - float(d["dmin"][i])) + float(d["pmin"][i]))
    X = np.column_stack(cols); s = 0 if t0 is None else int(round((t0 - r0 * rec) * fs))
    return X[s:] if t1 is None else X[s:s + int(round((t1 - (t0 or 0)) * fs))], fs
