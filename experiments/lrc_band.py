"""LRC generalised to any band (default: >5.5 Hz complement of the slow-band LRC).
Same window, median, edge baseline removal and per-lead James-Stein shrinkage as lrc.py."""
import numpy as np
from scipy import signal
import lrc as _l

HP = signal.butter(4, 5.5, fs=_l.FS, btype="highpass", output="sos")


def lrc_band(r, p, sos=HP, half=30, min_beats=10, causal=False):
    old = _l._SOS
    try:
        _l._SOS = sos
        return _l.local_residual_correction(r, p, causal=causal, half=half, min_beats=min_beats)
    finally:
        _l._SOS = old


def lrc_full(r, p, **k):
    """Slow-band LRC followed by fast-band LRC."""
    return lrc_band(_l.local_residual_correction(r, p, **k), p)
