import numpy as np
from scipy import signal as sps

def bandpass(x, fs, lo, hi, order=4):
    sos = sps.butter(order, [2*lo/fs, 2*hi/fs], btype='band', output='sos')
    return sps.sosfiltfilt(sos, x, axis=0)

def moving_mean(x, w):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(x.astype(np.float64), int(w), axis=0, mode='nearest')

def hf_beat_energy(Xe, fs, band=(8.0, 40.0)):
    xb = bandpass(Xe, fs, *band)
    d = np.abs(np.diff(xb, axis=0))
    if d.ndim == 1:
        d = d[:, None]
    e = moving_mean(np.concatenate([d, np.zeros((1, d.shape[1]))]), int(0.08*fs))[:Xe.shape[0]]
    return e.mean(1)

def beat_track_matchedfilter(Xe, fs, fband=(0.9, 3.5), iters=4):
    """Robust self-referenced beat tracking (radar constrained-PLL analogue):
    multi-hypothesis rate search (PSD + autocorrelation peaks), grid+phase,
    matched-filter likelihood selection, iterative local refinement, gap fill."""
    e = hf_beat_energy(Xe if Xe.ndim == 2 else Xe[:, None], fs)
    n = len(e)
    es = moving_mean(e - np.median(e), int(0.08*fs))
    cands = []
    step = int(30*fs)
    psd_est, ac_est = [], []
    for s0 in range(0, max(n-step, 1), step):
        seg = e[s0:s0+step]
        f, P = sps.welch(seg-seg.mean(), fs=fs, nperseg=min(len(seg), 1024))
        m = (f >= fband[0]) & (f <= fband[1])
        if m.sum():
            psd_est.append(f[m][np.argmax(P[m])])
        ac = sps.correlate(seg-seg.mean(), seg-seg.mean(), mode='full', method='fft')[len(seg)-1:]
        ac /= ac[0]+1e-12
        lo, hi = int(fs/fband[1]), int(fs/fband[0])
        if hi > lo+2:
            lags = np.arange(lo, hi)
            ac_est.append(lags[np.argmax(ac[lo:hi])]/fs)
    if psd_est: cands.append(float(np.median(psd_est)))
    if ac_est: cands.append(1/float(np.median(ac_est)))
    extra=[]
    for c in cands:
        for mul in (0.5, 2.0):
            v = c*mul
            if fband[0] <= v <= fband[1]:
                extra.append(v)
    cands += extra
    # dedupe
    uc=[]
    for c in sorted(cands):
        if not uc or abs(c-uc[-1]) > 0.07: uc.append(c)
    def grid_score(f0, refine_iters):
        g = np.arange(0, n, fs/f0).astype(int)
        best_ph, best_s = 0, -np.inf
        for ph in np.linspace(0, fs/f0, 25, endpoint=False):
            pos = g+int(ph)
            pos = pos[pos < n]
            s = es[pos].mean()
            if s > best_s: best_s, best_ph = s, ph
        beats = (g+int(best_ph)).astype(int)
        beats = beats[beats < n]
        half = int(0.125*fs/f0)
        for _ in range(refine_iters):
            ref = []
            for b in beats:
                a0, a1 = max(b-half, 0), min(b+half+1, n)
                if a1-a0 >= 3:
                    ref.append(a0+int(np.argmax(es[a0:a1])))
            ref = np.unique(np.array(ref, int))
            keep = [ref[0]] if len(ref) else []
            for p in ref[1:]:
                if keep and p-keep[-1] < int(0.3*fs):
                    if es[p] > es[keep[-1]]: keep[-1] = p
                else: keep.append(p)
            beats = np.array(keep, int)
            if len(beats) > 5:
                half = int(0.125*np.median(np.diff(beats)))
        if len(beats) < 5:
            return beats, -np.inf, f0
        sc = es[beats].mean()/(np.std(es)+1e-9)
        return beats, float(sc), f0
    best = (np.array([], int), -np.inf, uc[0] if uc else 1.2)
    for c in uc:
        b, s, f0 = grid_score(c, 2)
        if s > best[1]:
            best = (b, s, f0)
    # more refinement on winner
    beats = best[0]
    if len(beats) > 5:
        f1 = 1/float(np.median(np.diff(beats))/fs)
        half = int(0.125*np.median(np.diff(beats)))
        for _ in range(iters):
            ref = []
            for b in beats:
                a0, a1 = max(b-half, 0), min(b+half+1, n)
                if a1-a0 >= 3:
                    ref.append(a0+int(np.argmax(es[a0:a1])))
            ref = np.unique(np.array(ref, int))
            keep = [ref[0]] if len(ref) else []
            for p in ref[1:]:
                if keep and p-keep[-1] < int(0.3*fs):
                    if es[p] > es[keep[-1]]: keep[-1] = p
                else: keep.append(p)
            beats = np.array(keep, int)
            if len(beats) > 5:
                half = int(0.125*np.median(np.diff(beats)))
    beats = fix_missed_beats(beats, fs, gap_ratio=1.5)
    return beats, float(1/(np.median(np.diff(beats))/fs)) if len(beats) > 5 else best[2]

def fix_missed_beats(peaks, fs, gap_ratio=1.65):
    """PLL slip protection: if an inter-beat interval exceeds gap_ratio x median
    RR, insert virtual beats so the phase grid keeps one cycle per true beat."""
    if len(peaks) < 3:
        return peaks
    rr = np.diff(peaks)
    med = np.median(rr)
    out = [peaks[0]]
    for a, b, d in zip(peaks[:-1], peaks[1:], rr):
        k = int(round(d/med))
        if k >= 2 and d > gap_ratio*med:
            for j in range(1, k):
                out.append(int(a + j*(b-a)/k))
        out.append(b)
    return np.array(out, dtype=int)

