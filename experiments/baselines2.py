"""Two standard baselines requested for IEEE-level review (parameters fixed a priori).

ARLS  : ECG-reference adaptive noise cancellation. RLS with one inverse-correlation
        matrix shared by the four leads (same reference), taps covering ECG lags
        -107..+30 samples around each EEG sample (i.e. artifact up to 418 ms after and 117 ms
        before the R wave, the ST-EBMF support), forgetting factor 0.9995 (~8 s memory).
        Reference = ECG high-passed at 0.5 Hz and scaled to unit RMS. Offline two-pass:
        a forward pass, then the output of a backward pass averaged with it to remove the
        start-up transient asymmetry.
ICA   : FastICA (sklearn, 4 components, unit-variance whitening, seed 0) on the 0.5 Hz
        high-passed EEG; the component with the largest ECG-locked variance fraction
        (power of the beat-locked average / total power, epochs -117..+418 ms) is removed.
"""
import numpy as np
from scipy import signal
from sklearn.decomposition import FastICA

FS = 256
HP05 = signal.butter(4, 0.5, fs=FS, btype="highpass", output="sos")


def _rls(x, r, pre=30, post=107, lam=0.9995, delta=100.0):
    n, C = x.shape; M = pre + post
    rp = np.r_[np.zeros(post), r, np.zeros(pre)]          # rp[t + post + k], k = -post..pre-1
    P = delta * np.eye(M); W = np.zeros((M, C)); out = np.empty_like(x)
    il = 1.0 / lam
    for t in range(n):
        u = rp[t:t + M]                                      # ECG at t-post .. t+pre-1
        Pu = P @ u; k = Pu / (lam + u @ Pu)
        e = x[t] - u @ W
        W += np.outer(k, e)
        P = (P - np.outer(k, Pu)) * il
        out[t] = e
    return out


def arls(x, ecg, **kw):
    r = signal.sosfiltfilt(HP05, ecg); r = r / (np.sqrt(np.mean(r ** 2)) + 1e-12)
    f = _rls(x, r, **kw)
    b = _rls(x[::-1].copy(), r[::-1].copy(), pre=kw.get("post", 107), post=kw.get("pre", 30),
             **{k: v for k, v in kw.items() if k not in ("pre", "post")})[::-1]
    n = len(x); w = np.clip(np.arange(n) / (8 * FS), 0, 1)[:, None]   # forward reliable after ~8 s
    wb = np.clip((n - 1 - np.arange(n)) / (8 * FS), 0, 1)[:, None]
    wf = w / np.maximum(w + wb, 1e-9); wf[(w + wb)[:, 0] == 0] = 0.5
    return wf * f + (1 - wf) * b


def _locked_frac(s, p, pre=30, post=107):
    ok = p[(p >= pre) & (p + post < len(s))]
    E = np.stack([s[k - pre:k + post] for k in ok]); return float(np.mean(E.mean(0) ** 2) / (np.mean(s ** 2) + 1e-24))


def ica_ecg(x, p, seed=0):
    xh = signal.sosfiltfilt(HP05, x, axis=0); low = x - xh
    ica = FastICA(n_components=x.shape[1], whiten="unit-variance", random_state=seed, max_iter=1000, tol=1e-4)
    S = ica.fit_transform(xh)
    j = int(np.argmax([_locked_frac(S[:, i], p) for i in range(S.shape[1])]))
    S[:, j] = 0
    return low + ica.inverse_transform(S)
