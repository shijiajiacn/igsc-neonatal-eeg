"""Audited offline cardiac artifact cancellation. No ECG enters self-reference.

The recursive gain estimator predicts each block before updating its state.
The phase tracker and zero-phase filters are offline, so the complete pipeline
is not causal. Templates are fitted on a separate initial calibration interval.
"""
import numpy as np
from scipy import signal
from tracking import beat_track_matchedfilter, bandpass

FS = 256.
CONFIG = dict(K=4, block_seconds=.5, memory_seconds=8., ridge=1e-3,
              calibration_seconds=30., cardiac_band_hz=[.9, 3.5],
              template_pre_seconds=.08, template_post_seconds=.28)

def phase_from_beats(peaks, n, fs):
    peaks = np.unique(np.asarray(peaks, int))
    peaks = peaks[(peaks >= 0) & (peaks < n)]
    if len(peaks) < 3:
        return None
    # Preserve actual anchor times; clipping RR and accumulating clipped
    # intervals would move all later anchors.
    t = np.arange(n)
    phase = np.interp(t, peaks, 2*np.pi*np.arange(len(peaks)))
    phase[t < peaks[0]] = 2*np.pi*(t[t < peaks[0]]-peaks[0])/(peaks[1]-peaks[0])
    phase[t > peaks[-1]] = 2*np.pi*(len(peaks)-1) + 2*np.pi*(t[t > peaks[-1]]-peaks[-1])/(peaks[-1]-peaks[-2])
    return phase

def rr_phase(peaks, n, fs):
    if len(peaks) < 8:
        return None
    mid = (peaks[:-1]+peaks[1:])/(2*fs)
    rr = np.diff(peaks)/fs
    y = np.interp(np.arange(n)/fs, mid, rr)
    y = bandpass(y-y.mean(), fs, .12, .6, order=2)
    if np.std(y) < 1e-5:
        return None
    return np.unwrap(np.angle(signal.hilbert(y)))

def harmonic_basis(phi, K=4, psi=None):
    H = np.column_stack([v for k in range(1,K+1) for v in
                        (np.cos(k*phi), np.sin(k*phi))])
    labels = [f'{trig}{k}' for k in range(1,K+1) for trig in ('cos','sin')]
    if psi is not None:
        H = np.column_stack((H, H*np.cos(psi)[:,None], H*np.sin(psi)[:,None]))
        labels += [f'AMcos_{i}' for i in range(2*K)] + [f'AMsin_{i}' for i in range(2*K)]
    return H, labels

def template_column(x, peaks, fs, calibration=30., pre=.08, post=.28):
    pn, qn = int(pre*fs), int(post*fs)
    cal = int(calibration*fs)
    valid = [p for p in peaks if p-pn >= 0 and p+qn <= cal]
    if len(valid) < 8:
        return np.zeros(len(x)), None
    stack = np.stack([x[p-pn:p+qn]-x[p-pn:p+qn].mean() for p in valid])
    T = np.median(stack,axis=0)
    T -= T.mean()
    norm = np.sqrt(np.mean(T*T))
    if norm < 1e-8:
        return np.zeros(len(x)), None
    T /= norm
    col = np.zeros(len(x))
    for p in peaks:
        a,b = p-pn,p+qn
        if a >= 0 and b <= len(x):
            col[a:b] += T
    return col, T

def block_predict(x, H, fs=FS, memory=8., ridge=1e-3, block=.5):
    """Fixed-coordinate exponentially weighted ridge regression.

    No blockwise rescaling of the regressor coordinate system. Coefficients
    are fitted from previous blocks only. H is dimensionless; gains are uV.
    """
    if H.shape[1] == 0:
        return x.copy(), np.zeros_like(x), dict(max_condition=1.,p=0)
    p=H.shape[1]; L=int(block*fs)
    S=ridge*np.eye(p); c=np.zeros(p)
    predicted=np.zeros(len(x)); max_condition=1.
    for a in range(0,len(x),L):
        b=min(a+L,len(x)); h=H[a:b]
        w=np.linalg.solve(S,c)
        predicted[a:b]=h@w
        decay=np.exp(-(b-a)/(fs*memory))
        S=decay*S+h.T@h+(1-decay)*ridge*np.eye(p)
        c=decay*c+h.T@x[a:b]
        if a % (L*40) == 0:
            max_condition=max(max_condition,float(np.linalg.cond(S)))
    return x-predicted, predicted, dict(max_condition=max_condition,p=p)

def cancel(X, fs, mode='hybrid', peaks=None, calibration=30., K=4):
    X=np.asarray(X,float)
    if X.ndim == 1: X=X[:,None]
    # Fixed channels selected by name in the runner; no ECG ranking.
    if peaks is None:
        peaks,_=beat_track_matchedfilter(X,fs)
    phi=phase_from_beats(peaks,len(X),fs)
    if phi is None:
        return X.copy(),dict(status='bypass',n_beats=len(peaks)),peaks
    psi=rr_phase(peaks,len(X),fs) if mode=='hybrid_am' else None
    H,labels=harmonic_basis(phi,K,psi)
    residual=np.empty_like(X); diagnostics=[]
    for j in range(X.shape[1]):
        atom,T=template_column(X[:,j],peaks,fs,calibration)
        if mode=='comb': B=H
        elif mode=='template': B=atom[:,None]
        elif mode in ('hybrid','hybrid_am'): B=np.column_stack((H,atom))
        else: raise ValueError(mode)
        residual[:,j],pred,d=block_predict(X[:,j],B,fs)
        d['template_available']=T is not None
        diagnostics.append(d)
    return residual,dict(status='ok',n_beats=len(peaks),columns=labels,
                         channels=diagnostics,am_available=psi is not None),peaks

def match_beats(peaks, references, tolerance):
    """Maximum ordered one-to-one matching within tolerance, no reuse."""
    a=np.sort(peaks); b=np.sort(references); i=j=tp=0
    while i<len(a) and j<len(b):
        if a[i] < b[j]-tolerance: i+=1
        elif b[j] < a[i]-tolerance: j+=1
        else: tp+=1; i+=1; j+=1
    p=tp/len(a) if len(a) else 0.
    r=tp/len(b) if len(b) else 0.
    return dict(tp=tp,n_pred=len(a),n_ref=len(b),precision=p,recall=r,
                f1=2*p*r/(p+r) if p+r else 0.)

def rms(x): return np.sqrt(np.mean(np.asarray(x)**2))

def reconstruction_metrics(raw,residual,background,artifact,fs,sl,band=(.5,4.)):
    # Total reconstruction error includes removal of background, not just
    # unexplained artifact power. Paired background is exact for overlays.
    E0=bandpass(raw-background,fs,*band)[sl]
    E1=bandpass(residual-background,fs,*band)[sl]
    S=bandpass(background,fs,*band)[sl]
    p0,p1=np.mean(E0**2),np.mean(E1**2)
    return dict(error_reduction_db=10*np.log10(max(p0,1e-20)/max(p1,1e-20)),
                nrmse=rms(E1)/max(rms(S),1e-10),
                raw_nrmse=rms(E0)/max(rms(S),1e-10),
                corr=float(np.corrcoef(S.ravel(),bandpass(residual,fs,*band)[sl].ravel())[0,1]))

def phase_lock_index(envelope,phi):
    w=np.maximum(np.asarray(envelope,float),0.)
    return float(np.abs(np.sum(w*np.exp(1j*phi)))/max(np.sum(w),1e-15))

def events_from_flags(flags,fs,min_seconds=8.,gap_seconds=8.):
    runs=np.flatnonzero(np.diff(np.r_[False,flags,False].astype(int))).reshape(-1,2)
    merged=[]
    for a,b in runs:
        if merged and a-merged[-1][1]<=gap_seconds*fs: merged[-1][1]=int(b)
        else: merged.append([int(a),int(b)])
    return [(a/fs,b/fs) for a,b in merged if b-a >= min_seconds*fs]

def line_length_feature(X,fs):
    from scipy.ndimage import uniform_filter1d
    x=bandpass(X,fs,1.,6.)
    ll=np.abs(np.diff(x,axis=0,prepend=x[:1]))
    return uniform_filter1d(ll,int(.5*fs),axis=0)

def detector_reference(background,fs,calibration=30.):
    x=line_length_feature(background,fs)[:int(calibration*fs)]
    med=np.median(x,axis=0); scale=1.4826*np.median(abs(x-med),axis=0)
    return med,np.maximum(scale,1e-8)

def detect_events(X,fs,reference,sl):
    med,scale=reference
    z=(line_length_feature(X,fs)-med)/scale
    flags=(z>3.2).sum(axis=1)>=min(2,X.shape[1])
    keep=np.zeros(len(flags),bool);keep[sl]=True
    return events_from_flags(flags&keep,fs)

def detector_metrics(events,gt,eval_start,eval_stop):
    # Second-level scores with half-open event intervals and any-overlap
    # event classification. All exposure times are returned explicitly.
    evmask=np.zeros(len(gt),bool); fa=0
    for a,b in events:
        lo=max(eval_start,int(np.floor(a))); hi=min(eval_stop,int(np.ceil(b)))
        if hi<=lo: continue
        evmask[lo:hi]=True
        if not np.any(gt[lo:hi]):fa+=1
    g=gt[eval_start:eval_stop]; e=evmask[eval_start:eval_stop]
    gt_s=int(g.sum()); covered=int((g&e).sum()); seconds=len(g)
    return dict(false_events=fa,gt_seconds=gt_s,covered_seconds=covered,
                evaluation_seconds=seconds,nonictal_seconds=seconds-gt_s,
                positive_seconds=int(e.sum()),false_positive_seconds=int((e&~g).sum()),
                predicted_occupancy=float(e.mean()),
                nonictal_positive_fraction=float((e&~g).sum()/(seconds-gt_s)) if seconds>gt_s else None,
                sensitivity=covered/gt_s if gt_s else None,
                fa_per_total_hour=fa*3600/seconds,
                fa_per_nonictal_hour=fa*3600/(seconds-gt_s) if seconds>gt_s else None)

def load_sample(path):
    # Supplied arrays contain no object dtype; do not enable pickle loading.
    with np.load(path,allow_pickle=False) as d:
        return {k:d[k].copy() for k in d.files}
