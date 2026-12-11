from experiments import np, fit, fs, cal, streams
from robust_cardiac import track, CONFIG, fit_overlap_kernel
from projection import broadband_gain
def reconstruct(y,p,T,H,W):
    n=len(y);B=H.copy()
    ids=np.where((p>=30)&(p+107<n))[0]
    ep=y[p[ids,None]+np.arange(-30,107)]
    ep=ep-ep.mean(axis=1,keepdims=True)
    B[ids]=broadband_gain(ep,T)
    rh=y.copy();rb=y.copy()
    for j,k in enumerate(p):
        lo=max(0,k-30);hi=min(n,k+107)
        z=T[lo-k+30:hi-k+30]*W[j]
        rh[lo:hi]-=z*H[j];rb[lo:hi]-=z*B[j]
    return rh,rb

def outputs(y,weights,verify=False):
    path,diag=track(y,fs)
    if diag['score']>=CONFIG['path_score_minimum']:
        T,H,W=fit(y,fs,path)
        ok=not isinstance(H,dict) and np.any(W)
    else:ok=False
    names=['locked','weight','kernel','joint','refresh_broad']
    if not ok:return {k:y for k in names},0
    rh,rb=reconstruct(y,path,T,H,W)
    if verify:
        expected=streams(y,path)
        assert np.allclose(rh,expected[0],atol=1e-8,rtol=1e-10) and np.allclose(rb,expected[1],atol=1e-8,rtol=1e-10)
    dh=rh.copy();db=rb.copy();last_h,last_b=rh,rb;count=0
    for end in range(60*fs,len(y),30*fs):
        start=end-cal
        idx=(path>=start+14)&(path+14<=end)
        if idx.sum()<8:continue
        next_t,_=fit_overlap_kernel(y[start:end],path[idx]-start,H[idx],fs)
        hh,bb=reconstruct(y,path,next_t,H,W)
        blend=np.arange(fs)[:,None]/fs;cut=end+fs
        dh[end:cut]=last_h[end:cut]+blend*(hh[end:cut]-last_h[end:cut])
        db[end:cut]=last_b[end:cut]+blend*(bb[end:cut]-last_b[end:cut])
        dh[cut:]=hh[cut:];db[cut:]=bb[cut:];last_h,last_b=hh,bb;count+=1
    w0=weights[0];w=weights[:,None]
    return dict(locked=rb+w0*(rh-rb),weight=rb+w*(rh-rb),kernel=db+w0*(dh-db),joint=db+w*(dh-db),refresh_broad=db),count

