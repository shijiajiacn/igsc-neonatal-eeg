import hashlib, json
from pathlib import Path
from experiments import np,fs,sl,decision,bp
from robust_cardiac import track
from fusion import weight
saved=json.loads((Path(__file__).parent/"frozen_model.json").read_text(encoding="utf8"))
def low(x):return bp(x,.5,4)[sl]
def rms(x):return np.sqrt(np.mean(x*x))
def pattern(name,block,cut):
    if name in ('SS','WW'):return np.full(len(block),name=='SS')
    if name=='SW':return block*15<cut
    if name=='WS':return block*15>=cut
    return block%2==(0 if name=='fastS' else 1)

def make_overlays(x,p,h,cut,seed):
    rng=np.random.default_rng(seed)
    block=np.maximum(p-25,0)//(15*fs)
    weak=h.copy()
    for j in np.unique(block):
        ids=np.flatnonzero(block==j)
        weak[ids]=rng.permutation(h[ids])
    def raw(tail):
        v=np.zeros(len(x))
        for beat,hi,lo in zip(p,h,tail):
            left=max(0,beat-25);right=min(len(x),beat+179);t=(np.arange(left,right)-beat)/fs
            v[left:right]+=.35*hi*np.exp(-(t/.022)**2)+1.4*lo*np.exp(-((t-.17)/.10)**2)
        return v[:,None]
    shared=raw(h);den=rms(low(shared))
    if den<1e-10 or not np.any(shared[sl]) or np.min(np.mean(low(x)**2,axis=0))<1e-16:return None,None
    scale=np.sqrt(np.mean(low(x)**2,axis=0))/den
    waves={};corr={}
    for name in ('SS','WW','SW','WS','fastS','fastW'):
        tail=np.where(pattern(name,block,cut),h,weak)
        for j in np.unique(block):
            assert np.array_equal(np.sort(tail[block==j]),np.sort(h[block==j]))
        waves[name]=raw(tail)*scale
        def correlation(mask):
            return float(np.corrcoef(h[mask],tail[mask])[0,1]) if mask.sum()>=3 and np.std(h[mask])>0 and np.std(tail[mask])>0 else None
        corr[name]=[correlation((p>=sl.start)&(block*15<cut)),correlation((p<sl.stop)&(block*15>=cut))]
    for first,second in [('SS','SW'),('WW','WS')]:
        assert np.array_equal(waves[first][:cut*fs],waves[second][:cut*fs])
    assert np.allclose(np.sqrt(np.mean(low(waves['SS'])**2,axis=0)/np.mean(low(x)**2,axis=0)),1,rtol=1e-6)
    return waves,corr

def decision_schedule(y,cache):
    duration=len(y)//fs
    times=np.arange(30,duration,10)
    weights=[]
    for t in times:
        window=np.ascontiguousarray(y[(t-30)*fs:t*fs])
        key=hashlib.sha256(window).digest()
        if key not in cache:
            peaks,_=track(window,fs)
            cache[key]=float(weight(decision(window,peaks),saved['model']))
        weights.append(cache[key])
    path=np.full(len(y),weights[0])
    for i in range(1,len(times)):
        a=times[i]*fs;b=a+fs
        path[a:b]=np.linspace(weights[i-1],weights[i],fs,endpoint=False)
        path[b:]=weights[i]
    return path,weights

