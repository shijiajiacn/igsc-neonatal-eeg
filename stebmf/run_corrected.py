"""Corrected fixed-time assay, factorial replication and EEG-only gate controls."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json,sys
from experiments import np,bp,sl,fs,cal,fit,overlay_inputs,norm,rankdata,signal
from projection import broadband_gain,center_template,verify
from robust_cardiac import fit_overlap_kernel,track,CONFIG,cancel_deconvolved
from factorial import outputs
from switches import saved,make_overlays,decision_schedule
d=Path(__file__).resolve().parent
def read(name):return json.loads((d/name).read_text(encoding='utf8'))
def energy(x,lo,hi):return np.mean(bp(x,lo,hi)[sl]**2)
def low(x):return bp(x,.5,4)[sl]
def write(name,rows):
    with (d/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def render(y,p,T,g,W):
    out=y.copy()
    for j,k in enumerate(p):
        a=max(k-30,0);b=min(k+107,len(y))
        out[a:b]-=T[a-k+30:b-k+30]*g[j]*W[j]
    return out
def branches(y,p,extended=True):
    T,H,W=fit(y,fs,p)
    methods=['hf','broad','legacy','half','unit','two']
    if isinstance(H,dict) or not np.any(W):return {k:y for k in methods},np.nan
    valid=(p>=30)&(p+107<len(y));ep=y[p[valid,None]+np.arange(-30,107)]
    B=H.copy();B[valid]=broadband_gain(ep,T)
    E=ep-ep.mean(1,keepdims=True);old=H.copy()
    old[valid]=np.clip((E*T).sum(1)/((T*T).sum(0)+1e-12),0,10)
    R={k:render(y,p,T,g,W) for k,g in [('hf',H),('broad',B),('legacy',old)]}
    if extended:
        calib=valid&(p+107<cal)
        prior=np.median(B[calib],axis=0) if np.any(calib) else np.ones(y.shape[1])
        R['half']=render(y,p,T,.5*(B+prior),W)
        unit,_=fit_overlap_kernel(y,p,np.ones_like(H),fs)
        g=H.copy();g[valid]=broadband_gain(ep,unit);R['unit']=render(y,p,unit,g,W)
        taper=np.clip((.11-(np.arange(137)-30)/fs)/.04,0,1)[:,None]
        early=T*taper;late=T-early
        g1=H.copy();g2=H.copy()
        for c in range(T.shape[1]):
            basis=np.stack([early[:,c],late[:,c]],axis=1)
            basis=center_template(basis);gram=basis.T@basis
            penalty=np.diag(.05*np.diag(gram)+1e-12)
            center=np.full(2,prior[c])
            gains=np.linalg.solve(gram+penalty,basis.T@E[:,:,c].T+(penalty@center)[:,None])
            g1[valid,c],g2[valid,c]=np.clip(gains,0,10)
        R['two']=render(render(y,p,early,g1,W),p,late,g2,W)
    kappa=(center_template(T)**2).sum(0)/np.maximum((T*T).sum(0),1e-15)
    return R,float(np.median(kappa))
def modified_wave(x,p,h,l,profile):
    v=np.zeros(len(x));mult=4 if profile=='hp_strong' else 1
    for k,hi,s in zip(p,h,l):
        a=max(0,k-25);b=min(len(x),k+179);t=(np.arange(a,b)-k)/fs
        v[a:b]+=mult*.35*hi*np.exp(-(t/.022)**2)+1.4*s*np.exp(-((t-.17)/.10)**2)
    v=signal.sosfiltfilt(signal.butter(4,.5,fs=fs,btype='highpass',output='sos'),v)
    v=v[:,None];return v*np.sqrt(np.mean(low(x)**2,axis=0)/np.mean(low(v)**2))
def fixed(sid):
    x,p,h,wave=overlay_inputs(sid);rows=[];gates=[]
    ranks=norm.ppf((rankdata(h)-.5)/len(h))
    for rep in range(3):
        z=np.random.default_rng(331700+sid*10+rep).normal(size=len(p))
        for rho in (0,.25,.5,.75,1):
            if rep and rho==1:continue
            mix=rho*ranks+np.sqrt(1-rho*rho)*z;l=np.empty_like(h);l[np.argsort(mix)]=np.sort(h)
            endpoint=rep==0 and rho in (0,1)
            profiles=['original','hp','hp_strong'] if endpoint else ['original']
            for profile in profiles:
                pulse=wave(l) if profile=='original' else modified_wave(x,p,h,l,profile)
                strengths=[.25,.5,1,2,4] if endpoint else [4]
                for strength in strengths:
                    ov=strength*pulse;y=x+ov
                    out,kappa=branches(y,p,endpoint)
                    if not endpoint:
                        out={k:out[k] for k in ('hf','broad','legacy')}
                    for band,(lo,hi) in {'low':(.5,4),'high':(8,40)}.items():
                        P=energy(ov,lo,hi)
                        for method,v in out.items():
                            rows.append(dict(sid=sid,rep=rep,rho=rho,r=float(np.corrcoef(h,l)[0,1]),profile=profile,R=strength,band=band,method=method,ER=10*np.log10(P/max(energy(v-x,lo,hi),1e-24)),kappa=kappa))
                    if sid==saved['train'][0] and rep==0 and rho==1 and profile=='original' and strength==4:
                        ref=cancel_deconvolved(y,fs,p,contrast=False)[0]
                        assert np.allclose(ref,out['broad'],rtol=1e-8,atol=1e-8)
                    if endpoint and profile=='original' and strength in (.5,1):
                        gates.extend(gate_rows(sid,x,ov,strength,rho))
    gates.extend(gate_rows(sid,x,np.zeros_like(x),0,-1))
    return rows,gates
def gate_rows(sid,x,ov,strength,rho):
    y=x+ov;p,diag=track(y,fs);R,_=branches(y,p,False)
    result=[]
    for gate in (True,False):
        v=y if gate and diag['score']<CONFIG['path_score_minimum'] else R['broad']
        changed=bool(np.max(abs(v[sl]-y[sl]))>1e-8)
        metrics={}
        for name,(lo,hi) in {'low':(.5,4),'high':(8,40)}.items():
            metrics[name]=(10*np.log10(energy(ov,lo,hi)/max(energy(v-x,lo,hi),1e-24)) if strength else np.sqrt(energy(v-x,lo,hi)/energy(x,lo,hi)))
        result.append(dict(sid=sid,R=strength,rho=rho,gate=gate,changed=changed,**metrics))
    return result
def switching(job):
    sid,cut,group=job;x,p,h,_=overlay_inputs(sid)
    waves,_=make_overlays(x,p,h,cut,(1277013 if group=='G1' else 1062014)+sid)
    result=[];cache={}
    for sc in ('SS','WW','SW','WS'):
        ov=4*waves[sc];y=x+ov;w,_=decision_schedule(y,cache)
        bb,_=outputs(y,np.zeros(len(y)));hh,_=outputs(y,np.ones(len(y)))
        row=dict(sid=sid,cut=cut,group=group,scene=sc,active=not np.array_equal(bb['locked'],y))
        P=np.mean(low(ov)**2)
        for template,key,initial,rolling in [('initial','locked','A','B'),('refresh','kernel','C','D')]:
            B=bb[key];D=hh[key]-B; e=low(B-x);v=low(D);a=np.mean(v*v)/P;b=-np.mean(v*e)/P
            row[template+'_a']=a;row[template+'_b']=b
            for name,ww in [(initial,w[0]),(rolling,w[:,None])]:
                rec=B+ww*D
                row[name]=10*np.log10(P/max(energy(rec-x,.5,4),1e-24))
                row[name+'_high']=10*np.log10(energy(ov,8,40)/max(energy(rec-x,8,40),1e-24))
        result.append(row)
    return result
if __name__=='__main__':
    verify()
    ids=sorted(saved['train']+saved['test'])
    jobs=[(i,c,'G1') for i,c in read('confirmation_manifest.json')['jobs']]
    jobs += [(i,c,'G2') for i,g,c in read('manifest.json')['jobs'] if g=='test']
    with ProcessPoolExecutor(max_workers=6) as pool:
        if sys.argv[-1] in ('switch','all'):
            write('switch_scores.csv',[r for rr in pool.map(switching,jobs) for r in rr])
        if sys.argv[-1] in ('grid','all'):
            results=list(pool.map(fixed,ids))
            write('grid_scores.csv',[r for rr,_ in results for r in rr])
            write('gate_scores.csv',[r for _,rr in results for r in rr])
