from projection import broadband_gain, center_template
"""Development implementation: continuous beats and frequency-separated gain.

Only EEG and its sample rate enter the self-referenced estimator. Evaluation
references and uncontaminated targets are absent from every function signature.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d
from tracking import bandpass

CONFIG=dict(contrast_band=[8.,40.],energy_smooth=.04,min_rr=.27,max_rr=1.15,
            template_pre=.12,template_post=.42,calibration=30.,core_pre=.055,
            core_post=.055,morphology_threshold=.25,repeatability_threshold=.30)
CONFIG.update(path_score_minimum=5.,path_score_definition='penalized reward per second',
              kernel_smooth=10.,kernel_endpoint_penalty=100.,huber_constant=2.5,
              rr_cv_full=.12,rr_cv_bypass=.24,repeat_low=.5,repeat_high=.8)

def energy(X,fs):
 Z=bandpass(X,fs,8.,40.)
 d=np.diff(Z,axis=0,prepend=Z[:1])
 scales=np.sqrt(np.mean(d[:int(30*fs)]**2,axis=0))+1e-12
 # Scaling is determined in calibration, before any outcome measurement.
 e=np.sqrt(np.maximum(uniform_filter1d(np.mean((d/scales)**2,axis=1),max(3,int(.04*fs))),0))
 return Z,e

def rate_hypotheses(e,fs):
 z=e-np.median(e);lag0=int(.27*fs);lag1=int(1.15*fs)
 A=signal.correlate(z,z,mode='full',method='fft')[len(z)-1:]
 A/=max(A[0],1e-12)
 pk,_=signal.find_peaks(A[lag0:lag1],distance=max(2,int(.07*fs)))
 if not len(pk):pk=[int(np.argmax(A[lag0:lag1]))]
 lag=np.array(pk)+lag0
 order=np.argsort(A[lag])[::-1][:3]
 rr=[float(lag[i]/fs) for i in order]
 for v in list(rr):
  for q in [.5,2.]:
   if .27<=v*q<=1.15:rr.append(v*q)
 return np.unique(np.round(rr,4))

def lattice(peaks,values,fs,rr):
 """Reward prominent candidates; penalize deviations from each rate hypothesis."""
 N=len(peaks);dp=np.full(N,-np.inf);prev=np.full(N,-1,int)
 if N<8:return np.array([],int),-np.inf
 for j in range(N):
  # Starting a path after prolonged unobserved time carries a missing-beat cost.
  dp[j]=values[j]-2*peaks[j]/(fs*rr)
  diff=(peaks[j]-peaks[:j])/fs
  inds=np.where((diff>=.55*rr)&(diff<=2.55*rr))[0]
  if len(inds):
   d=diff[inds];mult=np.clip(np.rint(d/rr),1,2)
   penalty=6*((d/(rr*mult)-1)/.30)**2+1.7*(mult-1)
   v=dp[inds]+values[j]-penalty;k=np.argmax(v)
   if v[k]>dp[j]:dp[j]=v[k];prev[j]=inds[k]
 score=dp-2*(peaks[-1]-peaks)/(fs*rr)
 j=int(np.argmax(score));out=[]
 while j>=0:out.append(peaks[j]);j=prev[j]
 out=np.asarray(out[::-1],int)
 if len(out)<8:return out,-np.inf
 # Compare average evidence and coverage rather than reward rate alone.
 ratio=(out[-1]-out[0])/max(peaks[-1]-peaks[0],1)
 ind=np.searchsorted(peaks,out)
 sc=float(score[int(np.argmax(score))]/max(peaks[-1]/fs,1))
 return out,sc

def track(X,fs):
 X=np.asarray(X,float)
 if X.ndim==1:X=X[:,None]
 Z,e=energy(X,fs)
 med=np.median(e);mad=1.4826*np.median(abs(e-med))+1e-12
 z=(e-med)/mad
 peaks,properties=signal.find_peaks(e,distance=int(.20*fs),prominence=.12*mad)
 values=np.clip(z[peaks]-1.,-1.5,6.)
 best=(np.array([],int),-np.inf)
 for rr in rate_hypotheses(e,fs):
  b,sc=lattice(peaks,values,fs,rr)
  if sc>best[1]:best=b,sc
 beats=best[0]
 # Registration uses signed multi-channel contrast; no ECG timing correction.
 pre=post=int(.055*fs)
 valid=[p for p in beats if p>=pre and p+post<len(X) and p+post<int(30*fs)]
 if len(valid)>=8:
  Q=np.median(np.stack([Z[p-pre:p+post] for p in valid]),axis=0)
  denominator=np.sum(Q*Q)+1e-12
  for _ in range(2):
   refined=[]
   for p in beats:
    offsets=np.arange(-int(.035*fs),int(.035*fs)+1)
    vals=[]
    for off in offsets:
     q=p+off
     vals.append(np.sum(Z[q-pre:q+post]*Q)/denominator if q>=pre and q+post<len(X) else -np.inf)
    refined.append(p+offsets[int(np.argmax(vals))])
   beats=np.unique(refined)
   valid=[p for p in beats if p>=pre and p+post<int(30*fs)]
   if len(valid)>=8:Q=np.median(np.stack([Z[p-pre:p+post] for p in valid]),axis=0)
 return beats,dict(score=float(best[1]),n_beats=len(beats))

def cancel_robust(X,fs,peaks=None,gain_band='contrast',gating=True,normalize_template=True):
 X=np.asarray(X,float)
 if X.ndim==1:X=X[:,None]
 N,C=X.shape
 if peaks is None:peaks,track_diag=track(X,fs)
 else:peaks=np.unique(np.asarray(peaks,int));track_diag=dict(score=None,n_beats=len(peaks))
 Z=bandpass(X,fs,8.,40.)
 pre=int(.12*fs);post=int(.42*fs);a=int(.055*fs);b=int(.055*fs);cal=int(30*fs)
 valid=np.array([p for p in peaks if p-pre>=0 and p+post<=cal],int)
 if len(valid)<8:return X.copy(),dict(status='bypass',n_cal_beats=len(valid),tracking=track_diag),peaks
 # Initial robust contrast morphology; positive amplitudes are estimated from
 # a short high-frequency core instead of the cerebral scoring band.
 Q=np.median(np.stack([Z[p-a:p+b] for p in valid]),axis=0)
 core=np.stack([Z[p-a:p+b] for p in valid])
 den=np.sum(Q*Q,axis=0)+1e-12
 scales=np.sum(core*Q[None,:,:],axis=1)/den
 floor=np.percentile(np.maximum(scales,.05),15,axis=0)
 epochs=np.stack([X[p-pre:p+post] for p in valid])
 edge=max(2,int(.02*fs))
 left=np.median(epochs[:,:edge],axis=1);right=np.median(epochs[:,-edge:],axis=1)
 u=np.linspace(0,1,epochs.shape[1])[None,:,None]
 epochs-=left[:,None,:]*(1-u)+right[:,None,:]*u
 if normalize_template:epochs/=np.maximum(scales,floor)[...,None,:]
 T=np.median(epochs,axis=0)
 # Split calibration beats evaluate repeatability without fitting on scoring
 # targets or annotations. The gain template is independent of low-band EEG.
 E=np.median(core[::2],axis=0);O=np.median(core[1::2],axis=0)
 repeat=np.sum(E*O,axis=0)/np.sqrt(np.sum(E*E,axis=0)*np.sum(O*O,axis=0)+1e-12)
 quality=np.clip((repeat-.30)/.40,0,1) if gating else np.ones(C)
 pred=np.zeros_like(X);amps=[]
 for p in peaks:
  if p-pre<0 or p+post>N:continue
  epoch=Z[p-a:p+b] if gain_band=='contrast' else X[p-a:p+b]-np.mean(X[p-a:p+b],axis=0)
  basis=Q if gain_band=='contrast' else center_template(T[pre-a:pre+b])
  denominator=np.sum(basis*basis,axis=0)+1e-12
  amp=np.sum(epoch*basis,axis=0)/denominator
  similarity=np.sum(epoch*basis,axis=0)/np.sqrt(np.sum(epoch*epoch,axis=0)*denominator+1e-12)
  gate=np.clip((similarity-.25)/.40,0,1) if gating else np.ones(C)
  amp=np.maximum(amp,0)*gate*quality
  pred[p-pre:p+post]+=T*amp
  amps.append(amp)
 return X-pred,dict(status='ok',n_cal_beats=len(valid),tracking=track_diag,repeatability=repeat.tolist(),quality=quality.tolist(),mean_gain=np.mean(amps,axis=0).tolist() if amps else []),peaks

def fit_overlap_kernel(X,peaks,amplitudes,fs,calibration=30.,pre=.12,post=.42,smooth=10.,robust_iters=3):
 """Identify a physical-time kernel while modeling all overlapping beats.

A sparse convolution design avoids copying adjacent cardiac cycles into a
beat-average template. Constant/ramp columns are nuisance fits, never removed.
"""
 from scipy import sparse
 cal=min(int(calibration*fs),len(X));lags=np.arange(-int(pre*fs),int(post*fs))
 L=len(lags);C=X.shape[1];out=np.zeros((L,C));condition=[]
 D=sparse.diags([np.ones(L-2),-2*np.ones(L-2),np.ones(L-2)],[0,1,2],shape=(L-2,L)).toarray()
 curvature=D.T@D;boundary=np.zeros((L,L));boundary[0,0]=boundary[-1,-1]=100.
 for c in range(C):
  rr=peaks[:,None]+lags[None,:];cc=np.broadcast_to(np.arange(L),rr.shape)
  vv=np.broadcast_to(amplitudes[:,c,None],rr.shape);keep=(rr>=0)&(rr<cal)
  A=sparse.coo_matrix((vv[keep],(rr[keep],cc[keep])),shape=(cal,L)).tocsr()
  nuisance=sparse.csr_matrix(np.column_stack((np.ones(cal),np.linspace(-1,1,cal))))
  F=sparse.hstack((A,nuisance),format='csr');weights=np.ones(cal);y=X[:cal,c]
  mass=max(float(np.sum(A.power(2)))/L,1e-9)
  P=np.zeros((L+2,L+2));P[:L,:L]=mass*(smooth*curvature+boundary+.001*np.eye(L))
  w=np.zeros(L+2)
  for _ in range(robust_iters):
   gram=(F.T@F.multiply(weights[:,None])).toarray()+P
   rhs=np.asarray(F.T@(weights*y)).ravel();w=np.linalg.solve(gram+1e-10*np.eye(L+2),rhs)
   res=y-F@w;sigma=1.4826*np.median(abs(res-np.median(res)))+1e-12
   weights=np.minimum(1.,2.5*sigma/np.maximum(abs(res),1e-12))
  out[:,c]=w[:L];condition.append(float(np.linalg.cond(gram)))
 return out,condition

def cancel_deconvolved(X,fs,peaks=None,gating=True,overlap=True,contrast=True):
 X=np.asarray(X,float)
 if X.ndim==1:X=X[:,None]
 N,C=X.shape
 if peaks is None:peaks,td=track(X,fs)
 else:peaks=np.unique(np.asarray(peaks,int));td=dict(score=None,n_beats=len(peaks))
 if gating and td['score'] is not None and td['score']<CONFIG['path_score_minimum']:
  return X.copy(),dict(status='insufficient_evidence',tracking=td,quality=[0.]*C),peaks
 a=b=int(.055*fs);pre=int(.12*fs);post=int(.42*fs);cal=int(30*fs)
 Z=bandpass(X,fs,8.,40.)
 valid=np.array([p for p in peaks if p-a>=0 and p+b<=cal],int)
 if len(valid)<8:return X.copy(),dict(status='bypass',n_cal_beats=len(valid),tracking=td),peaks
 cores=np.stack([Z[p-a:p+b] for p in valid]);Q=np.median(cores,axis=0)
 # Iterate positive scale/morphology factorization on calibration contrast.
 for _ in range(3):
  scales=np.sum(cores*Q[None,:,:],axis=1)/(np.sum(Q*Q,axis=0)+1e-12)
  normalized=cores/np.maximum(scales,.25)[:,None,:]
  Q=np.median(normalized,axis=0)
 full=np.zeros((len(peaks),C));similarity=np.zeros_like(full)
 for i,p in enumerate(peaks):
  if p-a<0 or p+b>N:continue
  epoch=Z[p-a:p+b]
  den=np.sum(Q*Q,axis=0)+1e-12
  full[i]=np.clip(np.sum(epoch*Q,axis=0)/den,0.,10.)
  similarity[i]=np.sum(epoch*Q,axis=0)/np.sqrt(np.sum(epoch*epoch,axis=0)*den+1e-12)
 # A robust RR spread is less affected by occasional missed-beat intervals.
 rr=np.diff(peaks)/fs;med=np.median(rr)
 rcv=1.4826*np.median(abs(rr-med))/max(med,1e-12)
 sequence=np.clip((.24-rcv)/.12,0,1) if gating else 1.
 E=np.median(cores[::2],axis=0);O=np.median(cores[1::2],axis=0)
 repeat=np.sum(E*O,axis=0)/np.sqrt(np.sum(E*E,axis=0)*np.sum(O*O,axis=0)+1e-12)
 quality=sequence*(np.clip((repeat-.5)/.3,0,1) if gating else np.ones(C))
 if overlap:T,condition=fit_overlap_kernel(X,peaks,full,fs)
 else:
  pv=np.array([p for p in valid if p-pre>=0 and p+post<=cal])
  if len(pv)<8:return X.copy(),dict(status='bypass',n_cal_beats=len(pv),tracking=td),peaks
  ep=np.stack([X[p-pre:p+post] for p in pv]);edge=max(2,int(.02*fs));u=np.linspace(0,1,len(ep[0]))[None,:,None]
  ep-=np.median(ep[:,:edge],axis=1)[:,None,:]*(1-u)+np.median(ep[:,-edge:],axis=1)[:,None,:]*u
  ix=np.searchsorted(peaks,pv);T=np.median(ep/np.maximum(full[ix],.25)[:,None,:],axis=0);condition=[]
 pred=np.zeros_like(X)
 for i,p in enumerate(peaks):
  if not contrast and p-pre>=0 and p+post<N:
   v=X[p-pre:p+post]-np.mean(X[p-pre:p+post],axis=0)
   full[i]=broadband_gain(v,T)
  confidence=np.clip((similarity[i]-.3)/.35,0,1) if gating else np.ones(C)
  lo=max(0,p-pre);hi=min(N,p+post)
  pred[lo:hi]+=T[lo-p+pre:hi-p+pre]*full[i]*quality*confidence
 diag=dict(status='ok',n_cal_beats=len(valid),tracking=td,rr_robust_cv=float(rcv),sequence_quality=float(sequence),repeatability=repeat.tolist(),quality=quality.tolist(),condition=condition)
 return X-pred,diag,peaks
