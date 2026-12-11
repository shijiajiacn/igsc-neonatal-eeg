import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,inspect
import numpy as np
from scipy.stats import rankdata,norm
from concurrent.futures import ProcessPoolExecutor
from scipy import signal
excerpt_dir=Path(os.environ.get('CGCS_EXCERPTS',Path(__file__).resolve().parents[1]/'data'/'helsinki_excerpts'))
from projection import broadband_gain
from core import bandpass,cancel
from comparators import ecg_anchors,ensemble
from robust_cardiac import cancel_deconvolved
SEED=20261017
fs=256;cal=30*fs;sl=slice(60*fs,175*fs)
def rms(x):return np.sqrt(np.mean(x*x))
def bp(x,l,h):return bandpass(x,fs,l,h)
def chunks(x,peaks,left,right):return x[peaks[:,None]+np.arange(left,right)]
def project(a,t):return a@t/(t@t+1e-12)
def line(x,y,positive=False):
 a=np.sum((x-x.mean())*(y-y.mean()))/(np.sum((x-x.mean())**2)+1e-12)
 if positive:a=max(a,0)
 return a,y.mean()-a*x.mean()
def assay_arrays(x,p):
 h=bp(x,8,40);l=bp(x,.5,4)
 tr=p[(p>16)&(p+80<cal)];te=p[(p>=sl.start)&(p+80<sl.stop)]
 return [chunks(z,ix,lo,hi) for ix in (tr,te) for z,lo,hi in [(h,-14,14),(l,20,77)]]
def unpack(arr):
 A,B,C,D=arr
 if min(len(A),len(C))<10:return None
 u,v=A[::2].mean(0),A[1::2].mean(0)
 c=int(np.argmax((u*v).sum(0)/(np.linalg.norm(u,axis=0)*np.linalg.norm(v,axis=0)+1e-12)))
 return [t[:,:,c] for t in arr]
def score(arr,extra=False,sid=0):
 item=unpack(arr)
 if item is None:return None
 A,B,C,D=item
 q,t=A.mean(0),B.mean(0)
 x,y,X,Y=project(A,q),project(B,t),project(C,q),project(D,t)
 def r2(x,y,X,Y):
  a,b=line(x,y);return 1-np.sum((Y-a*X-b)**2)/(np.sum((Y-Y.mean())**2)+1e-12)
 res=dict(r2=r2(x,y,X,Y),proxy=rms(D.mean(0))/(rms(D-D.mean(0))+1e-12),native_peak=np.max(np.abs(D.mean(0))))
 if extra:
  rng=np.random.default_rng(53210+sid); res['null']=[r2(np.roll(x,rng.integers(1,len(x))),y,np.roll(X,rng.integers(1,len(X))),Y) for _ in range(499)]
  def block(z):return z[:len(z)//10*10].reshape(-1,10).mean(1)
  res['block']=r2(block(x),block(y),block(X),block(Y)) if min(len(x),len(X))>=30 else None
 return res
def decision(y,p):
 # Read only the calibration segment; no later EEG enters the diagnostic.
 x=y[:cal];v=p[(p>16)&(p+80<cal)]
 if len(v)<12:return -1.
 A=chunks(bp(x,8,40),v,-14,14);B=chunks(bp(x,.5,4),v,20,77)
 num=den=0.
 halves=np.array_split(np.arange(len(v)),2)
 for train,test in (halves,halves[::-1]):
  u,w=A[train][::2].mean(0),A[train][1::2].mean(0)
  c=np.argmax((u*w).sum(0)/(np.linalg.norm(u,axis=0)*np.linalg.norm(w,axis=0)+1e-12))
  q=A[train,:,c].mean(0);t=B[train,:,c].mean(0)
  z,s=project(A[train,:,c],q),project(B[train,:,c],t)
  a,b=line(z,s,True);Y=project(B[test,:,c],t)
  num+=np.sum((Y-a*project(A[test,:,c],q)-b)**2);den+=np.sum((Y-s.mean())**2)
 return 1-num/max(den,1e-12)
src=inspect.getsource(cancel_deconvolved).split(' pred=np.zeros_like(X)')[0]
src+=' return T,full,quality*np.clip((similarity-.3)/.35,0,1)\n'
env=cancel_deconvolved.__globals__.copy();exec(src,env); fit=env['cancel_deconvolved']
def streams(y,p):
 T,H,W=fit(y,fs,p)
 if isinstance(H,dict):return [y]*3
 pre,post=30,107;B=H.copy()
 valid=np.flatnonzero((p>=pre)&(p+post<len(y)))
 ep=chunks(y,p[valid],-pre,post); ep=ep-ep.mean(1,keepdims=True)
 B[valid]=broadband_gain(ep,T)
 cv=(p>=pre)&(p+post<cal)
 mid=np.median(B[cv],0) if any(cv) else np.ones(y.shape[1])
 outs=[]
 for G in [H,B,.5*B+.5*mid]:
  delta=np.zeros_like(y,dtype=float)
  for j,k in enumerate(p):
   lo=max(0,k-pre);hi=min(len(y),k+post)
   delta[lo:hi]+=T[lo-k+pre:hi-k+pre]*G[j]*W[j]
  outs.append(y-delta)
 return outs
def overlay_inputs(sid):
 x0=np.load(excerpt_dir/f'eeg{sid}_600to780.npz')['X'];x=x0[:,:4].astype(float);p=ecg_anchors(x0[:,4],fs)
 rng=np.random.default_rng(SEED+sid);sp=np.clip(rng.normal(1,.15,4),.5,1.5);t=p/fs
 h=(1+.45*np.cos(2*np.pi*.3*t+.5))*rng.lognormal(-.5*.15**2,.15,len(t))*(1+.3*np.sin(2*np.pi*t/420+.7))
 def wave(l):
  v=np.zeros(len(x))
  for k,g,s in zip(p,h,l):
   lo=max(0,k-25);hi=min(len(x),k+179);u=(np.arange(lo,hi)-k)/fs
   v[lo:hi]+=.35*g*np.exp(-(u/.022)**2)+1.4*s*np.exp(-((u-.17)/.10)**2)
  z=v[:,None]*sp;z*=np.sqrt(np.mean(bp(x,.5,4)[sl]**2,0))/np.maximum(1e-12,np.sqrt(np.mean(bp(z,.5,4)[sl]**2,0)))
  return z
 return x,p,h,wave

