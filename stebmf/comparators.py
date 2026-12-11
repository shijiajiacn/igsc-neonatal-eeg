"""Transparent independent baselines; not claims of exact brMEGA reproduction."""
import numpy as np
from scipy import signal
from scipy.spatial.distance import cdist
from tracking import bandpass

def ecg_anchors(ecg,fs):
 z=bandpass(np.asarray(ecg,float),fs,5.,30.)
 d=np.diff(z,prepend=z[:1]);from scipy.ndimage import uniform_filter1d
 e=uniform_filter1d(d*d,max(3,int(.06*fs)))
 med=np.median(e);mad=1.4826*np.median(abs(e-med))+1e-12
 p,_=signal.find_peaks(e,distance=int(.27*fs),prominence=max(3*mad,.12*np.percentile(e,95)))
 out=[]
 for q in p:
  lo=max(0,q-int(.06*fs));hi=min(len(z),q+int(.06*fs)+1)
  out.append(lo+int(np.argmax(abs(z[lo:hi]))))
 return np.unique(out)

def ensemble(X,fs,peaks,neighbors=False):
 """Offline ensemble/HF-neighbor median, leave-current-beat out.

Core ideas: ensemble subtraction and high-pass morphology neighborhoods.
Neither the published S-transform detector nor brMEGA's classifier, optimal
shrinkage and diffusion stages are implemented. All output labels say so.
Overlaps use a normalized smooth window to avoid simple double subtraction.
"""
 X=np.asarray(X,float);N,C=X.shape;pre=int(.12*fs);post=int(.42*fs)
 peaks=np.array([p for p in peaks if p>=pre and p+post<N],int)
 if len(peaks)<8:return X.copy()
 E=np.stack([X[p-pre:p+post] for p in peaks]);edge=max(2,int(.02*fs));u=np.linspace(0,1,pre+post)[None,:,None]
 E-=np.median(E[:,:edge],axis=1)[:,None,:]*(1-u)+np.median(E[:,-edge:],axis=1)[:,None,:]*u
 Z=bandpass(X,fs,8,40);pred=np.zeros_like(X);weight=np.zeros(N)
 taper=np.ones(pre+post);k=edge;taper[:k]=np.sin(np.linspace(0,np.pi/2,k))**2;taper[-k:]=taper[:k][::-1]
 for c in range(C):
  H=np.stack([Z[p-pre:p+post,c] for p in peaks]);D=cdist(H,H);np.fill_diagonal(D,np.inf)
  for i,p in enumerate(peaks):
   if neighbors:ids=np.argsort(D[i])[:min(100,len(peaks)-1)]
   else:ids=np.where((abs(peaks-peaks[i])<=15*fs)&(np.arange(len(peaks))!=i))[0]
   if len(ids)<4:ids=np.argsort(abs(peaks-peaks[i]))[1:min(31,len(peaks))]
   T=np.median(E[ids,:,c],axis=0)
   pred[p-pre:p+post,c]+=T*taper
 for p in peaks:weight[p-pre:p+post]+=taper
 # Averaging all overlapping estimates is an explicitly documented baseline
 # implementation choice, not the joint convolutional kernel fit.
 pred/=np.maximum(weight[:,None],1.)
 return X-pred
