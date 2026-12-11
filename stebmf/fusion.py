"""Fit a bounded monotone gain-transfer weight using training quadratic risks."""
import numpy as np
from scipy.optimize import minimize

def feature(q):
    return np.sqrt(np.clip(q, 0., 1.))

def basis(x):
    return np.column_stack((np.maximum(1-2*x, 0), 1-np.abs(2*x-1), np.maximum(2*x-1, 0)))

def fit(rows):
    a,b,c=np.array([[r[k] for k in ('a','b','c')] for r in rows]).T
    scale=np.maximum(2*c+a-2*b, 1e-15)
    A=a/scale
    B=b/scale
    x=feature(np.array([r['Q'] for r in rows]))
    X=basis(x)
    const=float(np.clip(B.sum()/A.sum(),0,1)) if A.sum()>0 else .5
    def loss(v):
        w=X@v
        return np.mean(A*w*w-2*B*w)
    def grad(v):
        return 2*X.T@(A*(X@v)-B)/len(x)
    sol=minimize(loss, np.full(3,const), jac=grad, method='SLSQP', bounds=[(0,1)]*3,
                 constraints=[dict(type='ineq',fun=lambda v: np.diff(v))],
                 options=dict(ftol=1e-13,maxiter=300))
    if not sol.success: raise RuntimeError(sol.message)
    assert loss(sol.x)<=loss(np.full(3,const))+1e-9
    candidates=np.r_[-1., (np.unique(x)[:-1]+np.unique(x)[1:])/2, 2.]
    gains=[np.sum((A-2*B)*(x>v)) for v in candidates]
    return dict(nodes=[0,.5,1],weights=sol.x.tolist(),constant=const,hard_threshold=float(candidates[np.argmin(gains)]))

def weight(q, model):
    return np.interp(feature(q),model['nodes'],model['weights'])

def risk(row,w):
    return max(row['c']-2*w*row['b']+w*w*row['a'],1e-20)

def er(row,w):
    return -10*np.log10(risk(row,w))

