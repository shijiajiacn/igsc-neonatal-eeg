"""Intercept-adjusted beatwise gains. Last two axes are time and lead."""
import numpy as np

def center_template(template):
    return template - np.mean(template, axis=0, keepdims=True)

def broadband_gain(epoch, template):
    tc = center_template(template)
    yc = epoch - np.mean(epoch, axis=-2, keepdims=True)
    energy = np.sum(tc*tc, axis=0)
    numerator = np.sum(yc*tc, axis=-2)
    slope = np.divide(numerator, energy, out=np.zeros_like(numerator, dtype=float), where=energy>1e-12)
    return np.clip(slope, 0, 10)

def verify():
    rng=np.random.default_rng(37)
    t=rng.normal(4,2,(137,4));gain=np.array([0.4,1.,2.,6.])
    y=t*gain+np.array([8.,2.,-3.,55.])
    assert np.allclose(broadband_gain(y,t),gain)
    assert np.allclose(broadband_gain(np.stack([y,y]),t+10),[gain,gain])
    assert not np.any(broadband_gain(y,np.ones_like(t)))
    for c in range(4):
        design=np.column_stack([np.ones(137),t[:,c]])
        assert np.isclose(np.linalg.lstsq(design,y[:,c],rcond=None)[0][1],gain[c])
if __name__=="__main__": verify()
