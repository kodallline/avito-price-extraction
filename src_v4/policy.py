"""Fold-local threshold selection by exact match."""
import numpy as np
from src_v2.core import NONE, s


def scan(q,mass,positive,vi,active,v=None):
    where=np.flatnonzero(active)
    if not len(where):
        return 1.000001
    where=where[np.argsort(-q[where],kind="stable")]
    cut=np.flatnonzero(np.r_[q[where][:-1]!=q[where][1:],True])
    totals=np.bincount(vi,weights=positive,minlength=4)
    fv=np.zeros(len(cut))
    for st in range(4) if v is None else (v,):
        flag=vi[where]==st
        P=np.cumsum(flag)[cut]
        C=np.cumsum(mass[where]*flag)[cut]
        fv+=np.divide(2*C,P+totals[st],out=np.zeros(len(cut)),where=P+totals[st]>0)
    if fv.max()<=0:
        return 1.000001
    high=q[where][cut]
    lows=np.r_[q[where][cut[:-1]+1],0.]
    best=np.flatnonzero(np.isclose(fv,fv.max(),rtol=1e-12,atol=1e-12))
    k=best[np.argmax((high-lows)[best])]
    return float((high[k]+lows[k])/2)


def threshold(data,b,q,fit,smooth=False):
    b,q,positive,vi=b[fit],q[fit],data.t[fit],data.v[fit]
    available=b!=NONE
    exact=(b==data.y[fit])&positive
    if not smooth:
        return s.thresholds("shrink",q,available,exact,positive,vi)
    mass=.5*exact.astype(np.float64)+.5*q
    common=scan(q,mass,positive,vi,available)
    return [(common+scan(q,mass,positive,vi,available&(vi==v),v))/2 for v in range(4)]
