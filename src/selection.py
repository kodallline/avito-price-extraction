"""Exact-match policy selection, validation and frozen inference."""
import csv
import io
import itertools

import numpy as np

from . import avito
from .modeling import V, NONE
from .candidates import eligible_amount

def csv_file(path, headers, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(headers)
    writer.writerows(rows)
    avito.write_atomic(path,stream.getvalue().encode())


def ranks(row, candidates):
    def position(c):
        return -c["msg_idx"],c["start"],c["raw"]
    base=sorted(row["candidates"],key=lambda c:(-c["score"],*position(c)))
    if len({c["score"] for c in base})==len(base):
        return base
    by_raw={c["raw"]:c["occurrences"] for c in candidates}
    final=[]
    for _,bucket in itertools.groupby(base,key=lambda c:c["score"]):
        tied=list(bucket)
        if len(tied)>1:
            comparable=[]
            for c in tied:
                occurrence=next((o for o in by_raw[c["raw"]]
                                 if (o["msg_idx"],o["start"],o["end"])==(c["msg_idx"],c["start"],c["end"])),None)
                comparable.append(eligible_amount(occurrence) if occurrence is not None else None)
            if all(comparable) and len({a[0] for a in comparable})==1:
                tied=[c for _,c in sorted(zip(comparable,tied),key=lambda x:(-x[0][1],*position(x[1])))]
        final.extend(tied)
    return final


def scan(q, available, exact, positives, vi, separate=None):
    keep = np.flatnonzero(available)
    if not len(keep):
        return 1.000001
    ix = keep[np.argsort(-q[keep],kind="stable")]
    cut = np.flatnonzero(np.r_[q[ix][:-1] != q[ix][1:], True])
    t = np.bincount(vi,weights=positives,minlength=4)
    scores = np.zeros(len(cut))
    axes = range(4) if separate is None else [separate]
    for v in axes:
        flags = vi[ix]==v
        p = np.cumsum(flags)[cut]
        c = np.cumsum(flags&exact[ix])[cut]
        scores += 2*c/np.maximum(p+t[v],1)
    maximum = scores.max()
    if maximum<=0:
        return 1.000001
    possible = np.flatnonzero(scores==maximum)
    hi = q[ix[cut[possible]]]
    last = cut[possible]==len(ix)-1
    lo = q[ix[np.minimum(cut[possible]+1,len(ix)-1)]].copy()
    lo[last]=0.0
    center = (hi+lo)/2
    choice = np.lexsort((center,hi-lo))[-1]
    return -1e-6 if last[choice] else float(center[choice])


def thresholds(method,q,a,b,t,vi):
    if method=="fixed":
        return [.5]*4
    general = scan(q,a,b,t,vi)
    if method=="global":
        return [general]*4
    values = [scan(q[vi==v],a[vi==v],b[vi==v],t[vi==v],vi[vi==v],v) for v in range(4)]
    return values if method=="separate" else [(general+x)/2 for x in values]


def numeric_metrics(pred, y, vi):
    report = {}
    for idx,v in enumerate(V):
        a,b = pred[vi==idx], y[vi==idx]
        p,t = int(sum(a!=NONE)),int(sum(b!=NONE))
        c,wrong = int(sum((a==b)&(a!=NONE))),int(sum((a!=b)&(a!=NONE)&(b!=NONE)))
        report[v] = {"n":len(a),"P":p,"T":t,"C":c,"wrong":wrong,"FP0":p-c-wrong,"FN0":t-c-wrong,
                     "precision":c/p if p else None,"recall":c/t if t else None,
                     "f1":2*c/(p+t) if p+t else 0.,"undefined":p+t==0}
    return {"by_vertical":report,"macro_f1":sum(report[v]["f1"] for v in V)/4}


def arrays(entries):
    rows,k,candidates = zip(*entries)
    return (rows,np.array(k),candidates,np.array([r.target for r in rows],dtype=object),
            np.array([V.index(r.vertical) for r in rows]),[r.row0 for r in rows])
