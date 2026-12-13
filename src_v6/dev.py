import numpy as np
from src_v2.stack import matrix, choose
from src_v2.text_model import TextMix
from src_v3.slot_features import candidate_text
def materialize(data, bs, p, cached):
    X,Y,owner,raw,rank=matrix(data,bs,True,p)
    T=candidate_text(data,owner,raw,{})
    rows={i:cached[data.rows[i].row0] for i in np.unique(owner)}
    maps={i:{c["raw"]:c["score"] for c in r["candidates"]} for i,r in rows.items()}
    tail=[]
    for i,value in zip(owner,raw):
        row=rows[i]
        p=maps[i][value]
        null,other=row["null_probability"],row["other_probability"]
        best=max(maps[i].values())
        tail.append([p,null,other,p-best,p==best,
                     np.clip(np.log(max(p,1e-12))-np.log(max(null,1e-12)),-18,18),
                     np.clip(np.log(max(p,1e-12))-np.log(max(other,1e-12)),-18,18)])
    X=np.column_stack((X,tail))
    return X,Y,owner,raw,T,rank


def fit_head(d,mat,fit):
    X,Y,owner,raw,T,rank=mat
    take=fit[owner]
    weights=1./np.bincount(owner,minlength=len(d.y))[owner[take]]
    return TextMix().fit(X[take],Y[take],T[take],weights)


def score_head(d,mat,hold,head):
    X,Y,owner,raw,T,rank=mat
    use=hold[owner]
    p=head.predict_proba(X[use],T[use])[:,1] if use.any() else np.array([])
    return choose(len(d.y),owner[use],raw[use],p,d)
