"""Top-3 OOF stack with outer-fold exclusion of all learned dependencies."""
from .core import NONE, s
import numpy as np
from .context import candidate,pair,chat
from .negotiation import eligible

def matrix(d,bs,semantics=True,presence=None):
 rank=d.ranked(bs,(.5,.5,0));X=[];Y=[];owner=[];raw=[]
 for j,(r,_,cc)in enumerate(d.entries):
  dd={c['raw']:c for c in cc};maps=[{c['raw']:c['score']for c in b[r.row0]['candidates']}for b in bs]
  tops=[max(a,key=a.get)if a else NONE for a in maps];vals=[sorted(a.values(),reverse=True)for a in maps]
  for slot,c in enumerate(rank[j][:3]):
   s0=np.array([a[c['raw']]for a in maps]);gap=[a[0]-a[1]if len(a)>1 else (a[0]if a else 0)for a in vals]
   x=np.r_[s0,np.log(np.clip(s0,1e-6,1-1e-6)/(1-np.clip(s0,1e-6,1-1e-6))),gap,[t==c['raw']for t in tops],bs[0][r.row0].get('null_probability',0),np.log1p(len(cc)),slot/2,np.eye(4)[d.v[j]],eligible(rank[j],cc)]
   if len(bs)>3:x=np.r_[x,bs[3][r.row0].get('null_probability',0.)]
   if presence is not None:x=np.r_[x,presence[j]]
   if semantics:
    other=[z for z in rank[j][:3]if z['raw']!=c['raw']];pp=[pair(dd[c['raw']],dd[z['raw']])for z in other]
    x=np.r_[x,candidate(r,dd[c['raw']]),chat(r,cc),np.mean(pp,axis=0)if pp else np.zeros(8)]
   X.append(x);Y.append(c['raw']==r.target);owner.append(j);raw.append(c['raw'])
 return np.array(X),np.array(Y),np.array(owner,dtype=np.intp),np.array(raw,object),rank


def choose(n,owner,raw,p,d=None):
 b=np.full(n,NONE,object);q=np.zeros(n)
 for z,(j,r)in enumerate(zip(owner,raw)):
  if b[j]==NONE or p[z]>q[j]:b[j]=r;q[j]=p[z]
 if d is not None and len(owner):
  tied=np.bincount(owner[p==q[owner]],minlength=n)>1
  for j in np.flatnonzero(tied):
   options={c['raw']:c for c in d.c[j]};items=[]
   for z in np.flatnonzero((owner==j)&(p==q[owner])):
    o=options[raw[z]]['occurrences'][-1];items.append(dict(raw=raw[z],score=float(p[z]),**{key:o[key]for key in ('msg_idx','start','end')}))
   b[j]=s.ranks({'candidates':items},d.c[j])[0]['raw']
 return b,q
