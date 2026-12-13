import re,joblib
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,average_precision_score
from threadpoolctl import threadpool_limits
from .core import avito, dump, snapshot
from pathlib import Path
import numpy as np
from .context import chat

def texts(d):
 out=[]
 for r in d.rows:
  t=r.vertical+' '+' '.join(('S 'if m.side else 'B ')+re.sub(r'\d+','NUM',avito.MASK.sub(' ',m.text))for m in r.messages)
  out.append(t if len(t)<=2000 else t[:1000]+' '+t[-1000:])
 return np.array(out,object)

def fit_predict(d,fit,test,path,context=True,mining=False):
 path=Path(path)
 if (path/'p.npy').exists():return np.load(path/'p.npy')
 from .train import provenance
 snapshot(path,{**provenance(d,fit,test),'stage':'R3','model':'presence','context':context,'mining':mining})
 t=texts(d);numeric=np.array([chat(r,c)for r,c in zip(d.rows,d.c)])if context else np.zeros((len(d.y),1))
 a=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=60000,sublinear_tf=True,dtype=np.float32)
 b=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,sublinear_tf=True,dtype=np.float32)
 xf=hstack([a.fit_transform(t[fit]),b.fit_transform(t[fit]),csr_matrix(numeric[fit])],format='csr');xt=hstack([a.transform(t[test]),b.transform(t[test]),csr_matrix(numeric[test])],format='csr')
 model=LogisticRegression(C=1,solver='liblinear',max_iter=300,random_state=42)
 with threadpool_limits(limits=4):model.fit(xf,d.t[fit]);p=model.predict_proba(xt)[:,1]
 joblib.dump((a,b,model,context),path/'model.joblib',compress=3);np.save(path/'p.npy',p)
 dump(path/'metrics.json',{'brier':brier_score_loss(d.t[test],p),'pr_auc':average_precision_score(d.t[test],p)})
 return p
