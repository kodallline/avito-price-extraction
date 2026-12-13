"""Explicit fit/predict folds. Never reads val or test."""
import math,time,random,resource
import numpy as np
from threadpoolctl import threadpool_limits
from .core import NONE, dump, m, read, scores, snapshot
from pathlib import Path

def provenance(d,fit,predict):
 assert not set(d.group[fit])&set(d.group[predict])
 return {'fit_folds':sorted(set(d.f[fit].tolist())),'predict_folds':sorted(set(d.f[predict].tolist())),'fit_groups':sorted(set(d.group[fit].tolist())),'predict_groups':sorted(set(d.group[predict].tolist()))}

class Trainers:
 def __init__(self,d):self.d=d;self.prep={};self.encoded=None
 def classic(self,model,fit,predict,path,save=False):
  from src import modeling as m
  import joblib
  if model not in self.prep:self.prep[model]=m.prepare(self.d.entries,model,True)
  data=self.prep[model];bundle=m.new_bundle(model);folds=data[-1];ix=np.flatnonzero(np.isin(folds,self.d.f[fit])&(data[4]>0))
  with threadpool_limits(limits=4):
   x=m.transform(data,bundle,ix,True);bundle[-1].fit(x,data[3][ix],sample_weight=data[4][ix]);del x
   allowed=set(self.d.ids[predict]);out={r['row0']:r for r in m.scored_rows(data,bundle) if r['row0'] in allowed}
  if save:joblib.dump(bundle,path/'model.joblib',compress=3)
  return out
 def span(self,fit,predict,path,seed=42,epochs=2,save=False,device="cpu"):
  import torch
  from src import span_model as sm
  from transformers import AutoTokenizer,get_linear_schedule_with_warmup
  torch.set_num_threads(4);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
  if self.encoded is None:
   tok=AutoTokenizer.from_pretrained(sm.ENCODER,local_files_only=True,trust_remote_code=False,use_fast=True)
   self.encoded=list(sm.encode_examples(self.d.entries,tok))
  model=sm.SpanModel().to(device);opt=sm.optimizer_for(model);fitting=[];truth=[]
  for j,e in enumerate(self.encoded):
   if not fit[j]or not e[3]:continue
   hits=[c for c in {o[0]for o in e[4]}if e[2][c]['raw']==e[0].target]
   if e[0].target==NONE or hits:fitting.append(e);truth.append(1+hits[0]if hits else 0)
  orders=[sm.batch_order(fitting,seed+ep)for ep in range(epochs)];total=sum(map(len,orders));scheduler=get_linear_schedule_with_warmup(opt,math.ceil(total*.1),total);start=time.monotonic();curve=[];loss_sum=0.;epoch_steps=0;ends=set(np.cumsum([len(o)for o in orders]).tolist())
  for step,ids in enumerate((b for order in orders for b in order),1):
   model.train();opt.zero_grad();loss_total=0.
   for off in range(0,len(ids),4):
    part=ids[off:off+4];out=model([fitting[j]for j in part],device);loss=sum(torch.logsumexp(z,0)-z[truth[j]]for z,j in zip(out,part))/len(ids)
    assert torch.isfinite(loss);loss.backward();loss_total+=float(loss.detach())
   torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();scheduler.step();loss_sum+=loss_total;epoch_steps+=1
   if step in ends:curve.append(loss_sum/epoch_steps);loss_sum=0.;epoch_steps=0
   if step%100==0:
    rss=sm.peak_memory();estimate=(time.monotonic()-start)*total/step
    print(path.name,step,total,'estimated_s',round(estimate),'rss',round(rss,2),flush=True)
    if rss>4:raise RuntimeError('budget exceeded')
  dump(path/'training_curve.json',{'mean_loss_by_epoch':curve})
  if save:torch.save(model.state_dict(),path/'model.pt')
  return {r['row0']:r for r in sm.write_predictions(model,[e for j,e in enumerate(self.encoded)if predict[j]],device)}
 def fit(self,name,fit,predict,path,save=False,seed=42,epochs=2,device="cpu"):
  path=Path(path);cfg=provenance(self.d,fit,predict);cfg.update(model=name,seed=seed,epochs=epochs,device=device)
  if (path/'scores.jsonl.gz').exists():
   prior=read(path/'config.json');assert all(prior[k]==v for k,v in cfg.items());return scores(path/'scores.jsonl.gz')
  snapshot(path,cfg);start=time.monotonic()
  out=self.span(fit,predict,path,seed,epochs,save,device)if name=='span'else self.classic(name,fit,predict,path,save)
  assert set(out)==set(self.d.ids[predict]);m.scores_file(path/'scores.jsonl.gz',(out[i]for i in sorted(out)))
  dump(path/'runtime.json',{'seconds':time.monotonic()-start,'rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**3})
  print('trained',name,path,round(time.monotonic()-start,1),flush=True);return out
