"""RuModernBERT with a six-layer frozen prefix or a frozen embedding table."""
import math
import os
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from src_v2.core import NONE,avito,dump,read,m,scores
from src_v4.frozen import load,segments,padded,rss,coords_fingerprint
from src_v4.pilot import masks
from .core import SEED, MODEL_TIME

REVISION=Path(__file__).resolve().parents[1]/"configs/rubert_modern.json"


def load_encoder(path):
    expected=read(REVISION)["sha256"]
    for p,v in expected.items():
        assert avito.digest(path/p)==v,p
    return load(path)


def frozen_prefix(base,ids,mask,depth):
    with torch.no_grad():
        h=base.embeddings(input_ids=ids)
        kw=masks(base,mask)
        for layer in base.layers[:12-depth]:
            h=layer(h,**kw)[0]
    return h


def prepared(entries,base,enc,tok,device,depth):
    samples={}
    windows=[]
    for row,fold,c in entries:
        samples[row.row0]=dict(states=[],spans=[],count=len(c))
        ws,_=segments([(row,fold,c)],enc)
        windows.extend((row.row0,w) for w in ws)
    windows.sort(key=lambda v:len(v[1]["ids"]))
    for i in range(0,len(windows),8):
        batch=windows[i:i+8]
        x,y=padded([w for _,w in batch],tok.pad_token_id)
        ids=torch.as_tensor(x,device=device)
        mask=torch.as_tensor(y,device=device)
        hs=frozen_prefix(base,ids,mask,depth).cpu() if depth==6 else ids.cpu()
        for j,(rid,w) in enumerate(batch):
            sample=samples[rid]
            sample["states"].append(hs[j,:len(w["ids"])].clone())
            sample["spans"].append([(int(c),torch.as_tensor(a),torch.as_tensor(b),
                 torch.as_tensor(s if s is not None else [],dtype=torch.long)) for c,a,b,s in w["spans"]])
    return samples


class Head(nn.Module):
    def __init__(self,base,depth):
        super().__init__()
        object.__setattr__(self,"mask_builder",base._update_attention_mask)
        self.layers=nn.ModuleList(list(base.layers[-depth:])).requires_grad_(True)
        self.norm=base.final_norm.requires_grad_(True)
        self.embeddings=base.embeddings.requires_grad_(False) if depth==12 else None
        self.depth=depth
        d=base.config.hidden_size
        self.slot=nn.Sequential(nn.LayerNorm(4*d),nn.Linear(4*d,128),nn.GELU(),nn.Dropout(.10),nn.Linear(128,1))
        self.special=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,48),nn.GELU(),nn.Linear(48,2))

    def encode(self,x,mask):
        at,sl=self.mask_builder(mask,output_attentions=False)
        pos=torch.arange(x.shape[1],device=x.device).unsqueeze(0)
        if self.embeddings is not None:
            with torch.no_grad():
                x=self.embeddings(input_ids=x)
        for layer in self.layers:
            x=layer(x,attention_mask=at,sliding_window_mask=sl,position_ids=pos)[0]
        return self.norm(x)

    def forward(self,items,device):
        ws=sorted([(i,state,spans) for i,entry in enumerate(items)
                   for state,spans in zip(entry["states"],entry["spans"])],key=lambda x:len(x[1]))
        values=defaultdict(list)
        cls=defaultdict(list)
        for a in range(0,len(ws),8):
            batch=ws[a:a+8]
            width=min(192,((max(len(s) for _,s,_ in batch)+15)//16)*16)
            sample=batch[0][1]
            x=torch.zeros((len(batch),width,*sample.shape[1:]),dtype=sample.dtype)
            mask=torch.zeros((len(batch),width),dtype=torch.bool)
            for j,(_,s,_) in enumerate(batch):
                x[j,:len(s)]=s
                mask[j,:len(s)]=True
            h=self.encode(x.to(device),mask.to(device))
            reps=[]
            key=[]
            for j,(owner,_,spans) in enumerate(batch):
                cls[owner].append(h[j,0])
                for c,aidx,bidx,sidx in spans:
                    speaker=h[j,sidx.to(device)].mean(0) if len(sidx) else torch.zeros_like(h[j,0])
                    reps.append(torch.cat((h[j,aidx.to(device)].mean(0),h[j,bidx.to(device)].mean(0),speaker,h[j,0])))
                    key.append((owner,c))
            if reps:
                for k,z in zip(key,self.slot(torch.stack(reps)).flatten()):
                    values[k].append(z)
        out=[]
        for j,item in enumerate(items):
            if not cls[j]:
                out.append(None)
                continue
            z=[]
            for i in range(item["count"]):
                w=values[j,i]
                z.append(torch.logsumexp(torch.stack(w),0)-math.log(len(w)) if w else
                         torch.full((),-50.,device=device))
            out.append(torch.cat((torch.stack(z),self.special(torch.stack(cls[j]).mean(0)))))
        return out


def optimizer(net):
    groups=[]
    named=[(net.slot,4e-4),(net.special,4e-4),(net.norm,2e-5)]
    named.extend((layer,2e-5*.85**(net.depth-1-i)) for i,layer in enumerate(net.layers))
    for module,rate in named:
        for decay in (True,False):
            ps=[p for n,p in module.named_parameters() if p.requires_grad and
                (not (n.endswith("bias") or "norm" in n.lower()))==decay]
            if ps:
                groups.append(dict(params=ps,lr=rate,weight_decay=.01 if decay else 0.))
    return torch.optim.AdamW(groups)


def target(entry,count):
    row,_,cs=entry
    return next((j for j,c in enumerate(cs) if c["raw"]==row.target),
                count+(row.target!=NONE))


def loss_for(pred,items,gold,normalizer):
    losses=[]
    for z,entry,item in zip(pred,gold,items):
        if z is not None:
            t=target(entry,item["count"])
            losses.append((torch.logsumexp(z,dim=0)-z[t])/normalizer)
    return torch.stack(losses).sum() if losses else None


class ModernWork:
    def __init__(self,depth,device,root,encoder):
        self.depth=depth
        self.device=device
        self.root=Path(root)/f"depth_{depth}_{device}"
        self.encoder=Path(encoder)
        self.sha=avito.digest(self.encoder/"model.safetensors")
        self.index={}
        self.loaded={}

    def folder(self,held):
        return self.root/"weights"/("hold_"+"_".join(map(str,held)))

    def prepare(self,d,folds,split=None):
        missing=set(folds)-set(self.index)
        if not missing:
            return
        tok,base,enc=load_encoder(self.encoder)
        base.to(self.device).eval()
        for k in sorted(missing,key=str):
            rows=[e for e in d.entries if e[1]==k]
            folder=self.root/("frozen" if split is None else f"frozen_{split}")/f"fold_{k}"
            folder.mkdir(parents=True,exist_ok=True)
            self.index[k]={}
            for a in range(0,len(rows),96):
                e=rows[a:a+96]
                out=folder/f"{a:05}.pt"
                cfg=dict(depth=self.depth,encoder_sha=self.sha,device=self.device,
                         coords=coords_fingerprint(e),tensor="float32 prefix6" if self.depth==6 else "int64 tokens")
                self.index[k].update({r.row0:out for r,_,_ in e})
                if out.exists() and out.with_suffix(".json").exists():
                    assert read(out.with_suffix(".json"))==cfg
                    continue
                sample=prepared(e,base,enc,tok,self.device,self.depth)
                tmp=out.with_suffix(".tmp")
                torch.save(sample,tmp)
                os.replace(tmp,out)
                dump(out.with_suffix(".json"),cfg)
                if rss()>3.5:
                    raise RuntimeError("V54 cache exceeds RSS budget")
        del base
        if self.device=="mps":
            torch.mps.empty_cache()

    def item(self,d,j):
        f=self.index[d.f[j]][int(d.ids[j])]
        if f not in self.loaded:
            if len(self.loaded)>=4:
                self.loaded.pop(next(iter(self.loaded)))
            # Scoring and fitting share this cache. Materialize normal tensors even
            # if the first reader is the inference-only scorer of an earlier fold.
            with torch.inference_mode(False):
                self.loaded[f]=torch.load(f,map_location="cpu",weights_only=True)
        return self.loaded[f][int(d.ids[j])]

    def new_model(self):
        torch.manual_seed(SEED)
        if self.device=="mps":
            torch.mps.manual_seed(SEED)
        _,base,_=load_encoder(self.encoder)
        return Head(base,self.depth).to(self.device)

    def fit(self,d,held):
        folder=self.folder(held)
        folder.mkdir(parents=True,exist_ok=True)
        file=folder/"model.pt"
        fit=~np.isin(d.f,held)&d.a
        cfg=dict(held=list(held),depth=self.depth,device=self.device,seed=SEED,encoder_sha=self.sha,
                 groups=sorted(set(d.group[fit].tolist())))
        if file.is_file() and (folder/"config.json").is_file():
            assert read(folder/"config.json")==cfg
            return file
        assert not np.intersect1d(d.group[fit],d.group[np.isin(d.f,held)]).size
        net=self.new_model().train()
        opt=optimizer(net)
        rng=np.random.default_rng(SEED)
        grouped=defaultdict(list)
        for i in np.flatnonzero(fit):
            grouped[self.index[d.f[i]][int(d.ids[i])]].append(i)
        blocks=[rng.permutation(x) for x in grouped.values()]
        rng.shuffle(blocks)
        order=np.concatenate(blocks)
        steps=math.ceil(len(order)/16)
        schedule=get_linear_schedule_with_warmup(opt,math.ceil(steps*.10),steps)
        resume=folder/"resume.pt"
        first=0
        if resume.exists():
            z=torch.load(resume,map_location="cpu",weights_only=True)
            assert z["cfg"]==cfg
            net.load_state_dict(z["model"])
            opt.load_state_dict(z["optimizer"])
            schedule.load_state_dict(z["scheduler"])
            torch.set_rng_state(z["rng"])
            if self.device=="mps":
                torch.mps.set_rng_state(z["mps_rng"].cpu())
            first=z["step"]
        start=time.monotonic()
        for j in range(first,steps):
            indices=order[j*16:(j+1)*16]
            opt.zero_grad(set_to_none=True)
            for a in range(0,len(indices),2):
                cur=indices[a:a+2]
                items=[self.item(d,i) for i in cur]
                loss=loss_for(net(items,self.device),items,[d.entries[i] for i in cur],len(indices))
                if loss is not None:
                    loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            if not bool(torch.isfinite(norm)):
                raise RuntimeError("Nonfinite ModernBERT gradient")
            opt.step()
            schedule.step()
            if (j+1)%100==0:
                now=time.monotonic()-start
                est=now/(j+1-first)*(steps-j-1)
                temp=resume.with_suffix(".tmp")
                torch.save(dict(cfg=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
                     scheduler=schedule.state_dict(),step=j+1,rng=torch.get_rng_state(),
                     mps_rng=torch.mps.get_rng_state() if self.device=="mps" else None),temp)
                os.replace(temp,resume)
                dump(folder/"runtime.json",dict(step=j+1,steps=steps,elapsed_seconds=now,eta_seconds=est,rss=rss()))
                print("V54",self.depth,"held",held,"step",j+1,"remaining seconds",round(est),flush=True)
                if rss()>4 or time.time()+est>MODEL_TIME:
                    raise RuntimeError("V54 stopped at checkpoint by time or memory")
        temp=file.with_suffix(".tmp")
        torch.save(net.state_dict(),temp)
        os.replace(temp,file)
        dump(folder/"config.json",cfg)
        return file

    @torch.inference_mode()
    def score(self,d,indices,weight):
        net=self.new_model().eval()
        net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
        for a in range(0,len(indices),8):
            ii=indices[a:a+8]
            rows=net([self.item(d,i) for i in ii],self.device)
            for j,z in zip(ii,rows):
                r=d.rows[j]
                p=z.softmax(0).cpu().numpy() if z is not None else np.array([1.,0.])
                cs=[]
                for q,c in zip(p[:-2],d.c[j]):
                    o=c["occurrences"][-1]
                    cs.append(dict(raw=c["raw"],score=float(q),**{k:o[k] for k in ("msg_idx","start","end")}))
                yield dict(row0=r.row0,chat_id=r.chat_id,vertical=r.vertical,split=r.split,
                     fold=int(d.f[j]) if d.f[j] is not None else None,candidates=cs,
                     null_probability=float(p[-2]),other_probability=float(p[-1]))

    def part(self,d,held,j):
        start=time.monotonic()
        self.prepare(d,[k for k in range(5) if k not in held or k==j])
        cached=time.monotonic()
        p=self.folder(held)/f"pred_{j}.jsonl.gz"
        if not p.exists():
            model=self.fit(d,held)
            fitted=time.monotonic()
            m.scores_file(p,self.score(d,np.flatnonzero(d.f==j),model))
            dump(self.folder(held)/f"timing_{j}.json",dict(cache_seconds=cached-start,
                 fit_seconds=fitted-cached,export_seconds=time.monotonic()-fitted))
        out=scores(p)
        assert set(out)==set(d.ids[d.f==j])
        return out

    def average(self,d,paths):
        parts=[{r["row0"]:r for r in self.score(d,np.arange(len(d.y)),p)} for p in paths]
        combined=m.average_scores(parts)
        for i,r in combined.items():
            for k in ("null_probability","other_probability"):
                r[k]=float(np.mean([z[i][k] for z in parts]))
        return combined
