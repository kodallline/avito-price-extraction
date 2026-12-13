"""Label-free contextual span features from official RuModernBERT-small."""
import hashlib
import resource
import sys

import numpy as np
from transformers import AutoConfig,AutoModel,AutoTokenizer

from src_v3.qa_windows import WindowEncoder,VERTICAL



def rss():
    divisor=1024**3 if sys.platform=="darwin" else 1024**2
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/divisor


def load(path):
    tok=AutoTokenizer.from_pretrained(path,use_fast=True,trust_remote_code=False,local_files_only=True)
    assert tok.is_fast
    cfg=AutoConfig.from_pretrained(path,trust_remote_code=False,local_files_only=True)
    cfg.reference_compile=False
    model=AutoModel.from_pretrained(path,config=cfg,trust_remote_code=False,local_files_only=True,
                                   use_safetensors=True,attn_implementation="eager").eval().requires_grad_(False)
    enc=WindowEncoder(tok)
    enc.prefixes=tuple((tok.cls_token_id,*tok(v,add_special_tokens=False)["input_ids"],tok.sep_token_id)
                       for v in VERTICAL)
    return tok,model,enc


def segments(entries,encoder):
    """Select the most central window for each original buyer occurrence."""
    chunks=[]
    candidate_count=0
    for i,(row,_,cs) in enumerate(entries):
        if not cs:
            continue
        example=encoder(row)
        windows=[]
        for wi,(ids,table) in enumerate(zip(example.tokens,example.token_maps)):
            maps={j:np.flatnonzero(table[:,0]==j) for j in np.unique(table[:,0]) if j>=0}
            windows.append(dict(ids=ids,table=table,maps=maps,spans=[]))
        before=[]
        previous=-1
        for j,msg in enumerate(row.messages):
            before.append(previous)
            if msg.side:
                previous=j
        for pos,c in enumerate(cs):
            at=candidate_count+pos
            for occ in c["occurrences"]:
                j,a,b=(occ[k] for k in ("msg_idx","start","end"))
                best=None
                for wi,w in enumerate(windows):
                    side=w["maps"].get(j)
                    if side is None:
                        continue
                    indices=w["table"][side]
                    hit=side[(indices[:,2]<b)&(indices[:,3]>a)]
                    if len(hit)==0 or w["table"][hit[0],2]>a or w["table"][hit[-1],3]<b:
                        continue
                    distance=min(int(hit[0]),len(w["ids"])-int(hit[-1])-1)
                    if best is None or distance>best[0]:
                        best=(distance,wi,hit)
                if best is not None:
                    _,wi,hit=best
                    win=windows[wi]
                    win["spans"].append((at,hit,win["maps"][j],win["maps"].get(before[j])))
        candidate_count+=len(cs)
        chunks.extend(w for w in windows if w["spans"])
    return chunks,candidate_count


def padded(ws,pad):
    width=max(32,((max(len(w["ids"]) for w in ws)+31)//32)*32)
    ids=np.array([(*w["ids"],*([pad]*(width-len(w["ids"])))) for w in ws],np.int64)
    mask=np.array([[i<len(w["ids"]) for i in range(width)] for w in ws],np.bool_)
    return ids,mask


def coords_fingerprint(entries):
    h=hashlib.sha256()
    for row,_,cs in entries:
        for c in cs:
            token=(row.row0,c["raw"],tuple((o["msg_idx"],o["start"],o["end"]) for o in c["occurrences"]))
            h.update(repr(token).encode())
    return h.hexdigest()
