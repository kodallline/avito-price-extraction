"""Tiny Russian BERT with one listwise span decision per dialogue."""
from collections import defaultdict
import math
from pathlib import Path
import random
import resource
import sys

import torch
from torch import nn
from transformers import AutoModel

from .candidates import masked_text
from .modeling import V

ENCODER = Path("encoder")
VERTICAL = ("товары", "транспорт", "недвижимость", "услуги")
WIDTH = 192
OVERLAP = 64


def encode_examples(entries, tokenizer):
    prefixes = [tokenizer(t,add_special_tokens=False)["input_ids"] for t in VERTICAL]
    roles = [tokenizer(t,add_special_tokens=False)["input_ids"] for t in ("Покупатель:","Продавец:")]
    start_id,end_id = tokenizer.cls_token_id,tokenizer.sep_token_id
    for row,fold,candidates in entries:
        if not candidates:
            yield row,fold,candidates,[],[],0
            continue
        encoded=tokenizer([masked_text(m.text) for m in row.messages],add_special_tokens=False,
                          return_offsets_mapping=True,verbose=False)
        context=[]
        bounds=[]
        for i,msg in enumerate(row.messages):
            role=roles[msg.side]
            context.extend(role)
            bounds.append((len(context),role))
            context.extend(encoded["input_ids"][i])
        prefix=[start_id,*prefixes[V.index(row.vertical)],end_id]
        # Reserve room to repeat the role when an overlapping window starts inside a message.
        body=WIDTH-len(prefix)-max(map(len,roles))-1
        windows={}
        occurrences=[]
        missing=0
        for j,candidate in enumerate(candidates):
            for o in candidate["occurrences"]:
                i=o["msg_idx"]
                offsets=encoded["offset_mapping"][i]
                location=[k for k,(a,b) in enumerate(offsets) if a<o["end"] and b>o["start"]]
                if not location or location[-1]-location[0]>=body:
                    missing+=1
                    continue
                pos,role=bounds[i]
                left,right=pos+location[0],pos+location[-1]
                stride=body-OVERLAP
                last_start=max(0,len(context)-body)
                possible={min(last_start,k*stride) for k in range(max(0,(right-body+1)//stride),left//stride+1)}
                possible.add(last_start)
                legal=[k for k in possible if k<=left<=right<k+body]
                window_start=max(legal,key=lambda k:(min(left-k,k+body-right-1),-k)) if legal else max(
                    0,min(last_start,(left+right-body)//2))
                if window_start not in windows:
                    role_at_start=next((r for p,r in reversed(bounds) if p-len(r)<=window_start),roles[0])
                    tokens=[*prefix,*role_at_start,*context[window_start:window_start+body],end_id]
                    windows[window_start]=(len(windows),tokens,len(prefix)+len(role_at_start))
                w,_,shift=windows[window_start]
                a,b=left-window_start+shift,right-window_start+shift
                shape=[(o["start"]-offsets[location[0]][0])/10,
                       (offsets[location[-1]][1]-o["end"])/10,
                       min(32,len(candidate["raw"]))/32,min(12,o["digits"])/12,
                       i/max(1,len(row.messages)-1),o["buyer_relative_rank"] or 0.,
                       float(o["currency"] is not None),float(o["unknown_scale"]),
                       raw_suffix(o),float(candidate["raw"].endswith(".")),
                       float(candidate["raw"][-1].isdigit()),"range_upper" in o["flags"],
                       "suffix_inside_word" in o["flags"], "offer" in o["flags"]]
                occurrences.append((j,w,a,b,shape))
        yield row,fold,candidates,[v[1] for v in windows.values()],occurrences,missing


def raw_suffix(occurrence):
    return min(24,len(occurrence["suffix"]))/24


class SpanModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(ENCODER,local_files_only=True,trust_remote_code=False,
                                              use_safetensors=True,attn_implementation="eager")
        self.encoder.embeddings.requires_grad_(False)
        dim=self.encoder.config.hidden_size
        self.width=nn.Embedding(33,16)
        self.head=nn.Sequential(nn.Linear(dim*4+16+14,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,1))

    def forward(self,batch,device):
        windows=[]
        occurrences=[]
        for e in batch:
            indexes=[(j,w+len(windows),a,b,s) for j,w,a,b,s in e[4]]
            windows.extend(e[3])
            occurrences.append(indexes)
        if not windows:
            return [None]*len(batch)
        # Sort windows by length to reduce padding, then restore the original index.
        order=sorted(range(len(windows)),key=lambda i:len(windows[i]))
        spans_by_window=defaultdict(list)
        for group,spans in enumerate(occurrences):
            for j,w,a,b,shape in spans:
                spans_by_window[w].append((group,j,a,b,shape))
        scored=defaultdict(list)
        for base in range(0,len(order),8):
            ws=order[base:base+8]
            length=max(len(windows[w]) for w in ws)
            ids=torch.tensor([windows[w]+[0]*(length-len(windows[w])) for w in ws],device=device)
            h=self.encoder(ids,attention_mask=ids.ne(0)).last_hidden_state
            parts=[(i,*x) for i,w in enumerate(ws) for x in spans_by_window[w]]
            ii,gg,jj,aa,bb,shapes=zip(*parts)
            ix=torch.tensor(ii,device=device)
            a,b=torch.tensor(aa,device=device),torch.tensor(bb,device=device)
            prefix_h=torch.nn.functional.pad(h.cumsum(dim=1),(0,0,1,0))
            mean_span=(prefix_h[ix,b+1]-prefix_h[ix,a])/(b-a+1).unsqueeze(-1)
            pooled=torch.cat((h[ix,a],h[ix,b],mean_span,
                              h[ix,0],self.width((b-a+1).clamp(max=32)),
                              torch.tensor(shapes,dtype=torch.float32,device=device)),dim=-1)
            for g,j,value in zip(gg,jj,self.head(pooled).flatten().unbind()):
                scored[g,j].append(value)
        out=[]
        for i,example in enumerate(batch):
            if not example[3]:
                out.append(None)
                continue
            logits=[torch.logsumexp(torch.stack(scored[i,j]),0)-math.log(len(scored[i,j]))
                    if scored[i,j] else torch.full((),-100.,device=device) for j in range(len(example[2]))]
            out.append(torch.stack([torch.zeros((),device=device),*logits]))
        return out


def batch_order(examples,seed):
    rng=random.Random(seed)
    order=sorted(range(len(examples)), key=lambda j:max(map(len,examples[j][3])))
    batches=[]
    for i in range(0,len(order),256):
        block=order[i:i+256]
        rng.shuffle(block)
        batches.extend(block[j:j+16] for j in range(0,len(block),16))
    rng.shuffle(batches)
    return batches


def write_predictions(model,examples,device):
    model.eval()
    with torch.no_grad():
        for start in range(0,len(examples),16):
            batch=examples[start:start+16]
            for e,out in zip(batch,model(batch,device)):
                row,fold,candidates=e[:3]
                predictions=[]
                if out is not None:
                    probs=torch.softmax(out,0).cpu().tolist()
                    logits=out.cpu().tolist()
                    supported={o[0] for o in e[4]}
                    for j,(candidate,z,p) in enumerate(zip(candidates,logits[1:],probs[1:])):
                        if j not in supported:
                            continue
                        o=candidate["occurrences"][-1]
                        predictions.append({"raw":candidate["raw"],"score":p,"logit":z,
                                            **{k:o[k] for k in ("msg_idx","start","end")}})
                yield {"split":row.split,"row0":row.row0,"chat_id":row.chat_id,"vertical":row.vertical,
                       "fold":fold,"candidates":predictions,
                       "null_score":0.0,"null_probability":probs[0] if out is not None else 1.0}


def optimizer_for(model):
    groups=[]
    for prefix,lr in (("encoder",3e-5),("",5e-4)):
        for decay in (0.,.01):
            parameters=[p for n,p in model.named_parameters() if p.requires_grad
                        and n.startswith("encoder")==bool(prefix)
                        and (0. if n.endswith("bias") or "LayerNorm" in n else .01)==decay]
            if parameters:
                groups.append({"params":parameters,"lr":lr,"weight_decay":decay})
    return torch.optim.AdamW(groups)


def peak_memory():
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/divisor
