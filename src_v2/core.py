"""Train-only aligned data and reproducible evaluation for cycle two."""
from pathlib import Path
import gzip, json, shutil, sys
import numpy as np
from src import avito,modeling as m,selection as s
NONE=m.NONE; V=m.V

def dump(p,x):m.dump_json(Path(p),x)
def read(p):return m.read_json(Path(p))
def scores(p):
 out={}
 with gzip.open(p,'rt') as f:
  for r in map(json.loads,f):
   assert r['row0'] not in out,'duplicate scoring key'
   assert len({c['raw'] for c in r['candidates']})==len(r['candidates'])
   assert all(c['raw'] and np.isfinite(c['score']) for c in r['candidates'])
   out[r['row0']]=r
 return out


def snapshot(path,config):
 path=Path(path);path.mkdir(parents=True,exist_ok=True)
 hs={str(p):avito.digest(p) for p in Path('src_v2').glob('*.py')}
 for p in Path('src_v2').glob('*.py'):
  out=path/'source'/p.name;out.parent.mkdir(exist_ok=True);shutil.copy2(p,out)
 dump(path/'config.json',{**config,'source':hs,'python':sys.version,'split_sha256':avito.digest(m.ARTIFACTS/'split_v1.csv')})

class Data:
 def align(self,branches):
  for b in branches:
   assert set(b)==set(self.ids)
   for r,fold,cc in self.entries:
    x=b[r.row0];assert (x['chat_id'],x['vertical'],x['split'])==(r.chat_id,r.vertical,r.split)
    if r.split=='train':assert x['fold']==fold
    assert {c['raw'] for c in x['candidates']}=={c['raw'] for c in cc}
    for c in x['candidates']:
     msg=r.messages[c['msg_idx']];assert not msg.side and msg.text[c['start']:c['end']]==c['raw']
 def ranked(self,branches,w=(.5,0,.5,0)):
  out=[]
  for j,(r,_,cc) in enumerate(self.entries):
   ww=np.array(w[self.v[j]] if np.ndim(w)==2 else w);items={}
   for b,weight in zip(branches,ww):
    for c in b[r.row0]['candidates']:
     if c['raw'] not in items:items[c['raw']]={**c,'score':0.}
     items[c['raw']]['score']+=float(weight)*c['score']
   out.append(s.ranks({'candidates':list(items.values())},cc))
  return out

def decide(d,b,q,theta):return np.where((b!=NONE)&(q>=np.asarray(theta)[d.v]),b,NONE)
