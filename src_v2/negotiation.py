BAD={'suffix_inside_word','dimension','time','year_like','date','rate','phone'}
def money(occ):
 vals=set()
 for o in occ:
  if set(o['flags'])&BAD or len(o['values'])!=1 or o['currency'] not in (None,'RUB') or o['confidence']=='ambiguous':continue
  x=float(o['values'][0])
  if x>0:vals.add(x)
 return next(iter(vals)) if len(vals)==1 else None

def eligible(rank,cc):
 if len(rank)<2:return False
 a,b=rank[:2];dd={c['raw']:c['occurrences']for c in cc};aa,bb=dd[a['raw']],dd[b['raw']];x,y=money(aa),money(bb)
 return bool(x and y and max(o['msg_idx']for o in aa)<min(o['msg_idx']for o in bb) and 1<y/x<=1.5 and a['score']-b['score']<=.25)
