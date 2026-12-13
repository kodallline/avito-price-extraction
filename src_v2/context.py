"""Role-aware local events. Features use only text and candidate coordinates."""
import re,math
import numpy as np
from .negotiation import money
EVENTS={
 'sell':r'прода[юм]|продать|продам|отдам|сдать|выкуп|принимаете|оценить',
 'buy':r'куплю|заберу|забрать|возьму|готов|предлож|на руки',
 'ask':r'бюджет|сумм|сколько|готовы|предлож|какая цен|за какую',
 'quote':r'купил|покупал|брал|предложили|наш[её]л|в объявлен|вы писали|говорил|сказал|на авито|у друг|в прошл|оценка',
 'neg':r'дорого|нету|лишн|не интересно|неинтересно|не надо|не готов|не могу|не хватает|не устро|нет денег',
 'budget':r'бюджет|максимум|на руках|рассчитыва|потолок|готов заплат|могу предлож|до ',
 'agree':r'соглас|давай|под[оъ]ед|заберу|возьму|пойд[её]т|устраивает',
 'extra':r'доплат|обмен|скидк|доставк|сч[её]тчик|залог|кредит|коммун|жк[ху]',
 'unit':r'за (?:час|метр|куб|кг|штук|вс[её])|в месяц|в сутки|итого|в общем|получается',
 'dimension':r'\d\s*(?:см|мм|кг|час|шт|метр|км|кв|лет|мин|м2|м²|[%×])',
}
PAT={k:re.compile(v,re.I)for k,v in EVENTS.items()}
def flags(text):return np.array([bool(p.search(text))for p in PAT.values()],float)
def clause(text,start,end):
 # Delimit decimal punctuation only when it is not between digits.
 cuts=[0]+[m.end()for m in re.finditer(r'[!?;\n]|(?<!\d)[.,]|[.,](?!\d)',text)]+[len(text)]
 lo=max((a for a in cuts if a<=start),default=0);hi=min((a for a in cuts if a>=end),default=len(text))
 return text[max(lo,start-65):min(hi,end+65)]
def occurrence(row,raw,o):
 i=o['msg_idx'];msg=row.messages[i].text;before=next((m.text for m in row.messages[:i][::-1]if m.side),'');after=next((m.text for m in row.messages[i+1:]if m.side),'')
 prevb=next((m.text for m in row.messages[:i][::-1]if not m.side),'');nextb=next((m.text for m in row.messages[i+1:]if not m.side),'')
 local=flags(clause(msg,o['start'],o['end']));prior=flags(before);aft=flags(after)
 quote=bool(re.search(r'(?<!\d)'+re.escape(raw)+r'(?!\d)',before,re.I))
 return np.r_[local,prior,aft,flags(prevb),flags(nextb),local*prior,local*aft,quote,i/max(1,len(row.messages)-1),o['start']/max(1,len(msg)),len(raw)/32,o['unknown_scale'],o['currency']is not None,*[float(f in o['flags']) for f in ('date','year_like','time','dimension','phone','rate','discount','exchange','range_upper','range_lower','suffix_inside_word','offer')]]
def candidate(row,c):
 x=np.array([occurrence(row,c['raw'],o)for o in c['occurrences']]);return np.r_[x[0],x[-1],x.min(0),x.max(0),np.log1p(len(x))]
def chat(row,cc):
 b=' '.join(m.text for m in row.messages if not m.side);ss=' '.join(m.text for m in row.messages if m.side)
 f=np.r_[flags(b),flags(ss),flags(b)*flags(ss),np.log1p([len(row.messages),len(b),len(ss),len(cc),sum(len(c['occurrences'])for c in cc)]),np.eye(4)[['Goods','Transport','Realty','Services'].index(row.vertical)]]
 return np.r_[f,f*float(row.vertical=='Services')]
def pair(a,b):
 x,y=money(a['occurrences']),money(b['occurrences']);ma=[o['msg_idx']for o in a['occurrences']];mb=[o['msg_idx']for o in b['occurrences']]
 ok=x is not None and y is not None
 ratio=np.clip(math.log(y/x),-12,12)if ok else 0.
 return [ok,ratio,min(mb)-max(ma),max(mb)-min(ma),max(ma)<min(mb),max(mb)<min(ma),any(i==j for i in ma for j in mb),a['raw'].rstrip('.')==b['raw'].rstrip('.')]
