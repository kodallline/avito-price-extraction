"""Token windows and a compact stripe of legal buyer spans."""
from dataclasses import dataclass
from bisect import bisect_right

import numpy as np

from src.avito import MASK, VERTICALS
from src.candidates import masked_text

WIDTH = 192
OVERLAP = 64
MAX_SPAN = 16
VERTICAL = ("товары", "транспорт", "недвижимость", "услуги")


@dataclass
class Encoded:
    tokens: tuple
    token_maps: tuple
    start: np.ndarray
    end: np.ndarray
    log_count: np.ndarray
    group: np.ndarray
    coords: np.ndarray

    def gold_groups(self, row):
        if row.target is None or row.target == "NONE":
            return None
        found = np.zeros(len(self.coords),bool)
        for i,message in enumerate(row.messages):
            if message.side:
                continue
            a = message.text.find(row.target)
            while a >= 0:
                found |= ((self.coords[:,0] == i) & (self.coords[:,1] == a) &
                          (self.coords[:,2] == a+len(row.target)))
                a = message.text.find(row.target,a+1)
        return found


def legal_pairs(text, offsets):
    """Index starts/ends of legal 1..16-token spans in one message."""
    offset = np.asarray(offsets,dtype=np.int32).reshape(-1,2)
    if not len(offset):
        return np.empty((0,2),np.int32)
    positions, delta = np.meshgrid(np.arange(len(offset)), np.arange(MAX_SPAN),indexing="ij")
    endings = positions+delta
    on = endings < len(offset)
    i,j = positions[on],endings[on]
    a,b = offset[i,0],offset[j,1]
    validity = (offset[:,0] < offset[:,1])
    invalid = np.r_[0,np.cumsum(~validity)]
    valid = (a < b) & (b-a <= 64) & (invalid[j+1] == invalid[i])
    if not text:
        return np.empty((0,2),np.int32)
    whitespace = np.array([x.isspace() for x in text])
    digits = np.r_[False,[x.isdigit() for x in text],False]
    masks = np.zeros(len(text)+1,np.int32)
    for match in MASK.finditer(text):
        masks[match.start():match.end()] = 1
    masks = np.r_[0,np.cumsum(masks)]
    valid &= (masks[b] == masks[a])
    valid &= ~(whitespace[np.minimum(a,len(text)-1)] | whitespace[np.maximum(b-1,0)])
    questions = np.array([x == "?" for x in text])
    valid &= ~questions[np.maximum(b-1,0)]
    valid &= ~(digits[a] & digits[a+1]) & ~(digits[b] & digits[b+1])
    return np.column_stack((i[valid],j[valid])).astype(np.int32,copy=False)


class WindowEncoder:
    def __init__(self,tokenizer):
        self.tokenizer = tokenizer
        self.sep = tokenizer.sep_token_id
        self.roles = tuple(tuple(tokenizer(x,add_special_tokens=False)["input_ids"])
                           for x in ("Покупатель:", "Продавец:"))
        self.prefixes = tuple((tokenizer.cls_token_id, *tokenizer(
            "Максимальная цена покупателя "+v,add_special_tokens=False)["input_ids"], self.sep)
            for v in VERTICAL)

    def __call__(self,row):
        if not row.messages or all(m.side for m in row.messages):
            return Encoded((),(),np.empty(0,np.int32),np.empty(0,np.int32),
                           np.empty(0,np.float32),np.empty(0,np.int32),np.empty((0,3),np.int32))
        result = self.tokenizer([masked_text(m.text) for m in row.messages],
                                add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        tokens = []
        table = []
        bounds = []
        pair_tokens = []
        pair_coords = []
        for i,(msg,ids,offsets) in enumerate(zip(row.messages,result["input_ids"],result["offset_mapping"])):
            role = self.roles[msg.side]
            bounds.append((len(tokens),len(tokens)+len(role),role))
            tokens.extend(role)
            table.extend([(-1,-1,-1,-1)]*len(role))
            base = len(tokens)
            tokens.extend(ids)
            table.extend((i,int(msg.side),a,b) for a,b in offsets)
            if not msg.side:
                pairs = legal_pairs(msg.text,offsets)
                if len(pairs):
                    off = np.asarray(offsets)
                    pair_tokens.append(pairs+base)
                    pair_coords.append(np.column_stack((np.full(len(pairs),i),off[pairs[:,0],0],off[pairs[:,1],1])))
        if not pair_tokens:
            return Encoded((),(),np.empty(0,np.int32),np.empty(0,np.int32),
                           np.empty(0,np.float32),np.empty(0,np.int32),np.empty((0,3),np.int32))
        pair_tokens = np.concatenate(pair_tokens)
        coords = np.concatenate(pair_coords).astype(np.int32)
        prefix = self.prefixes[VERTICALS.index(row.vertical)]
        body = min(182,WIDTH-1-len(prefix)-max(map(len,self.roles)))
        last = max(0,len(tokens)-body)
        stride = body-OVERLAP-max(map(len,self.roles))
        proposals = sorted(set(range(0,last+1,stride))|{last})
        bound_starts = [bound[0] for bound in bounds]
        windows = []
        maps = []
        starts = []
        ends = []
        groups = []
        window_specs = {}
        for proposal in proposals:
            lo, content, role = bounds[bisect_right(bound_starts,proposal)-1]
            start = lo if proposal < content else proposal
            repeated = role if start >= content else ()
            # Snapping to the whole role must preserve the tail of the final window.
            end = min(len(tokens), proposal+body if proposal == last else start+body)
            window_specs[start] = (repeated,end)
        for start,(repeated,end) in window_specs.items():
            assert len(prefix)+len(repeated)+end-start+1 <= WIDTH
            window = (*prefix,*repeated,*tokens[start:end],self.sep)
            front = len(prefix)+len(repeated)
            index = len(windows)
            windows.append(window)
            maps.append(np.asarray([(-1,-1,-1,-1)]*front+table[start:end]+[(-1,-1,-1,-1)],np.int32))
            legal = np.flatnonzero((pair_tokens[:,0]>=start)&(pair_tokens[:,1]<end))
            starts.append(index*WIDTH+front+pair_tokens[legal,0]-start)
            ends.append(index*WIDTH+front+pair_tokens[legal,1]-start)
            groups.append(legal)
        group = np.concatenate(groups)
        unique, inv, counts = np.unique(coords[group],axis=0,return_inverse=True,return_counts=True)
        return Encoded(tuple(windows),tuple(maps),np.concatenate(starts).astype(np.int32),
                       np.concatenate(ends).astype(np.int32),np.log(counts[inv]).astype(np.float32),
                       inv.astype(np.int32),unique)
