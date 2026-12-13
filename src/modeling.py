"""Fold-local training and scoring for Avito candidate models."""
import gzip
import json
import math
from pathlib import Path
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from . import avito
from .candidates import generate

ARTIFACTS = Path("artifacts")
V = avito.VERTICALS
NONE = avito.NONE
WORD = re.compile(r"\s+")
MONEY_TAIL = re.compile(r"^\s*(?:[₽$€]|руб|тыс|млн|т\.?\s*р|[ркт]\b)", re.I)
BUDGET = re.compile(r"бюджет|готовы|сумм|цен[ауеы]|поч[её]м|сколько|предлож", re.I)
REPLY = re.compile(r"\bнет\b|отдам|не интерес|мало|дешев|край|торг|уступ|согла|скид|ниже", re.I)
PATTERNS = re.compile(
    r"(?P<za>\bза\b)|(?P<do>\bдо\b)|(?P<ready>готов)|(?P<offer>предлож)|"
    r"(?P<buy>забер|возьм|куплю)|(?P<sell>отдад|продад)|(?P<consider>рассмотр|договор)|"
    r"(?P<max>максим)|(?P<budget>бюджет)|(?P<cash>на рук)|(?P<accept>устроит|потян)|"
    r"(?P<less>меньше)|(?P<found>наш[её]л)|(?P<expensive>дорого)|(?P<neg>\bнет\b|\bне\b)|"
    r"(?P<ask>стоит|сколько|стоимост|поч[её]м)|(?P<delivery>достав|пересыл)|"
    r"(?P<discount>скидк|комисси)|(?P<swap>обмен|доплат)|(?P<rent>аренд|в месяц|в сутки)|"
    r"(?P<dimensions>\b(?:метр|см|шт|кг|год|час|мин|км)|пробег|модел|[%×])", re.I
)


def dump_json(path, value):
    avito.write_atomic(path, (json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False)+"\n").encode())


def read_json(path):
    return json.loads(path.read_text())


def read_scores(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {row["row0"]: row for row in map(json.loads, stream)}


def scores_file(path, rows):
    content = "".join(json.dumps(r, ensure_ascii=True, separators=(",", ":"), allow_nan=False)+"\n" for r in rows)
    avito.write_atomic(path, gzip.compress(content.encode(), mtime=0))


def dataset(archive, split, candidates=True):
    if not Path(archive).is_dir() and avito.digest(archive) != avito.ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    rows = avito.load_records(archive, (split,))[split]
    if split == "test":
        for row in rows:
            yield row, None, generate(row.messages)[0] if candidates else []
        return
    metadata = read_json(ARTIFACTS / "coverage_v1.json")
    path = ARTIFACTS / "candidates_v1.jsonl.gz"
    if (metadata["cache_sha256"] != avito.digest(path) or
        metadata["manifest_sha256"] != avito.digest(ARTIFACTS / "split_v1.csv")):
        raise ValueError("Split or candidate cache hash mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        seen = set()
        for item in map(json.loads, stream):
            if item["split"] != split:
                continue
            i = item["row0"]
            row = rows[i]
            if i in seen or (row.chat_id, row.vertical) != (item["chat_id"], item["vertical"]):
                raise ValueError("Duplicate or mismatched candidate cache record")
            seen.add(i)
            yield row, item["fold"], item["candidates"] if candidates else []
        if len(seen) != (19806 if split == "train" else 3621):
            raise ValueError("Candidate cache missing records")


def shape(text):
    return WORD.sub(" ", re.sub(r"\d", "0", text.lower())).strip()


def context(text):
    return WORD.sub(" ", avito.DIGITS.sub(" NUM ", avito.MASK.sub(" MASK ", text)).lower().replace("ё", "е")).strip()


def neighbor_maps(messages):
    before, previous = [], [None, None]
    for i, msg in enumerate(messages):
        before.append(tuple(previous))
        previous[msg.side] = i
    after, following = [], [None, None]
    for i in range(len(messages)-1, -1, -1):
        after.append(tuple(following))
        following[messages[i].side] = i
    return before, after[::-1]


def marked_text(row, candidate, before, after):
    occ = candidate["occurrences"]
    indexes = sorted({0, len(occ)//2, len(occ)-1})
    pieces = [f"vertical_{row.vertical}"]
    for i in indexes:
        o = occ[i]
        idx, start, end = (o[k] for k in ("msg_idx", "start", "end"))
        messages = row.messages
        txt = messages[idx].text
        left, right = context(txt[max(0, start-70):start]), context(txt[end:end+70])
        pieces.append(f" BUY {left} XSTART {shape(candidate['raw'])} XEND {right} "
                      f" EDGE {left[-14:]} XPRICE {right[:14]} ")
        neighbors = [(idx - 1, "prev", True), (idx + 1, "next", False),
                     (before[idx][1], "sellerprev", True), (after[idx][1], "sellernext", False)]
        for j, label, tail in neighbors:
            if j is not None and 0 <= j < len(messages):
                msg = messages[j]
                excerpt = msg.text[-80:] if tail else msg.text[:80]
                pieces.append(f" {label}_{'S' if msg.side else 'B'} {context(excerpt)} ")
    return "".join(pieces)


def candidate_features(row, candidate, count, before, after, same_core, per_message, parsed, seller=True):
    raw = candidate["raw"]
    feats = {"vertical": row.vertical, "shape=" + shape(raw): 1,
             "candidate_count": count, "count_bin": str(min(7, count)),
             "raw_len": len(raw), "len_bin": str(min(14, len(raw))),
             "occurrences": len(candidate["occurrences"]),
             "distinct_messages": len({o["msg_idx"] for o in candidate["occurrences"]})}
    by_name = defaultdict(list)
    for o in candidate["occurrences"]:
        idx, start, end = (o[k] for k in ("msg_idx", "start", "end"))
        text = row.messages[idx].text
        left, right = text[max(0, start-40):start], text[end:end+40]
        all_markers, marker_set = parsed[idx]
        for prefix, snippet in (("left", left), ("right", right)):
            for match in PATTERNS.finditer(snippet):
                distance = len(snippet)-match.end() if prefix=="left" else match.start()
                name = match.lastgroup
                feats[f"{prefix}_{name}"] = 1
                feature = f"{prefix}_{name}_proximity"
                feats[feature] = max(feats.get(feature, 0), 41-distance)
        for name in marker_set:
            feats[f"message_{name}"] = 1
        for token in o["flags"] + o["kinds"]:
            feats[f"tag_{token}"] = 1
        for key in ("confidence","notation","currency","suffix"):
            value = o[key]
            if value is not None:
                feats[f"{key}={str(value).lower()}"] = 1
        local = {
            "idx": idx, "position": idx/max(1,len(row.messages)-1), "message_len": len(text),
            "messages": len(row.messages), "start": start, "end_gap": len(text)-end,
            "digit_count": o["digits"], "other_digits": all_markers-len(avito.DIGITS.findall(raw)),
            "same_core": same_core[idx,o["core_start"],o["core_end"]], "per_message": per_message[idx],
            "remaining_unit": int(bool(MONEY_TAIL.match(text[end:]))),
            "question": int("?" in text), "has_letter": int(any(c.isalpha() for c in raw)),
            "capital": int(any(c.isupper() for c in raw)), "spaces": sum(c.isspace() for c in raw),
            "rounded": int(o["rounded_100"]), "scale_unknown": int(o["unknown_scale"]),
            "value_log": max(o["log1p"],default=-1), "order": max(o["orders"],default=-1),
            "amount_rank": o["buyer_relative_rank"] if o["buyer_relative_rank"] is not None else -1,
            "before_alpha": int(text[start-1:start].isalpha()), "after_alpha": int(text[end:end+1].isalpha()),
            "previous_is_seller": int(idx>0 and row.messages[idx-1].side),
            "next_is_seller": int(idx+1<len(row.messages) and row.messages[idx+1].side),
        }
        for side_name, neighbor in (("previous_b", before[idx][0]), ("next_b", after[idx][0])):
            if neighbor is not None:
                excerpt = row.messages[neighbor].text
                local.update({side_name+"_gap": abs(idx-neighbor), side_name+"_repeat": int(raw in excerpt),
                              side_name+"_offers": int(bool(PATTERNS.search(excerpt))),
                              side_name+"_digits": len(avito.DIGITS.findall(excerpt))})
        if seller:
            for name, j in (("seller_before",before[idx][1]), ("seller_after",after[idx][1])):
                if j is not None:
                    txt = row.messages[j].text
                    local.update({name+"_distance": abs(idx-j), name+"_budget": int(bool(BUDGET.search(txt))),
                                  name+"_reply": int(bool(REPLY.search(txt))), name+"_same": int(raw in txt),
                                  name+"_has_number": int(bool(avito.DIGITS.search(txt)))})
                comparison = o[name]
                if comparison:
                    delta = float(comparison["difference"])
                    local[name+"_value_delta"] = math.copysign(math.log1p(abs(delta)),delta)
                    local[name+"_value_ratio"] = math.log1p(comparison["ratio"] or 0)
        for name, value in local.items():
            by_name[name].append(value)
    for name, values in by_name.items():
        feats[name+"_first"] = values[0]
        if len(values)>1:
            feats[name+"_min"], feats[name+"_max"], feats[name+"_last"] = min(values),max(values),values[-1]
    return feats


def prepare(data, model, seller):
    groups, texts, features, labels, weights, folds = [], [], [], [], [], []
    for row, fold, candidates in data:
        start = len(features)
        final = row.target
        count = len(candidates)
        available = final == NONE or any(c["raw"] == final for c in candidates)
        before, after = neighbor_maps(row.messages)
        occurrences = [o for c in candidates for o in c["occurrences"]]
        same_core = Counter((o["msg_idx"],o["core_start"],o["core_end"]) for o in occurrences)
        per_message = Counter(o["msg_idx"] for o in occurrences)
        parsed = [(len(avito.DIGITS.findall(m.text)), {m.lastgroup for m in PATTERNS.finditer(m.text)})
                  for m in row.messages]
        for candidate in candidates:
            correct = candidate["raw"] == final
            labels.append(correct)
            weights.append((1 if correct else 1/max(1,count-(final!=NONE))) if available else 0)
            folds.append(fold if fold is not None else -1)
            feats = candidate_features(row,candidate,count,before,after,same_core,per_message,parsed,seller)
            if model == "linear":
                texts.append(marked_text(row,candidate,before,after))
                feats = {k: v for k,v in feats.items() if isinstance(v,str) or k.startswith(
                    ("shape=", "tag_", "currency=", "suffix=", "notation=", "confidence="))}
                first = candidate["occurrences"][0]
                feats["position_bin"] = str(min(first["msg_idx"],6))
            else:
                # Keep numeric data dense with bounded cardinality.
                feats = {k:v for k,v in feats.items() if not k.startswith("shape=")
                         and (not k.startswith("suffix=") or len(k)<=16)}
            features.append(feats)
        groups.append((row, fold, candidates, start, len(features)))
    return groups,np.array(texts,dtype=object),features,np.array(labels),np.array(weights),np.array(folds)


def transform(prepared, bundle, idx, fitting=False):
    _, texts, features, *_ = prepared
    vectorizer, char, word, estimator = bundle
    current = [features[i] for i in idx]
    m = vectorizer.fit_transform(current) if fitting else vectorizer.transform(current)
    if char is None:
        return m.toarray().astype(np.float32)
    t = texts[idx]
    blocks = [(v.fit_transform(t) if fitting else v.transform(t)) for v in (char,word)]
    return hstack([m,*blocks], format="csr", dtype=np.float32)


def new_bundle(model):
    if model == "linear":
        return (DictVectorizer(dtype=np.float32),
                TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,max_features=80000,
                                sublinear_tf=True,dtype=np.float32),
                TfidfVectorizer(ngram_range=(1,2),token_pattern=r"(?u)\b\w+\b",min_df=2,max_features=30000,
                                sublinear_tf=True,dtype=np.float32),
                LogisticRegression(solver="liblinear",C=2,max_iter=300,random_state=42))
    return (DictVectorizer(dtype=np.float32),None,None,
            HistGradientBoostingClassifier(learning_rate=.07,max_iter=200,max_leaf_nodes=15,
                                           min_samples_leaf=40,l2_regularization=2,
                                           early_stopping=False,random_state=42))


def scored_rows(prepared, bundle, fold=None):
    groups = [g for g in prepared[0] if fold is None or g[1]==fold]
    idx = np.array([i for _,_,_,start,end in groups for i in range(start,end)],dtype=int)
    if len(idx):
        matrix = transform(prepared,bundle,idx)
        estimator = bundle[-1]
        probs = estimator.predict_proba(matrix)[:,1]
        logits = estimator.decision_function(matrix)
    else:
        probs = logits = []
    cursor = 0
    for row, f, candidates, start, end in groups:
        scores = []
        for candidate in candidates:
            o = candidate["occurrences"][-1]
            scores.append({"raw":candidate["raw"],"score":float(probs[cursor]),"logit":float(logits[cursor]),
                           "msg_idx":o["msg_idx"],"start":o["start"],"end":o["end"]})
            cursor += 1
        yield {"split":row.split,"row0":row.row0,"chat_id":row.chat_id,
               "vertical":row.vertical,"fold":f,"candidates":scores}


def average_scores(sources, weights=None):
    weights = weights or [1/len(sources)]*len(sources)
    reference = sources[0]
    if any(source.keys()!=reference.keys() for source in sources):
        raise ValueError("Scoring keys differ")
    out = {}
    for key, row in reference.items():
        totals = defaultdict(float)
        mass = defaultdict(float)
        seen = defaultdict(int)
        first = {}
        for source,weight in zip(sources,weights):
            other = source[key]
            if (other["chat_id"],other["vertical"],other["split"]) != (row["chat_id"],row["vertical"],row["split"]):
                raise ValueError("Score identity mismatch")
            for c in other["candidates"]:
                raw = c["raw"]
                totals[raw] += weight*c["score"]
                mass[raw] += weight
                seen[raw]+=1
                first.setdefault(raw,c)
        candidates = [{**first[raw],"score":value/mass[raw],"missing_models":len(sources)-seen[raw]}
                      for raw,value in totals.items()]
        for item in candidates:
            item.pop("logit",None)
        out[key] = {**row,"candidates":candidates}
    return out
