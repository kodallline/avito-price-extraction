"""Prepare the original Avito archive, train the grouped stack, and export CSV."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from src import avito, candidates, modeling as m, selection as s
from src_v2.core import Data, dump, read
from src_v2.context import chat
from src_v2.presence import fit_predict, texts
from src_v2.train import Trainers

REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MODEL = "cointegrated/rubert-tiny2"
MODEL_HASHES = {
    "model.safetensors": "26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    "config.json": "adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
    "tokenizer.json": "45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
    "tokenizer_config.json": "74aab51b71a8d116c035464df96c600770f9844696b8965e397b2b1649010686",
}
CONFIG = read(Path(__file__).with_name("configs") / "solution.json")
TRAIN_SHA = CONFIG["train_projection_sha256"]
BASES = dict(N01=("span",42,2),L01=("linear",42,2),H01=("hist",42,2),N12=("span",137,3))
FOLDS = range(5)


def encoder_directory(given):
    from huggingface_hub import snapshot_download
    path = Path(given) if given else Path(snapshot_download(
        MODEL, revision=REVISION,
        allow_patterns=[*MODEL_HASHES, "vocab.txt", "special_tokens_map.json"],
    ))
    for name, expected in MODEL_HASHES.items():
        if avito.digest(path/name) != expected:
            raise ValueError(f"Unexpected pretrained digest for {name}")
    return path.resolve()


def val_without_targets(archive):
    with avito.open_split(archive, "val") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows) != ["chat_id","vertical","payload","target"]:
            raise ValueError("Unexpected validation header")
        for i, fields in enumerate(rows):
            chat_id, vertical, payload = fields[:3]
            messages = tuple(avito.Message(x["side"],x["text"]) for x in json.loads(payload))
            yield avito.Record("val", i, chat_id, vertical, payload, messages, None)


def check_input(path, split):
    path = Path(path)
    if path.is_dir():
        if avito.digest(path/f"{split}.csv") != CONFIG["csv_sha256"][split]:
            raise ValueError(f"Unexpected source digest for {split}.csv")
    elif avito.digest(path) != avito.ARCHIVE_SHA:
        raise ValueError("Unexpected source archive digest")


def source_split(path, split):
    check_input(path, split)
    return avito.load_records(path, (split,))[split]


def prepare(archive, work):
    train = source_split(archive,"train")
    check_input(archive, "val")
    val = tuple(val_without_targets(archive))
    keys = {r.key: avito.text_keys(r) for r in itertools.chain(train,val)}
    kept, excluded, _ = avito.clean_train(train,val,keys)
    groups = avito.group_rows(kept,keys)
    folds, _ = avito.assign_folds(kept,groups,keys,CONFIG["seed"])
    content = avito.manifest_bytes({"train":train},excluded,groups,folds)
    if hashlib.sha256(content).hexdigest() != TRAIN_SHA:
        raise ValueError("Train manifest differs from the frozen split")
    count = 0
    rows = []
    for rec in kept:
        generated = candidates.generate(rec.messages)[0]
        candidates.validate_coordinates(rec.messages,generated)
        count += len(generated)
        rows.append(dict(row0=rec.row0,chat_id=rec.chat_id,vertical=rec.vertical,
                         split="train",fold=folds[rec.row0],candidates=generated))
    got = (len(kept),len(set(groups.values())),sum(r.target != avito.NONE for r in kept),count)
    if got != (19806,19745,6768,39301):
        raise ValueError(f"Unexpected train counts {got}")
    avito.write_atomic(work/"split_v1.csv",content)
    m.scores_file(work/"candidates_v1.jsonl.gz",rows)
    dump(work/"coverage_v1.json",dict(manifest_sha256=TRAIN_SHA,
         cache_sha256=avito.digest(work/"candidates_v1.jsonl.gz")))
    return dict(dialogues=got[0], groups=got[1], positive=got[2], candidates=got[3])


def data_from(entries, groups=None):
    d = object.__new__(Data)
    d.entries = list(entries)
    d.rows,d.f,d.c,d.y,d.v,ids = s.arrays(d.entries)
    d.ids = np.asarray(ids)
    d.idx = {int(i):j for j,i in enumerate(d.ids)}
    d.group = np.asarray(groups if groups is not None else d.ids)
    d.a = np.array([bool(c) for c in d.c])
    d.t = d.y != avito.NONE
    return d


def train_data(archive, work):
    check_input(archive, "train")
    m.ARTIFACTS = work
    with (work/"split_v1.csv").open(encoding="utf-8", newline="") as stream:
        membership = {int(r["row0"]):int(r["group_id"]) for r in csv.DictReader(stream)
                      if r["use"] == "1"}
    entries = list(m.dataset(archive,"train"))
    return data_from(entries,[membership[r.row0] for r,_,_ in entries])


def label(held):
    return "fold_"+str(held[0]) if len(held) == 1 else "pair_"+"_".join(map(str,held))


def train_bases(d,work,held_sets,device):
    trainer = Trainers(d)
    for name,(kind,seed,epochs) in BASES.items():
        for held in held_sets:
            predict = np.isin(d.f, held)
            folder = work/"bases"/name/label(held)
            trainer.fit(kind,~predict,predict,folder,save=len(held)==1,seed=seed,epochs=epochs,
                        **({"device":device} if kind=="span" else {}))
        trainer.prep.clear()


def presence_transform(model,d):
    from scipy.sparse import hstack,csr_matrix
    a,b,lr = model[:3]
    context = model[3] if len(model)==4 else True
    numeric = np.array([chat(r,c) for r,c in zip(d.rows,d.c)]) if context else np.zeros((len(d.y),1))
    t = texts(d)
    return lr.predict_proba(hstack([a.transform(t),b.transform(t),csr_matrix(numeric)],format="csr"))[:,1]


def presence_all(d,work,held_sets):
    for held in held_sets:
        hold = np.isin(d.f,held)
        fit_predict(d,~hold,hold,work/"presence"/label(held))
    path = work/"presence"/"final"/"model.joblib"
    if path.exists():
        return
    from scipy.sparse import hstack,csr_matrix
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    t = texts(d)
    char = TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,max_features=60000,
                           sublinear_tf=True,dtype=np.float32)
    word = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,
                           sublinear_tf=True,dtype=np.float32)
    numeric = csr_matrix(np.array([chat(r,c) for r,c in zip(d.rows,d.c)]))
    xx = hstack([char.fit_transform(t),word.fit_transform(t),numeric],format="csr")
    lr = LogisticRegression(C=1,solver="liblinear",max_iter=300,random_state=42).fit(xx,d.t)
    path.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump((char,word,lr),path,compress=3)


def evidence(d,work,k=None):
    parts = [((j,),j) for j in FOLDS] if k is None else [
        ((k,) if j==k else tuple(sorted((k,j))),j) for j in FOLDS
    ]
    sources = [{} for _ in BASES]
    p = np.zeros(len(d.y))
    for held,j in parts:
        mask = np.isin(d.f,held)
        take = d.f == j
        pp = np.load(work/"presence"/label(held)/"p.npy")
        if pp.shape != (mask.sum(),):
            raise ValueError("Presence cache length mismatch")
        p[take] = pp[d.f[mask]==j]
        for b,name in zip(sources,BASES):
            rows = m.read_scores(work/"bases"/name/label(held)/"scores.jsonl.gz")
            if set(rows) != set(d.ids[mask]):
                raise ValueError("Base cache keys differ from the requested holdout")
            b.update({int(i):rows[i] for i in d.ids[take]})
    d.align(sources)
    return sources,p


def checkpoint_predictions(d,work,device):
    import torch
    from transformers import AutoTokenizer
    from src import span_model as sm
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(sm.ENCODER,local_files_only=True,use_fast=True)
    encoded = list(sm.encode_examples(d.entries,tok))
    span = sm.SpanModel().to(device)
    branches = []
    for name,(kind,_,_) in BASES.items():
        base = work/"bases"/name
        if kind == "span":
            parts = []
            for k in FOLDS:
                span.load_state_dict(torch.load(base/label((k,))/"model.pt",map_location="cpu",weights_only=True))
                parts.append({r["row0"]:r for r in sm.write_predictions(span,encoded,device)})
            combined = m.average_scores(parts)
            for i,value in combined.items():
                value["null_probability"] = float(np.mean([part[i]["null_probability"] for part in parts]))
        else:
            prepared = m.prepare(d.entries,kind,True)
            parts = [{r["row0"]:r for r in m.scored_rows(prepared,joblib.load(base/label((k,))/"model.joblib"))}
                     for k in FOLDS]
            combined = m.average_scores(parts)
        branches.append(combined)
    d.align(branches)
    return branches


def write_answer(d,pred,out):
    if out.exists():
        raise FileExistsError(out)
    ids = [r.chat_id for r in d.rows]
    if (len(ids) != 3349 or len(pred) != len(ids) or len(set(ids)) != 3349
            or any(not isinstance(value, str) or not value.strip() for value in ids)):
        raise ValueError("Unexpected test keys")
    for r,p in zip(d.rows,pred):
        if not isinstance(p, str) or not p or (p != avito.NONE and not any(
                p in msg.text for msg in r.messages if not msg.side)):
            raise ValueError("Prediction is not a nonempty buyer substring")
    rows = list(zip(ids,map(str,pred)))
    s.csv_file(out,["chat_id","target_price"],rows)
    with out.open(encoding="utf-8",newline="") as f:
        parsed = csv.reader(f,strict=True)
        if next(parsed) != ["chat_id","target_price"] or [tuple(row) for row in parsed] != rows:
            raise ValueError("CSV contents changed after serialization")
    return avito.digest(out)


def prepared(data, work, reuse=True):
    work.mkdir(parents=True, exist_ok=True)
    required = ("split_v1.csv", "candidates_v1.jsonl.gz", "coverage_v1.json")
    if not reuse or not all((work/name).is_file() for name in required):
        return prepare(data, work)
    if avito.digest(work/"split_v1.csv") != TRAIN_SHA:
        raise ValueError("Unexpected cached train projection")
    return None


def inference_data(data, split):
    if split == "val":
        check_input(data, split)
        records = val_without_targets(data)
    else:
        records = source_split(data, split)
    return data_from((row, None, candidates.generate(row.messages)[0]) for row in records)


def average_rows(parts, null=False, other=False):
    result = m.average_scores(parts)
    for i, row in result.items():
        if null:
            row["null_probability"] = float(np.mean([part[i]["null_probability"] for part in parts]))
        if other:
            row["other_probability"] = float(np.mean([part[i]["other_probability"] for part in parts]))
    return result


def metric(data, pred, split="val"):
    reference = source_split(data, split)
    _, _, _, y, v, _ = s.arrays([(row, None, []) for row in reference])
    return s.numeric_metrics(pred, y, v)


def show_metrics(result):
    for name in avito.VERTICALS:
        print(f"{name}: {result['by_vertical'][name]['f1']:.6f}")
    print(f"Macro-F1: {result['macro_f1']:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Извлечение максимальной цены покупателя")
    parser.add_argument("--data", "--archive", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--stage", choices=["prepare", "train", "nested", "val", "predict"], required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    args = parser.parse_args(argv)
    from extras_v54 import Solution
    data, work = args.data.resolve(), args.work.resolve()
    with threadpool_limits(limits=4):
        if args.stage == "prepare":
            print(prepare(data, work))
            return
        solution = Solution(work, args.device, args.encoder)
        if args.stage in ("train", "nested") or not solution.ready():
            prepared(data, work)
            solution.train(train_data(data, work), reuse=True)
        if args.stage in ("train", "nested"):
            show_metrics(solution.local_metrics(train_data(data, work)))
        elif args.stage == "val":
            pred = solution.predict(inference_data(data, "val"), split="val")
            show_metrics(metric(data, pred))
        else:
            d = inference_data(data, "test")
            print("SHA-256:", write_answer(d, solution.predict(d), args.out.resolve()))


if __name__ == "__main__":
    main()
