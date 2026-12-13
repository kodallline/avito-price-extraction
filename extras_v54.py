"""Обучение, вложенная оценка и инференс итогового ансамбля."""
from itertools import combinations
import os
from pathlib import Path

import joblib
import numpy as np
import torch
from huggingface_hub import snapshot_download

import reproduce as r
from src_v2.core import NONE, decide, dump, read, s
from src_v4.policy import threshold
from src_v6 import modern
from src_v6.dev import materialize, fit_head, score_head


class Solution:
    def __init__(self, work, device="cpu", encoder=None, modern_encoder=None):
        from src import span_model

        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS недоступен")
        span_model.ENCODER = r.encoder_directory(encoder or os.environ.get("AVITO_RUBERT"))
        self.work = Path(work)
        self.device = device
        self.path = self.work/"recipes/V54"
        pin = read(modern.REVISION)
        local = modern_encoder or os.environ.get("AVITO_MODERNBERT")
        encoder_path = Path(local or snapshot_download(
            pin["repo"], revision=pin["revision"], allow_patterns=list(pin["sha256"])
        ))
        for file, digest in pin["sha256"].items():
            if r.avito.digest(encoder_path/file) != digest:
                raise ValueError(f"Не совпадает SHA-256 модели для {file}")
        torch.set_num_threads(4)
        self.worker = modern.ModernWork(r.CONFIG["modern_depth"], device, self.work/"new_neural", encoder_path)

    def ready(self):
        names = [self.path/"policy.json", self.path/"model.joblib", self.work/"presence/final/model.joblib"]
        for k in r.FOLDS:
            names.append(self.worker.folder((k,))/"model.pt")
            for name, (kind, _, _) in r.BASES.items():
                filename = "model.pt" if kind == "span" else "model.joblib"
                names.append(self.work/"bases"/name/r.label((k,))/filename)
        return all(p.is_file() for p in names)

    def graph(self, d, k=None):
        rows = {}
        for j in r.FOLDS:
            held = (j,) if k is None or j == k else tuple(sorted((j, k)))
            rows.update(self.worker.part(d, held, j))
        return rows

    def fit_sources(self, d):
        held = [(k,) for k in r.FOLDS] + list(combinations(r.FOLDS, 2))
        r.train_bases(d, self.work, held, self.device)
        r.presence_all(d, self.work, held)

    def transfer(self, data, hold, k, head, theta):
        subset = r.data_from((e for e, take in zip(data.entries, hold) if take), data.group[hold])
        parts = [[], [], [], []]
        own = []
        cache = []
        for j in r.FOLDS:
            if j == k:
                continue
            held = tuple(sorted((j, k)))
            label = r.label(held)
            for target, name in zip(parts, r.BASES):
                path = self.work/"bases"/name/label/"scores.jsonl.gz"
                target.append({i: row for i, row in r.m.read_scores(path).items() if i in subset.idx})
            prob = np.load(self.work/"presence"/label/"p.npy")
            mask = np.isin(data.f, held)
            own.append(prob[data.f[mask] == k])
            cache.append(self.worker.part(data, held, k))
        branches = [r.average_rows(x, i in (0, 3)) for i, x in enumerate(parts)]
        subset.align(branches)
        neural = r.average_rows(cache, True, other=True)
        mat = materialize(subset, branches, np.mean(own, axis=0), neural)
        b, q = score_head(subset, mat, np.ones(len(subset.y), bool), head)
        return decide(subset, b, q, theta)

    def nested(self, d, reuse=True):
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path/"nested_scores.npz"
        if reuse and target.is_file() and (self.path/"nested_policy.json").is_file():
            return self.local_metrics(d)
        best = np.full(len(d.y), NONE, object)
        pred = best.copy()
        transfer = best.copy()
        score = np.zeros(len(d.y))
        th = {}
        for k in r.FOLDS:
            bs, p = r.evidence(d, self.work, k)
            mat = materialize(d, bs, p, self.graph(d, k))
            inner = d.f != k
            b = np.full(len(d.y), NONE, object)
            q = np.zeros(len(d.y))
            for j in r.FOLDS:
                if j == k:
                    continue
                hold = d.f == j
                fit = inner & ~hold
                assert not np.intersect1d(d.group[fit], d.group[~fit]).size
                a, z = score_head(d, mat, hold, fit_head(d, mat, fit))
                b[hold], q[hold] = a[hold], z[hold]
            theta = threshold(d, b, q, inner)
            th[str(k)] = theta
            head = fit_head(d, mat, inner)
            a, z = score_head(d, mat, ~inner, head)
            best[~inner], score[~inner] = a[~inner], z[~inner]
            pred[~inner] = decide(d, a, z, theta)[~inner]
            transfer[~inner] = self.transfer(d, ~inner, k, head, theta)
            print(f"Внешний фолд {k + 1} из 5")
        th = {"folds": th, "thresholds": threshold(d, best, score, np.ones(len(d.y), bool))}
        dump(self.path/"nested_policy.json", th)
        with target.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, row0=d.ids, best=best, q=score, pred=pred, transfer=transfer)
        target.with_suffix(".tmp").replace(target)
        return self.local_metrics(d)

    def local_metrics(self, d):
        with np.load(self.path/"nested_scores.npz", allow_pickle=True) as rows:
            key = "row0" if "row0" in rows else "ids"
            if not np.array_equal(rows[key], d.ids):
                raise ValueError("Порядок строк во вложенных прогнозах не совпадает")
            return s.numeric_metrics(rows["pred"], d.y, d.v)

    def fit_final(self, d):
        branches, presence = r.evidence(d, self.work)
        mat = materialize(d, branches, presence, self.graph(d))
        joblib.dump(fit_head(d, mat, np.ones(len(d.y), bool)), self.path/"model.joblib", compress=3)
        dump(self.path/"policy.json", read(self.path/"nested_policy.json"))

    def train(self, d, reuse=True):
        if not reuse or not self.ready() or not (self.path/"nested_scores.npz").is_file():
            self.fit_sources(d)
            self.nested(d, reuse=reuse)
            self.fit_final(d)

    def features(self, d, split="test"):
        self.worker.index.pop(None, None)
        self.worker.loaded.clear()
        self.worker.prepare(d, [None], split="val" if split == "val" else None)
        rows = self.worker.average(d, [self.worker.folder((k,))/"model.pt" for k in r.FOLDS])
        branches = r.checkpoint_predictions(d, self.work, self.device)
        p = r.presence_transform(joblib.load(self.work/"presence/final/model.joblib"), d)
        return materialize(d, branches, p, rows)

    def decisions(self, d, mat):
        b, q = score_head(d, mat, np.ones(len(d.y), bool), joblib.load(self.path/"model.joblib"))
        return decide(d, b, q, read(self.path/"policy.json")["thresholds"])

    def predict(self, d, split="test"):
        return self.decisions(d, self.features(d, split))
