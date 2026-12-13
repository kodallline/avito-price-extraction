import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

import reproduce as r
from src import avito, candidates, selection
from src_v2.core import decide
from src_v6.dev import materialize, score_head


class SubmissionTest(unittest.TestCase):
    def test_exact_macro_f1(self):
        y = np.array(["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"] + ["100"] * 3)
        p = np.array(["13 тысяч", "1 лям", "8к", "NONE", "NONE", "100", "NONE", "NONE"])
        metrics = selection.numeric_metrics(p, y, np.array([0] * 5 + [1, 2, 3]))
        goods = metrics["by_vertical"]["Goods"]
        self.assertEqual((goods["P"], goods["T"], goods["C"]), (3, 3, 1))
        self.assertEqual(goods["f1"], 1/3)
        self.assertAlmostEqual(metrics["macro_f1"], (1/3 + 1)/4)

    def test_submission_roundtrip(self):
        text = "За 12,5к готов купить"
        rows = [avito.Record("test", i, f"{i:04}", "Goods", "", (avito.Message(False, text),), None)
                for i in range(3349)]
        pred = np.full(len(rows), avito.NONE, object)
        pred[0] = "12,5к"
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"answer.csv"
            r.write_answer(SimpleNamespace(rows=rows), pred, out)
            self.assertIn(b'0000,"12,5', out.read_bytes())
            with out.open(encoding="utf-8", newline="") as stream:
                decoded = list(csv.DictReader(stream, strict=True))
            self.assertEqual(decoded[0], {"chat_id": "0000", "target_price": "12,5к"})
            self.assertEqual(len(decoded), 3349)
            self.assertEqual(decoded[-1]["target_price"], "NONE")
            with self.assertRaises(FileExistsError):
                r.write_answer(SimpleNamespace(rows=rows), pred, out)
            pred[0] = "12500"
            with self.assertRaises(ValueError):
                r.write_answer(SimpleNamespace(rows=rows), pred, out.with_name("invalid.csv"))


class CandidateBatchTest(unittest.TestCase):
    def make_features(self, offers):
        entries = []
        branch = {}
        for i, raw in enumerate(offers):
            message = f"Для школьной обсерватории предложу {raw}." if raw else "Подойдёт для школьной обсерватории?"
            row = avito.Record("test", i, str(i), "Goods", "", (avito.Message(False, message),), None)
            options = [c for c in candidates.generate(row.messages)[0] if c["raw"] == raw]
            self.assertEqual(len(options), int(bool(raw)))
            entries.append((row, None, options))
            scores = []
            for option in options:
                coord = option["occurrences"][-1]
                scores.append(dict(raw=option["raw"], score=0.7,
                                   **{key: coord[key] for key in ("msg_idx", "start", "end")}))
            branch[i] = dict(candidates=scores, null_probability=0.3, other_probability=0.0)
        d = r.data_from(entries)
        return d, materialize(d, [branch] * 4, np.zeros(len(entries)), branch)

    def test_empty_candidate_batch_returns_none(self):
        for size in (1, 3):
            with self.subTest(size=size):
                d, mat = self.make_features([None] * size)
                head = Mock(spec=["predict_proba"])
                best, probabilities = score_head(d, mat, np.ones(size, bool), head)
                self.assertEqual(decide(d, best, probabilities, [0.5] * 4).tolist(), [avito.NONE] * size)
                head.predict_proba.assert_not_called()

    def test_mixed_batch_keeps_candidate_at_threshold(self):
        d, mat = self.make_features([None, "67891 руб", None])
        head = Mock(spec=["predict_proba"], **{"predict_proba.return_value": np.array([[0.35, 0.65]])})
        best, probabilities = score_head(d, mat, np.ones(3, bool), head)
        self.assertEqual(decide(d, best, probabilities, [0.65] * 4).tolist(),
                         [avito.NONE, "67891 руб", avito.NONE])
        self.assertEqual(head.predict_proba.call_args.args[0].shape[0], 1)


@unittest.skipUnless(os.environ.get("AVITO_SMOKE"), "Требуются закреплённые модели и AVITO_SMOKE=1")
class CleanTrainingTest(unittest.TestCase):
    def test_end_to_end(self):
        from extras_v54 import Solution

        entries = []
        for i in range(60):
            amount = f"{5000 + 100*i} руб"
            target = avito.NONE if i % 3 == 0 else amount
            text = f"Это доставка за {amount}?" if target == avito.NONE else f"Готов купить за {amount}, договорились."
            row = avito.Record("train", i, f"{i:03}", avito.VERTICALS[i % 4], "",
                               (avito.Message(False, text), avito.Message(True, "Да, торг возможен")), target)
            entries.append((row, i % 5, candidates.generate(row.messages)[0]))
        d = r.data_from(entries)
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            avito.write_atomic(work/"split_v1.csv", avito.manifest_bytes(
                {"train": list(d.rows)}, {}, dict(zip(d.ids, d.group)), dict(zip(d.ids, d.f))))
            r.m.ARTIFACTS = work
            model = Solution(work)
            model.train(d)
            self.assertTrue(model.ready())
            self.assertTrue(np.isfinite(model.local_metrics(d)["macro_f1"]))
            test_entries = []
            for i, (row, _, cs) in enumerate(entries[:8]):
                test_row = avito.Record("test", i, row.chat_id, row.vertical, "", row.messages, None)
                test_entries.append((test_row, None, cs))
            test = r.data_from(test_entries)
            pred = model.predict(test)
            self.assertEqual(len(pred), len(test_entries))
            self.assertTrue(all(v == avito.NONE or v in {c["raw"] for c in cs}
                                for v, cs in zip(pred, test.c)))
