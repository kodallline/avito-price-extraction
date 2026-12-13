import csv
import io
import unittest

from src.avito import Message, NONE, Prediction, Record, evaluate, group_rows, text_keys


def record(row0, target, vertical="Goods", chat_id="007", messages=()):
    return Record("train", row0, chat_id, vertical, "", messages, target)


def prediction(row, value):
    return Prediction(*row.key, row.chat_id, row.vertical, value)


class MetricTests(unittest.TestCase):
    def test_stepik_and_four_vertical_macro(self):
        cases = [
            ("Goods", "13 тысяч", "13 тысяч"),
            ("Goods", NONE, "1 лям"),
            ("Goods", "8.5к", "8к"),
            ("Goods", "шесть сотен", NONE),
            ("Goods", NONE, NONE),
            ("Transport", "500", "500"),
            ("Realty", "300", "300"),
            ("Realty", "100", "200"),
            ("Services", "40", "40"),
            ("Services", "50", "60"),
        ]
        rows = [record(i, target, vertical) for i, (vertical, target, _) in enumerate(cases)]
        predictions = [prediction(row, case[2]) for row, case in zip(rows, cases)]
        result = evaluate(rows, reversed(predictions))
        goods = result["by_vertical"]["Goods"]
        self.assertEqual([goods[k] for k in ("P", "T", "C", "FP0", "FN0", "wrong")],
                         [3, 3, 1, 1, 1, 1])
        self.assertEqual(goods["precision"], 1 / 3)
        self.assertEqual(goods["recall"], 1 / 3)
        self.assertEqual(goods["f1"], 1 / 3)
        self.assertAlmostEqual(result["macro_f1"], 7 / 12)
        for stats in result["by_vertical"].values():
            error_cost = stats["FP0"] + stats["FN0"] + 2 * stats["wrong"]
            self.assertAlmostEqual(1 - stats["f1"], error_cost / (stats["P"] + stats["T"]))

    def test_all_none_and_undefined_denominators(self):
        row = record(0, NONE)
        result = evaluate([row], [prediction(row, NONE)])
        self.assertEqual(result["macro_f1"], 0)
        for stats in result["by_vertical"].values():
            self.assertTrue(stats["undefined"])
            self.assertEqual((stats["P"], stats["T"], stats["C"]), (0, 0, 0))
            self.assertIsNone(stats["precision"])
            self.assertIsNone(stats["recall"])

    def test_false_positive_miss_and_wrong_price(self):
        for gold, predicted, expected in (
            (NONE, "500", (1, 0, 0)),
            ("500", NONE, (0, 1, 0)),
            ("500", "600", (0, 0, 1)),
        ):
            with self.subTest(gold=gold, predicted=predicted):
                row = record(0, gold)
                stats = evaluate([row], [prediction(row, predicted)])["by_vertical"]["Goods"]
                self.assertEqual(tuple(stats[k] for k in ("FP0", "FN0", "wrong")), expected)
                self.assertFalse(stats["undefined"])
                self.assertEqual(stats["f1"], 0)

    def test_exact_strings_without_normalization(self):
        for expected, actual in (
            ("12,5к", "12500"), ("12,5к", "12,5К"),
            ("12 500", "12\u00a0500"), ("12 500", "12  500"), ("0500", "500"),
            ("500\n", "500"),
        ):
            with self.subTest(expected=expected, actual=actual):
                row = record(0, expected)
                self.assertEqual(evaluate([row], [prediction(row, actual)])["by_vertical"]["Goods"]["C"], 0)
                self.assertEqual(evaluate([row], [prediction(row, expected)])["by_vertical"]["Goods"]["C"], 1)

    def test_csv_round_trip_preserves_id_and_comma(self):
        data = io.StringIO(newline="")
        writer = csv.writer(data)
        writer.writerow(["chat_id", "target_price"])
        writer.writerow(["007", "12,5к"])
        self.assertIn('007,"12,5к"', data.getvalue())
        data.seek(0)
        self.assertEqual(list(csv.DictReader(data)), [{"chat_id": "007", "target_price": "12,5к"}])

    def test_rejects_missing_duplicate_unknown_and_invalid_predictions(self):
        row = record(0, "12,5к")
        valid = prediction(row, "12,5к")
        cases = {
            "missing": [],
            "duplicate": [valid, valid],
            "unknown": [Prediction("val", 0, "007", "Goods", "12,5к")],
            "wrong split type": [Prediction([], 0, "007", "Goods", "12,5к")],
            "wrong identity": [Prediction("train", 0, "7", "Goods", "12,5к")],
            "wrong vertical": [Prediction("train", 0, "007", "Realty", "12,5к")],
            "boolean row0": [Prediction("train", False, "007", "Goods", "12,5к")],
            "float row0": [Prediction("train", 0.0, "007", "Goods", "12,5к")],
            "number answer": [prediction(row, 12500)],
            "empty answer": [prediction(row, "")],
            "blank answer": [prediction(row, " ")],
        }
        for case, predictions in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                evaluate([row], predictions)
        with self.assertRaises(ValueError):
            evaluate([row, row], [valid])

    def test_duplicate_chat_ids_still_require_one_answer_per_row(self):
        rows = [record(0, "100"), record(1, NONE)]
        result = evaluate(rows, [prediction(rows[0], "100"), prediction(rows[1], NONE)])
        self.assertEqual(result["by_vertical"]["Goods"]["f1"], 1)


class GroupTests(unittest.TestCase):
    def test_transitive_matches_and_short_buyer_rule(self):
        long_text = "Я готов купить эту машину и приехать за ней в субботу"
        rows = [
            record(1, NONE, chat_id="001", messages=(Message(False, "Торг?"), Message(True, "Да"))),
            record(2, NONE, chat_id="002", messages=(Message(False, "торг?"), Message(True, " ДА "))),
            record(3, NONE, chat_id="002", messages=(Message(False, long_text), Message(True, "Да"))),
            record(4, NONE, chat_id="004", messages=(Message(False, long_text.upper()), Message(True, "Нет"))),
            record(5, NONE, chat_id="005", messages=(Message(False, "торг?"), Message(True, "Нет"))),
        ]
        keys = {row.key: text_keys(row) for row in rows}
        self.assertEqual(group_rows(rows, keys), {1: 1, 2: 1, 3: 1, 4: 1, 5: 5})


if __name__ == "__main__":
    unittest.main()
