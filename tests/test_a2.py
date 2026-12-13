from decimal import Decimal
import unittest

from src.avito import Message
from src.candidates import align_target, generate, validate_coordinates


class CandidateTests(unittest.TestCase):
    def candidates(self, *messages):
        alternatives, controls = generate(messages)
        self.assertEqual(validate_coordinates(messages, alternatives),
                         sum(len(item["occurrences"]) for item in alternatives))
        self.assertGreaterEqual(set(controls["W"]), controls["U"])
        self.assertGreaterEqual(controls["U"], controls["J"])
        self.assertGreaterEqual(controls["J"], controls["D"])
        return {item["raw"]: item["occurrences"] for item in alternatives}

    def test_two_offers_survive_refusal(self):
        out = self.candidates(Message(False, "Могу забрать торшер за 17 тысяч"), Message(True, "За 18 тысяч отдам"),
                              Message(False, "За торшер максимум 17,5 тысяч?"), Message(True, "Нет"))
        self.assertIn("17 тысяч", out)
        self.assertIn("17,5 тысяч", out)
        self.assertNotIn("18 тысяч", out)
        self.assertNotIn("17,5 тысяч?", out)
        self.assertEqual(out["17,5 тысяч"][0]["msg_idx"], 2)

    def test_seller_only_and_explicit_alignment(self):
        messages = [Message(False, "По цене настольного глобуса уступите?"), Message(True, "За 18 тысяч отдам"),
                    Message(False, "Дорого")]
        alternatives, _ = generate(messages)
        self.assertEqual(alternatives, [])
        self.assertEqual(align_target("NONE", alternatives), "NONE")
        self.assertEqual(align_target("18 тысяч", alternatives), "MISS")
        self.assertIsNone(align_target(None, alternatives))

    def test_exchange_and_discount_keep_alternatives(self):
        out = self.candidates(Message(False, "Обмен с доплатой 3000?"),
                              Message(False, "Если скидка 500, за 5500 ₽ заберу"))
        self.assertIn("exchange", out["3000"][0]["flags"])
        self.assertIn("discount", out["500"][0]["flags"])
        self.assertEqual(out["5500 ₽"][0]["currency"], "RUB")
        alternatives, _ = generate([Message(False, "За 5500 ₽ заберу")])
        self.assertEqual(align_target("5500 ₽", alternatives), "HIT")
        self.assertEqual(align_target("5500₽", alternatives), "MISS")

    def test_suffix_inside_other_word_and_non_price_context(self):
        out = self.candidates(Message(False, "5 кг, встреча в 12:30, размер 15×20 см"))
        self.assertIn("suffix_inside_word", out["5 к"][0]["flags"])
        self.assertIn("dimension", out["5"][0]["flags"])
        self.assertIn("time", out["12"][0]["flags"])
        self.assertIn("time", out["30"][0]["flags"])
        self.assertIn("dimension", out["20"][0]["flags"])

    def test_compound_amounts_and_currency(self):
        out = self.candidates(Message(False, "1 млн 200 рублей"), Message(False, "миллион 300"),
                              Message(False, "тысяч 10"), Message(False, "20 т. р.?"))
        self.assertEqual(set(map(Decimal, out["1 млн 200 рублей"][0]["values"])),
                         {Decimal(1000200), Decimal(1200000)})
        self.assertEqual(out["1 млн 200 рублей"][0]["currency"], "RUB")
        self.assertIn(Decimal(1300000), map(Decimal, out["миллион 300"][0]["values"]))
        self.assertEqual(out["тысяч 10"][0]["values"], ["10000"])
        self.assertIn("20 т. р", out)
        self.assertEqual(out["20 т. р."][0]["values"], ["20000"])

    def test_exact_spacing_case_and_numeric_ambiguity(self):
        text = "Да🙂 за 12\u00a0500 РУБ, или 12,5к? 12’345 ₽. Подойдёт 3.500"
        out = self.candidates(Message(False, text))
        item = out["12\u00a0500 РУБ"][0]
        self.assertEqual(item["start"], text.index("12\u00a0500"))
        self.assertEqual(item["values"], ["12500"])
        self.assertEqual(list(map(Decimal, out["12,5к"][0]["values"])), [Decimal(12500)])
        self.assertEqual(out["12’345 ₽"][0]["values"], ["12345"])
        self.assertEqual(set(map(Decimal, out["3.500"][0]["values"])), {Decimal("3.5"), Decimal(3500)})
        self.assertEqual(out["3.500"][0]["confidence"], "ambiguous")

    def test_words_with_case_and_inflection(self):
        out = self.candidates(Message(False, "Есть Пять тысяч рублей, до трёхсот или сотку"))
        self.assertEqual(out["Пять тысяч рублей"][0]["values"], ["5000"])
        self.assertEqual(out["трёхсот"][0]["values"], ["300"])
        self.assertEqual(out["сотку"][0]["values"], ["100"])

    def test_ranges_propagate_only_numeric_scale(self):
        for text, upper, lower in (("Цена 12–15к?", "15к", "12"),
                                   ("Предлагаю от 12 до 15 тыс", "15 тыс", "12")):
            with self.subTest(text=text):
                out = self.candidates(Message(False, text))
                self.assertIn("range_upper", out[upper][0]["flags"])
                self.assertIn("range_lower", out[lower][0]["flags"])
                self.assertEqual(out[lower][0]["inherited_scale"], 1000)
                self.assertEqual(out[lower][0]["values"], ["12000"])
                self.assertNotIn(text[text.index("12"):].rstrip("?"), out)

    def test_masks_repeated_raw_and_both_roles(self):
        out = self.candidates(Message(False, r"<PHONE-#34> \uD83E500 рублей <ADDRESS_HOUSE-#12>"),
                              Message(True, "500 рублей"),
                              Message(False, "За бумажный диафильм дам 500 рублей"), Message(False, "Без цифр"))
        self.assertNotIn("34", out)
        self.assertNotIn("83", out)
        self.assertNotIn("12", out)
        self.assertEqual([o["msg_idx"] for o in out["500 рублей"]], [0, 2])
        self.assertFalse(any("PHONE" in raw or "ADDRESS" in raw or "\\" in raw for raw in out))

    def test_seller_comparison_only_for_compatible_explicit_prices(self):
        out = self.candidates(Message(True, "6000 ₽"), Message(False, "За 5000 ₽ или $50"),
                              Message(True, "4000 ₽"), Message(False, "3000 ₽/мес"))
        rub = out["5000 ₽"][0]
        self.assertEqual(rub["seller_before"]["difference"], "-1000")
        self.assertEqual(rub["seller_after"]["ratio"], 1.25)
        self.assertIsNone(out["$50"][0]["seller_before"])
        self.assertIn("rate", out["3000 ₽"][0]["flags"])
        self.assertIsNone(out["3000 ₽"][0]["seller_before"])


if __name__ == "__main__":
    unittest.main()
