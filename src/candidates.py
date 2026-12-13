"""Price candidates and their source spans."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
import math
import re

from . import avito

DIGITS = avito.DIGITS
MASK = avito.MASK
HSPACE = r"[ \t\u00a0\u202f]"
CONTROL_GAP = re.compile(r"[., \t\xa0\u202f]{1,3}")
GROUP_GAP = re.compile(r"[’'\u2009\u2007]")
CONTROL_UNIT = re.compile(
    HSPACE + r"*(?:тысяч[аиу]?|тыс|тыщ[аиу]?|т|к|k|миллион(?:а|ов)?|млн|мил|мл|м|"
    r"лям(?:а|ов)?|р(?:уб(?:л(?:ей|я|ь))?)?|[₽$€])\.?", re.I,
)
# Check complete abbreviations and words before the one-letter forms.
UNIT = re.compile(
    HSPACE + r"*(?:т\.?" + HSPACE + r"*р\.?|тысяч(?:ами|ах|ам|ей|е|и|у|а)?\.?|"
    r"тыщ[аиу]?\.?|тыс\.?|миллион(?:ами|ах|ам|ом|ов|а|у|е|ы)?\.?|"
    r"млн\.?|мил\.?|лям(?:ов|а|у)?\.?|"
    r"руб(?:лями|лей|ля|ль|лем|лю|лях|лям|ле)?\.?|"
    r"доллар(?:ов|а)?\b|евро\b|[₽$€]|[ктkрм]\.?)", re.I,
)
NEXT_DIGITS = re.compile(HSPACE + r"+(\d+)")
PREFIX = re.compile(r"[₽$€]" + HSPACE + r"*$")
RANGE_GAP = re.compile(HSPACE + r"*(?:[-–—]|(?<!\w)до(?!\w))" + HSPACE + r"*", re.I)
WORDS = re.compile(r"[а-яё]+", re.I)
CONTROL_WORDS = set(
    """один одна одну два две три четыре пять шесть семь восемь девять десять
    одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать
    восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят
    восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот
    восемьсот девятьсот полтора полторы тысяча тысячу тысячи тысяч тыщу тыщ
    миллион миллиона миллионов млн лям ляма лямов полмиллиона сотку полтинник
    десятку лимон пятерку""".split()
)
CONTROL_ENDS = set("рубль рубля рублей руб р тыс т".split())
WORD_GROUPS = {
    1: "один одна одну одного одной", 2: "два две двух двум", 3: "три трех трем",
    4: "четыре четырех четырем", 5: "пять пяти", 6: "шесть шести",
    7: "семь семи", 8: "восемь восьми", 9: "девять девяти",
    10: "десять десяти десятка десятку", 11: "одиннадцать одиннадцати",
    12: "двенадцать двенадцати", 13: "тринадцать тринадцати",
    14: "четырнадцать четырнадцати", 15: "пятнадцать пятнадцати",
    16: "шестнадцать шестнадцати", 17: "семнадцать семнадцати",
    18: "восемнадцать восемнадцати", 19: "девятнадцать девятнадцати",
    20: "двадцать двадцати", 30: "тридцать тридцати", 40: "сорок сорока",
    50: "пятьдесят пятидесяти полтинник",
    60: "шестьдесят шестидесяти", 70: "семьдесят семидесяти",
    80: "восемьдесят восьмидесяти", 90: "девяносто девяноста",
    100: "сто ста сотню сотня сотку", 200: "двести двухсот",
    250: "двестиписят", 300: "триста трехсот", 400: "четыреста четырехсот",
    500: "пятьсот пятисот", 600: "шестьсот шестисот", 700: "семьсот семисот",
    800: "восемьсот восьмисот", 900: "девятьсот девятисот",
    1000: "косарь косаря", 500000: "полмиллиона",
}
WORD_VALUES = {word: Decimal(value) for value, words in WORD_GROUPS.items() for word in words.split()}
WORD_VALUES.update(полтора=Decimal("1.5"), полторы=Decimal("1.5"))
WORD_SCALES = {
    **dict.fromkeys("тысяча тысячу тысячи тысяч тысяче тысячей тысячами тыща тыщи тыщу тыщ".split(), 1000),
    **dict.fromkeys("миллион миллиона миллионов миллиону миллионом миллионы млн лям ляма лямов лимон мильон милион".split(), 1000000),
}
LEADING_MULTIPLIERS = {"тысяч", "тыщ", "миллионов", "лямов"}
WORD_CURRENCIES = {
    **dict.fromkeys("рубль рубля рублей рублем рублями руб р".split(), "RUB"),
    **dict.fromkeys("доллар доллара долларов".split(), "USD"),
    "евро": "EUR",
}
SYMBOLS = {"₽": "RUB", "$": "USD", "€": "EUR"}
MARKERS = {
    "exchange": r"\b(?:обмен\w*|доплат\w*)",
    "discount": r"\bскид\w*",
    "delivery": r"\b(?:достав\w*|пересыл\w*)",
    "offer": r"\b(?:за|до|готов\w*|предлаг\w*|бюджет\w*|заберу|отдад\w*|максимум)\b",
    "phone": r"\b(?:телефон\w*|позвон\w*|ватсап\w*)",
}
MARKERS = {key: re.compile(pattern, re.I) for key, pattern in MARKERS.items()}
DIMENSION = re.compile(HSPACE + r"*(?:кг|шт|см|мм|км|м[²³23]?|лет|год(?:а|ов)?|час(?:а|ов)?|мин|л)\b", re.I)
RATE = re.compile(HSPACE + r"*(?:/|в\b|за\b)" + HSPACE + r"*(?:мес\w*|час\w*|сут\w*|день|м[²2]|кг|шт)\b", re.I)
CLOCK = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+7|8)[ ()-]*(?:\d[ ()-]*){10}(?!\d)")
SIZE = re.compile(r"\d+" + HSPACE + r"*[xх×*]" + HSPACE + r"*\d+", re.I)
DATE = re.compile(r"(?<!\d)\d{1,2}[./-]\d{1,2}[./-]\d{2,4}(?!\d)")
STAGES = ("D", "J", "U", "W", "v1")


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    core_start: int
    core_end: int
    kinds: frozenset[str]
    flags: frozenset[str] = frozenset()
    # Monetary suffix and optional trailing number in a compound amount.
    suffix: str = ""
    tail: str = ""
    currency: str | None = None
    inherited_scale: int | None = None


def lexical(text):
    return text.lower().replace("ё", "е")


def overlaps(left, right, spans):
    return any(left < stop and start < right for start, stop in spans)


def masked_text(text):
    return MASK.sub(lambda match: " " * len(match[0]), text)


def word_spans(text, number_words, endings, limit, kind):
    tokens = list(WORDS.finditer(text))
    for i, head in enumerate(tokens):
        if lexical(head[0]) not in number_words:
            continue
        for j in range(i, min(i + limit, len(tokens))):
            token = tokens[j]
            word = lexical(token[0])
            if j > i and not text[tokens[j - 1].end():token.start()].isspace():
                break
            if word in number_words:
                yield Span(head.start(), token.end(), head.start(), token.end(), frozenset({kind}))
            elif j > i and word in endings:
                yield Span(head.start(), token.end(), head.start(), tokens[j - 1].end(),
                           frozenset({kind}), suffix=text[tokens[j - 1].end():token.end()])
                break
            else:
                break


def suffix_spans(text, base, pattern, kind):
    end = base.core_end
    for _ in range(2):
        match = pattern.match(text, end)
        if not match:
            break
        end = match.end()
        ends = (end - 1, end) if text[end - 1] == "." else (end,)
        for stop in ends:
            # Dot after an abbreviation belongs to one of the alternate spellings.
            next_is_letter = text[stop:stop + 1].isalpha()
            flags = frozenset({"suffix_inside_word"}) if next_is_letter else frozenset()
            yield replace(base, end=stop, suffix=text[base.core_end:stop],
                          kinds=frozenset({kind}), flags=flags)


def control_spans(text):
    """Generate candidates with a tag for each originating rule."""
    digits = list(DIGITS.finditer(masked_text(text)))
    for i, digit in enumerate(digits):
        start = digit.start()
        for j in range(i, min(i + 4, len(digits))):
            end = digits[j].end()
            if j > i and not CONTROL_GAP.fullmatch(text[digits[j - 1].end():digits[j].start()]):
                break
            span = Span(start, end, start, end, frozenset({"D" if i == j else "J"}))
            yield span
            yield from suffix_spans(text, span, CONTROL_UNIT, "U")
    yield from word_spans(text, CONTROL_WORDS, CONTROL_ENDS, 5, "W")


def unit_info(suffix):
    """Return amount scale, explicit currency and whether the unit is unclear."""
    unit = re.sub(r"[\s.]+", "", lexical(suffix))
    if not unit:
        return None, None, False
    if unit in SYMBOLS:
        return None, SYMBOLS[unit], False
    if unit in WORD_CURRENCIES or unit.startswith("руб"):
        return None, WORD_CURRENCIES.get(unit, "RUB"), False
    for ending in ("рублей", "рублями", "рубля", "рубль", "руб", "₽", "р", "$", "€"):
        if unit.endswith(ending) and len(unit) > len(ending):
            currency = SYMBOLS.get(ending, "RUB")
            unit = unit[:-len(ending)]
            break
    else:
        currency = None
    if unit in ("т", "к", "k", "тыс") or unit.startswith(("тысяч", "тыщ")):
        return 1000, currency, False
    if unit in ("млн", "мил", "лимон") or unit.startswith(("миллион", "лям")):
        return 1000000, currency, False
    if unit in ("м", "мл"):
        return None, currency, True
    return None, currency, True


def amount_options(core):
    """Parse a written number and keep both readings of a lone decimal separator."""
    if len(core) > 48:
        return (), "unparsed"
    if DIGITS.fullmatch(core):
        return (Decimal(core),), "integer"
    if re.fullmatch(r"\d{1,3}(?:[ \t\xa0\u202f\u2007\u2009'’]\d{3})+", core):
        return (Decimal("".join(DIGITS.findall(core))),), "grouped"
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3}){2,}", core):
        return (Decimal("".join(DIGITS.findall(core))),), "grouped"
    if re.fullmatch(r"\d+[.,]\d+", core):
        decimal = Decimal(core.replace(",", "."))
        first, last = re.split(r"[.,]", core)
        if len(last) == 3 and len(first) <= 3:
            return tuple(sorted({decimal, Decimal(first + last)})), "ambiguous_separator"
        return (decimal,), "decimal"
    if re.fullmatch(r"[а-яё]+(?:\s+[а-яё]+)*", core, re.I):
        words = lexical(core).split()
        if all(word in WORD_VALUES or word in WORD_SCALES for word in words):
            total = current = Decimal(0)
            pending = False
            order = None
            previous_scale = float("inf")
            for word in words:
                if word in WORD_SCALES:
                    scale = WORD_SCALES[word]
                    if scale >= previous_scale:
                        return (), "unparsed"
                    total += (current if pending else 1) * scale
                    previous_scale = scale
                    current, pending, order = Decimal(0), False, None
                else:
                    value = WORD_VALUES[word]
                    # Cardinal sequences combine descending hundreds, tens and units.
                    this_order = value.adjusted()
                    if order is not None and (this_order >= order or value in (Decimal("1.5"), 250)):
                        return (), "unparsed"
                    current += value
                    pending, order = True, this_order
            return (total + current,), "words"
    return (), "unparsed"


def extended_spans(text, control):
    """Additional syntactic forms fixed before reading labels."""
    clean = masked_text(text)
    digits = list(DIGITS.finditer(clean))
    numeric = [span for span in control if span.kinds & {"D", "J"}]
    # Apostrophes and less common grouping spaces. Each suffix group has three digits.
    for i, digit in enumerate(digits):
        if len(digit[0]) > 3:
            continue
        for j in range(i + 1, min(i + 4, len(digits))):
            gap = text[digits[j - 1].end():digits[j].start()]
            if len(digits[j][0]) != 3 or not (GROUP_GAP.fullmatch(gap) or CONTROL_GAP.fullmatch(gap)):
                break
            start, end = digit.start(), digits[j].end()
            if GROUP_GAP.search(text[start:end]):
                span = Span(start, end, start, end, frozenset({"v1_grouped"}))
                numeric.append(span)
                yield span
    number_words = WORD_VALUES.keys() | WORD_SCALES.keys()
    word_candidates = list(word_spans(clean, number_words, WORD_CURRENCIES, 6, "v1_words"))
    yield from word_candidates
    for base in [*numeric, *(span for span in word_candidates if not span.suffix)]:
        # A bare currency prefix stays in the raw span only if it was present.
        prefix = PREFIX.search(text, max(0, base.start - 32), base.start)
        if prefix:
            yield replace(base, start=prefix.start(), currency=SYMBOLS[prefix[0][0]],
                          kinds=frozenset({"v1_currency_prefix"}))
        suffixes = list(suffix_spans(text, base, UNIT, "v1_unit"))
        yield from suffixes
        for span in [base, *suffixes]:
            if span.flags or unit_info(span.suffix)[1]:
                continue
            scale = unit_info(span.suffix)[0]
            if not scale:
                core = lexical(text[span.core_start:span.core_end]).strip()
                scale = WORD_SCALES.get(core)
                if scale is None and core:
                    # The written words already include a multiplier.
                    scale = WORD_SCALES.get(core.split()[-1])
            if not scale:
                continue
            tail_match = NEXT_DIGITS.match(text, span.end)
            if not tail_match or len(tail_match[1]) > 3 or text[tail_match.end():tail_match.end()+1].isdigit():
                continue
            compound = replace(span, end=tail_match.end(), tail=tail_match[1],
                               kinds=frozenset({"v1_compound"}))
            yield compound
            money = UNIT.match(text, compound.end)
            if money and unit_info(money[0])[1] and not text[money.end():money.end()+1].isalpha():
                for end in ((money.end() - 1, money.end()) if money[0][-1] == "." else (money.end(),)):
                    yield replace(compound, end=end, currency=unit_info(money[0])[1])


def measurements(text, spans):
    """Annotate candidates without changing their original coordinates."""
    masks = [match.span() for match in MASK.finditer(text)]
    clean = masked_text(text)
    by_position = {}
    for span in spans:
        raw = text[span.start:span.end]
        if not raw or raw != raw.strip() or raw.endswith("?") or overlaps(span.start, span.end, masks):
            continue
        key = span.start, span.end
        old = by_position.get(key)
        if old is not None:
            # Prefer an analysis with a currency and a structured compound tail.
            rank = lambda item: (bool(item.tail), bool(item.currency), not item.flags,
                                 item.core_end - item.core_start)
            better = max((old, span), key=rank)
            span = replace(better, kinds=old.kinds | span.kinds, flags=old.flags | span.flags)
        by_position[key] = span

    by_start = defaultdict(list)
    by_core = defaultdict(list)
    for span in by_position.values():
        by_start[span.start].append(span)
        by_core[span.core_start, span.core_end].append(span)
    range_flags = defaultdict(set)
    inherited = defaultdict(set)
    for lower in by_position.values():
        gap = RANGE_GAP.match(text, lower.end)
        if not gap or overlaps(lower.end, gap.end(), masks):
            continue
        for upper in by_start.get(gap.end(), []):
            if lower.core_end > upper.core_start:
                continue
            # Do not turn a trailing part of a decimal into a separate range endpoint.
            if lower.start >= 2 and text[lower.start - 1] in ".," and text[lower.start - 2].isdigit():
                continue
            range_flags[lower.start, lower.end].add("range_lower")
            for alternate in by_core[upper.core_start, upper.core_end]:
                range_flags[alternate.start, alternate.end].add("range_upper")
            scale, _, _ = unit_info(upper.suffix)
            if scale and not upper.flags and not lower.suffix:
                inherited[lower.start, lower.end].add(scale)

    contexts = {
        "time": [m.span() for m in CLOCK.finditer(text)],
        "phone": [m.span() for m in PHONE.finditer(text)],
        "dimension": [m.span() for m in SIZE.finditer(text)],
        "date": [m.span() for m in DATE.finditer(text)],
    }
    for key, span in sorted(by_position.items()):
        core = text[span.core_start:span.core_end]
        if core and core[0].isdecimal():
            avito.require(
                not clean[max(0, span.core_start - 1):span.core_start].isdecimal()
                and not clean[span.core_end:span.core_end + 1].isdecimal(),
                "Candidate cuts a group of digits",
            )
        flags = set(span.flags) | range_flags[key]
        for flag, positions in contexts.items():
            if overlaps(*key, positions):
                flags.add(flag)
        if DIMENSION.match(text, span.core_end):
            flags.add("dimension")
        if RATE.match(text, span.end) or RATE.match(text, span.core_end):
            flags.add("rate")
        if re.fullmatch(r"(?:19[0-9]{2}|20[0-9]{2})", core):
            flags.add("year_like")
        context = text[max(0, span.start - 32):span.end + 32]
        flags.update(flag for flag, pattern in MARKERS.items() if pattern.search(context))
        scale = next(iter(inherited[key])) if len(inherited[key]) == 1 else None
        yield replace(span, flags=frozenset(flags), inherited_scale=scale)


def numeric_features(text, span):
    core = text[span.core_start:span.core_end]
    values, notation = amount_options(core)
    scale, suffix_currency, weak = unit_info(span.suffix)
    currency = span.currency or suffix_currency
    if span.currency and suffix_currency and span.currency != suffix_currency:
        weak = True
        currency = None
    if "suffix_inside_word" in span.flags:
        weak = True
    scale = scale or span.inherited_scale
    explicit_scale = bool(scale or any(word in WORD_SCALES for word in lexical(core).split()))
    lexical_scale = lexical(core).split()[-1:]
    if lexical_scale and WORD_VALUES.get(lexical_scale[0], 0) >= 1000:
        explicit_scale = True

    with localcontext() as precision:
        precision.prec = 64
        if scale and not weak:
            values = tuple(value * scale for value in values)
        if span.tail and values and not weak:
            compound_scale = scale or WORD_SCALES.get(lexical(core).split()[-1])
            tail = Decimal(span.tail)
            if compound_scale and lexical(core) in LEADING_MULTIPLIERS:
                values = (tail * compound_scale,)
                explicit_scale = True
                notation = "leading_multiplier"
            elif compound_scale:
                # «1 млн 200» could mean 1,200,000 or literally 1,000,200.
                short_scale = Decimal(compound_scale) / 1000
                values = tuple(sorted({value + extra for value in values
                                       for extra in (tail, tail * short_scale)}))
                notation = "compound"
    if not values:
        confidence = "unparsed"
    elif weak or len(values) > 1:
        confidence = "ambiguous"
    elif span.inherited_scale and not span.suffix:
        confidence = "range_inferred"
    elif explicit_scale or currency:
        confidence = "explicit"
    else:
        confidence = "unknown_scale"
    rounded = bool(values) and all(
        numerator % (100 * denominator) == 0
        for numerator, denominator in (value.as_integer_ratio() for value in values)
    )
    return {
        "notation": notation, "currency": currency, "multiplier": scale if not weak else None,
        "confidence": confidence,
        "unknown_scale": not bool(currency or explicit_scale) or weak,
        "values": [str(value) for value in values],
        "orders": sorted({value.adjusted() for value in values if value > 0}),
        "log1p": [round(math.log1p(float(value)), 8) for value in values],
        "rounded_100": rounded,
        "digits": sum(char.isdecimal() for char in text[span.start:span.end]),
    }


def eligible_amount(occurrence):
    if set(occurrence["flags"]) & {"suffix_inside_word", "dimension", "time", "rate", "date", "phone"}:
        return None
    if occurrence["confidence"] not in {"explicit", "range_inferred"}:
        return None
    currency = occurrence["currency"] or "unspecified"
    return currency, Decimal(occurrence["values"][0])


def add_comparisons(occurrences, sellers):
    buyer_values = defaultdict(set)
    seller_positions = defaultdict(list)
    for occurrence in occurrences:
        amount = eligible_amount(occurrence)
        if amount:
            buyer_values[amount[0]].add(amount[1])
    for occurrence in sellers:
        amount = eligible_amount(occurrence)
        if amount and amount[0] != "unspecified" and occurrence["confidence"] == "explicit":
            seller_positions[amount[0]].append(
                (occurrence["msg_idx"], -(occurrence["end"] - occurrence["start"]), occurrence["start"], amount[1])
            )
    ranked = {currency: sorted(values) for currency, values in buyer_values.items()}
    sellers_by_currency = {}
    for currency, positions in seller_positions.items():
        per_message = {}
        for idx, _, _, value in sorted(positions):
            per_message.setdefault(idx, value)
        sellers_by_currency[currency] = sorted(per_message.items())

    for occurrence in occurrences:
        occurrence.update(buyer_relative_rank=None, seller_before=None, seller_after=None)
        amount = eligible_amount(occurrence)
        if not amount:
            continue
        currency, value = amount
        values = ranked[currency]
        if len(values) > 1:
            occurrence["buyer_relative_rank"] = bisect_left(values, value) / (len(values) - 1)
        prices = sellers_by_currency.get(currency, [])
        index = bisect_left(prices, (occurrence["msg_idx"],))
        for name, neighbor in (("seller_before", index - 1), ("seller_after", index)):
            if 0 <= neighbor < len(prices):
                msg_idx, seller_value = prices[neighbor]
                with localcontext() as precision:
                    precision.prec = 64
                    occurrence[name] = {
                        "turn_distance": abs(occurrence["msg_idx"] - msg_idx),
                        "difference": str(value - seller_value),
                        "ratio": float(value / seller_value) if seller_value else None,
                    }


def generate(messages):
    """Return raw alternatives with every distinct buyer occurrence, plus E0 sets."""
    controls = {name: set() for name in STAGES[:-1]}
    buyers = []
    sellers = []
    for msg_idx, message in enumerate(messages):
        text = message.text
        control = list(control_spans(text))
        if not message.side:
            for span in control:
                stage = next(iter(span.kinds))
                controls[stage].add(text[span.start:span.end])
        for span in measurements(text, [*control, *extended_spans(text, control)]):
            occurrence = {
                "msg_idx": msg_idx, "start": span.start, "end": span.end,
                "raw": text[span.start:span.end],
                "core_start": span.core_start, "core_end": span.core_end,
                "base": text[span.core_start:span.core_end], "suffix": span.suffix,
                "tail": span.tail, "inherited_scale": span.inherited_scale,
                "kinds": sorted(span.kinds), "flags": sorted(span.flags),
                **numeric_features(text, span),
            }
            (sellers if message.side else buyers).append(occurrence)
    for prior, current in zip(STAGES[:-2], STAGES[1:-1]):
        controls[current].update(controls[prior])

    add_comparisons(buyers, sellers)
    alternatives = defaultdict(list)
    for occurrence in buyers:
        alternatives[occurrence.pop("raw")].append(occurrence)
    return [{"raw": raw, "occurrences": occurrences}
            for raw, occurrences in alternatives.items()], controls


def validate_coordinates(messages, alternatives):
    seen = set()
    raw_seen = set()
    checked = 0
    mask_positions = [[m.span() for m in MASK.finditer(message.text)] for message in messages]
    for candidate in alternatives:
        raw = candidate["raw"]
        avito.require(raw and raw == raw.strip() and not raw.endswith("?")
                      and raw not in raw_seen and candidate["occurrences"], "Invalid raw alternative")
        raw_seen.add(raw)
        for occurrence in candidate["occurrences"]:
            idx, start, end = (occurrence[k] for k in ("msg_idx", "start", "end"))
            avito.require(0 <= idx < len(messages), "Message index out of bounds")
            message = messages[idx]
            core_start, core_end = occurrence["core_start"], occurrence["core_end"]
            key = idx, start, end
            avito.require(not message.side and key not in seen
                          and 0 <= start <= core_start < core_end <= end <= len(message.text)
                          and message.text[start:end] == raw
                          and message.text[core_start:core_end] == occurrence["base"]
                          and not overlaps(start, end, mask_positions[idx]),
                          "Invalid or duplicate candidate coordinates")
            seen.add(key)
            checked += 1
    return checked


def align_target(target, alternatives):
    """Join a label by exact raw string after generation."""
    if target is None:
        return None
    if target == avito.NONE:
        return avito.NONE
    return "HIT" if any(item["raw"] == target for item in alternatives) else "MISS"
