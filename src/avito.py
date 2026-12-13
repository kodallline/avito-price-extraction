"""Чтение данных, очистка, групповое разбиение и точная метрика."""

from contextlib import contextmanager
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest
import csv
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata
import zipfile

VERTICALS = ("Goods", "Transport", "Realty", "Services")
SPLITS = ("train", "val", "test")
NONE = "NONE"
ARCHIVE = Path("input.zip")
ARCHIVE_SHA = "fd01547316c90b6f57f18a015ae4ba2ca44b72132365900a5c03c6a5cfcd7a73"
EXPECTED = {
    "train": ((4974, 5990, 4556, 4356), (1921, 2958, 1339, 560)),
    "val": ((908, 1433, 687, 593), (315, 745, 157, 47)),
    "test": ((911, 1298, 580, 560), None),
}


@dataclass(frozen=True, slots=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True, slots=True)
class Record:
    split: str
    row0: int
    chat_id: str
    vertical: str
    payload: str
    messages: tuple[Message, ...]
    target: str | None

    @property
    def key(self):
        return self.split, self.row0


@dataclass(frozen=True, slots=True)
class Prediction:
    split: str
    row0: int
    chat_id: str
    vertical: str
    target_price: str


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


@contextmanager
def open_split(path, split):
    path = Path(path)
    if path.is_dir():
        with (path / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            yield stream
    else:
        with zipfile.ZipFile(path) as archive:
            require(sorted(archive.namelist()) == sorted(f"{s}.csv" for s in SPLITS),
                    "Unexpected ZIP member list")
            with io.TextIOWrapper(archive.open(f"{split}.csv"), encoding="utf-8", newline="") as stream:
                yield stream


def load_records(path, splits=SPLITS):
    records = {}
    for split in splits:
        fields = ["chat_id", "vertical", "payload"]
        if split != "test":
            fields.append("target")
        with open_split(path, split) as stream:
            reader = csv.DictReader(stream, strict=True)
            require(reader.fieldnames == fields, f"Unexpected header in {split}")
            rows = []
            for row0, row in enumerate(reader):
                where = f"{split}:{row0}"
                require(None not in row and all(isinstance(row[f], str) for f in fields),
                        f"Malformed CSV record at {where}")
                require(bool(row["chat_id"].strip()), f"Empty chat_id at {where}")
                require(row["vertical"] in VERTICALS, f"Invalid vertical at {where}")
                target = row.get("target")
                require(target is None or bool(target.strip()), f"Empty target at {where}")
                try:
                    messages = json.loads(row["payload"])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid payload JSON at {where}") from exc
                require(isinstance(messages, list), f"Payload must be a list at {where}")
                require(all(isinstance(m, dict) and type(m.get("side")) is bool
                            and isinstance(m.get("text"), str) for m in messages),
                        f"Invalid message fields at {where}")
                rows.append(Record(split, row0, row["chat_id"], row["vertical"],
                                   row["payload"],
                                   tuple(Message(m["side"], m["text"]) for m in messages),
                                   target))
            records[split] = rows
    return records

def valid_key(split, row0):
    return isinstance(split, str) and split in SPLITS and type(row0) is int and row0 >= 0


def evaluate(records, predictions):
    """Score exactly one prediction per (split, row0), checking ID and vertical."""
    gold = {}
    for row in records:
        require(valid_key(row.split, row.row0), "Invalid reference key")
        require(row.key not in gold, f"Duplicate reference key {row.key}")
        require(isinstance(row.chat_id, str) and bool(row.chat_id.strip())
                and row.vertical in VERTICALS and isinstance(row.target, str)
                and bool(row.target.strip()), f"Invalid reference at {row.key}")
        gold[row.key] = row

    counts = {v: Counter() for v in VERTICALS}
    seen = set()
    for pred in predictions:
        require(valid_key(pred.split, pred.row0), "Invalid prediction key")
        key = pred.split, pred.row0
        require(key in gold and key not in seen, f"Unknown or duplicate prediction key {key}")
        row = gold[key]
        require(isinstance(pred.chat_id, str) and pred.chat_id == row.chat_id
                and isinstance(pred.vertical, str) and pred.vertical == row.vertical,
                f"Prediction identity mismatch at {key}")
        value = pred.target_price
        require(isinstance(value, str) and bool(value.strip()), f"Invalid prediction at {key}")
        seen.add(key)
        actual_positive = row.target != NONE
        predicted_positive = value != NONE
        exact = predicted_positive and value == row.target
        count = counts[row.vertical]
        count["P"] += predicted_positive
        count["T"] += actual_positive
        count["C"] += exact
        count["wrong"] += actual_positive and predicted_positive and not exact
    require(len(seen) == len(gold), f"Missing predictions for {len(gold) - len(seen)} records")

    by_vertical = {}
    for vertical, n in counts.items():
        p, t, c, wrong = (n[k] for k in ("P", "T", "C", "wrong"))
        by_vertical[vertical] = {
            "P": p, "T": t, "C": c, "wrong": wrong,
            "FP0": p - c - wrong, "FN0": t - c - wrong,
            "precision": c / p if p else None,
            "recall": c / t if t else None,
            "f1": 2 * c / (p + t) if p + t else 0.0,
            "undefined": p + t == 0,
        }
    return {"by_vertical": by_vertical,
            "macro_f1": sum(v["f1"] for v in by_vertical.values()) / len(VERTICALS)}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def text_keys(row):
    history = tuple((m.side, normalize(m.text)) for m in row.messages)
    buyer = " ".join(text for side, text in history if not side and text)
    return history, buyer


DIGITS = re.compile(r"\d+")
MASK = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")


def clean_train(train, val, keys):
    by_id = defaultdict(list)
    for row in train:
        by_id[row.chat_id].append(row)
    excluded = {}
    conflicts = []
    for rows in by_id.values():
        if len(rows) == 1:
            continue
        first, *rest = rows
        require(all((r.payload, r.vertical) == (first.payload, first.vertical) for r in rest),
                "Repeated train ID has a differing payload or vertical")
        if any(row.target != first.target for row in rest):
            conflicts.append([r.row0 for r in rows])
            excluded.update((r.row0, "conflicting_target") for r in rows)
        else:
            excluded.update((r.row0, "duplicate_id") for r in rest)

    stages = {"raw": len(train), "after_id_cleanup": len(train) - len(excluded)}
    require(stages["after_id_cleanup"] == 19863
            and Counter(excluded.values()) == {"duplicate_id": 7, "conflicting_target": 6}
            and conflicts == [[260, 12558], [4301, 4361], [7944, 17676]],
            "Train ID cleanup differs from E0")
    val_history = {keys[r.key][0] for r in val}
    val_long = {keys[r.key][1] for r in val if len(keys[r.key][1]) >= 40}
    for row in train:
        if row.row0 not in excluded and keys[row.key][0] in val_history:
            excluded[row.row0] = "val_history_overlap"
    stages["after_val_history"] = len(train) - len(excluded)
    for row in train:
        if row.row0 not in excluded and keys[row.key][1] in val_long:
            excluded[row.row0] = "val_buyer_overlap"
    kept = [row for row in train if row.row0 not in excluded]
    stages["after_val_buyer"] = len(kept)
    positives = Counter(r.vertical for r in kept if r.target != NONE)
    require(stages["after_val_history"] == 19859 and len(kept) == 19806
            and tuple(positives[v] for v in VERTICALS) == (1921, 2949, 1339, 559),
            "Filtered train counts differ from the expected counts")
    return kept, excluded, {
        "stages": stages, "excluded_by_reason": dict(Counter(excluded.values())),
        "conflicting_row0": conflicts, "T": sum(positives.values()),
        "T_by_vertical": dict(positives),
    }


def group_keys(row, keys):
    history, buyer = keys[row.key]
    yield "id", row.chat_id
    yield "H", history
    if len(buyer) >= 40:
        yield "L", buyer


def group_rows(rows, keys):
    """Union matching IDs and text keys, using the smallest row0 as root."""
    parents = {row.row0: row.row0 for row in rows}

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first = {}
    for row in rows:
        for key in group_keys(row, keys):
            left, right = root(row.row0), root(first.setdefault(key, row.row0))
            parents[max(left, right)] = min(left, right)
    return {r.row0: root(r.row0) for r in rows}


def stress_keys(row, keys):
    history, buyer = keys[row.key]
    short = buyer if 0 < len(buyer) < 40 else None
    template = tuple((side, DIGITS.sub("#", text)) for side, text in history)
    return short, template


def fold_summary(fit, holdout, groups, keys):
    fit_groups = {groups[r.row0] for r in fit}
    holdout_groups = {groups[r.row0] for r in holdout}
    group_overlap = len(fit_groups & holdout_groups)
    fit_keys = {key for row in fit for key in group_keys(row, keys)}
    key_overlap = len(fit_keys & {key for row in holdout for key in group_keys(row, keys)})
    require(group_overlap == key_overlap == 0, "Train-to-holdout group or key leakage")
    fit_stress = [stress_keys(row, keys) for row in fit]
    short_buyers = {short for short, _ in fit_stress if short}
    templates = {template for _, template in fit_stress}
    holdout_stress = [stress_keys(row, keys) for row in holdout]
    strata = Counter((r.vertical, r.target != NONE) for r in holdout)
    require(len(strata) == 8, "Missing vertical/target stratum in holdout")
    return {
        "fit_rows": len(fit), "holdout_rows": len(holdout),
        "fit_groups": len(fit_groups), "holdout_groups": len(holdout_groups),
        "shared_groups": group_overlap, "shared_id_or_history_keys": key_overlap,
        "T": sum(r.target != NONE for r in holdout),
        "holdout_by_vertical": {
            v: {"T": strata[v, True], "NONE": strata[v, False]} for v in VERTICALS
        },
        "holdout_matching_fit_short_buyer": sum(short in short_buyers for short, _ in holdout_stress),
        "holdout_matching_fit_numeric_template": sum(template in templates for _, template in holdout_stress),
    }


def assign_folds(rows, groups, keys, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    strata = [2 * VERTICALS.index(r.vertical) + (r.target != NONE) for r in rows]
    folds = {}
    reports = []
    for fold, (fit_idx, holdout_idx) in enumerate(
        splitter.split(rows, strata, [groups[r.row0] for r in rows])
    ):
        fit = [rows[i] for i in fit_idx]
        holdout = [rows[i] for i in holdout_idx]
        require(not any(r.row0 in folds for r in holdout), "Repeated holdout record")
        folds.update((r.row0, fold) for r in holdout)
        reports.append({"fold": fold, **fold_summary(fit, holdout, groups, keys)})
    require(set(folds) == {r.row0 for r in rows}, "Incomplete fold assignment")
    return folds, reports


def manifest_bytes(records, excluded, groups, folds):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(("split", "row0", "chat_id", "vertical", "group_id", "fold", "use", "reason"))
    for split, rows in records.items():
        for row in rows:
            used = split == "train" and row.row0 in folds
            reason = excluded.get(row.row0, "") if split == "train" else split
            writer.writerow((split, row.row0, row.chat_id, row.vertical,
                             groups[row.row0] if used else "", folds[row.row0] if used else "",
                             int(used), reason))
    return stream.getvalue().encode("utf-8")


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
