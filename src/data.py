import csv
import json
import re
from pathlib import Path

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
NONE = "NONE"


def find_data_dir():
    for p in (Path("data"), Path(".")):
        if all((p / f"{n}.csv").exists() for n in ("train", "val", "test")):
            return p
    raise FileNotFoundError("Put train.csv, val.csv and test.csv into data/ (or next to the notebook)")


def load(data_dir, name):
    with (Path(data_dir) / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("target", NONE)
    return rows


def messages(row):
    return json.loads(row["payload"])


def macro_f1(rows, preds, ids=None):
    ids = range(len(rows)) if ids is None else ids
    scores = {}
    for v in VERTICALS:
        ix = [i for i in ids if rows[i]["vertical"] == v]
        T = sum(rows[i]["target"] != NONE for i in ix)
        P = sum(preds[i] != NONE for i in ix)
        C = sum(preds[i] != NONE and preds[i] == rows[i]["target"] for i in ix)
        scores[v] = 2 * C / (P + T) if P + T else 0.0
    return sum(scores.values()) / len(scores), scores


def dialogue(row):
    text = row["vertical"] + "\n"
    buyers, gold_spans = [], set()
    gold = row["target"]
    for m in messages(row):
        text += "Продавец: " if m["side"] else "Покупатель: "
        start = len(text)
        phrase = m["text"]
        text += phrase + "\n"
        if m["side"]:
            continue
        buyers.append((start, start + len(phrase)))
        if gold != NONE:
            pos = phrase.find(gold)
            while pos >= 0:
                gold_spans.add((start + pos, start + pos + len(gold)))
                pos = phrase.find(gold, pos + 1)
    return text, buyers, gold_spans


NUM_WORD = re.compile(
    r"\d|тыс|тыщ|сот|сто|двест|трист|пятьсот|миллион|милион|мильон|млн|млрд|лям|лимон|косар|полтин|пол\b|"
    r"пар[уы]|один|одн|единич|дв[аеу]|тр[иёе]|четыр|пят|шест|сем|восем|девят|десят|сорок|двадцат|тридцат|полтор|тысяч",
    re.I)


def looks_like_price(s):
    return bool(NUM_WORD.search(s))
