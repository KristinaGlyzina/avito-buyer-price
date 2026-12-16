import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .candidates import magnitude, mask, shape, spans
from .data import NONE, VERTICALS

SCALAR_NAMES = ['vertical_index', 'log_number', 'log_amount', 'span_len', 'message_len', 'n_left_tokens', 'n_right_tokens', 'n_messages', 'message_index', 'message_position', 'n_unique_candidates', 'n_candidates', 'is_integer', 'divisible_by_10', 'divisible_by_100', 'divisible_by_1000', 'looks_like_year', 'suffix_len', 'n_digit_groups', 'has_number', 'has_rouble_sign', 'has_unit_suffix', 'is_max_number', 'is_max_amount', 'inside_longer_candidate', 'contains_shorter_candidate', 'after_price_word', 'za_in_last_4_words', 'starts_message', 'ends_message', 'question_after', 'prev_seller_len', 'next_seller_len', 'in_prev_seller_message', 'in_next_seller_message', 'dash_after', 'dash_before', 'n_distinct_values', 'letter_before', 'letter_after', 'buyer_offer_words', 'seller_reaction_words']
BINARY_FEATURES = ['is_integer', 'divisible_by_10', 'divisible_by_100', 'divisible_by_1000', 'looks_like_year', 'has_number', 'has_unit_suffix', 'is_max_number', 'is_max_amount', 'inside_longer_candidate', 'contains_shorter_candidate', 'after_price_word', 'za_in_last_4_words', 'starts_message', 'ends_message', 'question_after', 'in_prev_seller_message', 'in_next_seller_message', 'dash_after', 'dash_before', 'letter_before', 'letter_after', 'buyer_offer_words', 'seller_reaction_words']
BINARY_INDEX = [SCALAR_NAMES.index(n) for n in BINARY_FEATURES]

@lru_cache(maxsize=65536)
def tokens(s):
    return tuple(re.findall(r"[а-яa-zё]+|\d+|[^\w\s]", s.lower().replace("ё", "е")))


def tok(s):
    return "#" if s.isdigit() else s


def smallword(x):
    return tok(x)[:5]


def bag(f, p, ts, scale=1):
    for w in sorted(set(ts)):
        f[p + tok(w)] = scale
        if w.isalpha() and len(w) > 4:
            f[p + "~" + w[:4]] = scale


def features(r):
    v = r["vertical"]
    ms = [(m["side"], mask(m["text"]), m["text"]) for m in json.loads(r["payload"])]
    cs = [
        (i, a, b, orig[a:b])
        for i, (side, s, orig) in enumerate(ms)
        if not side
        for a, b in spans(s)
    ]
    allvals = [magnitude(c[3]) for c in cs]
    rawvals = [x[0] for x in allvals]
    unique = {c[3] for c in cs}
    for (i, a, b, ans), (base, amt) in zip(cs, allvals):
        s = ms[i][1]
        l, rgt = tokens(s[:a]), tokens(s[b:])
        lt, rt = list(map(tok, l)), list(map(tok, rgt))
        f = {}

        def add(*keys):
            for k in keys:
                f[k] = 1

        ctx = lt + ["@"] + rt
        seller1 = next((msg for side, msg, _ in ms[i + 1 :] if side), "")
        seller0 = next((msg for side, msg, _ in reversed(ms[:i]) if side), "")
        for p, ts in [("l", list(reversed(lt[-5:]))), ("r", rt[:5])]:
            for n, w in enumerate(ts):
                add(f"{p}{n}:{w}", f"{p}{n}~{smallword(w)}")
            for n in (1, 2, 3):
                add(p + "=" + " ".join(map(smallword, ts[:n])))
            add(p + "char" + "".join(ts[:1])[:2], p + "len" + str(min(5, len(ts))))
        bag(f, "m", ctx)
        bag(f, "near", lt[-5:] + rt[:5])
        bag(f, "reply", tokens(seller1)[:45], 0.65)
        bag(f, "prior", tokens(seller0)[-45:], 0.6)
        for k in range(len(ctx) - 1):
            add("bi" + smallword(ctx[k]) + " " + smallword(ctx[k + 1]))
        form = shape(ans)
        a0 = ans.lower()
        suff = re.sub(r"^[\d\s.,]+", "", a0)
        add(
            "form" + form,
            "v" + v,
            "num" + str(int(base)) if base < 2050 else "large",
            "tail" + suff,
            "rawlen" + str(len(str(int(base)))),
            "lbound" + s[max(0, a - 1) : a].lower(),
            "rbound" + s[b : b + 1].lower(),
        )
        scalar = [
            VERTICALS.index(v),
            math.log1p(base),
            math.log1p(amt),
            len(ans),
            len(s),
            len(lt),
            len(rt),
            len(ms),
            i,
            i / max(len(ms) - 1, 1),
            len(unique),
            len(cs),
            base == round(base),
            base % 10 == 0,
            base % 100 == 0,
            base % 1000 == 0,
            1900 <= base <= 2035,
            len(suff),
            len(re.findall(r"\d+", ans)),
            bool(base),
            ("₽" in ans),
            "@" in form and form != "@",
            base == max(rawvals),
            amt == max(t[1] for t in allvals),
            any(j == i and a2 <= a and b2 >= b and (a2, b2) != (a, b) for j, a2, b2, _ in cs),
            any(j == i and a2 >= a and b2 <= b and (a2, b2) != (a, b) for j, a2, b2, _ in cs),
            bool(lt and lt[-1] in ("за", "до", "по", "максимум", "бюджет")),
            "за" in lt[-4:],
            not lt,
            not rt,
            "?" in rt,
            len(seller0),
            len(seller1),
            ans.lower() in seller0.lower(),
            ans.lower() in seller1.lower(),
            bool(re.match(r"\s*[-–—]", s[b:])),
            bool(re.search(r"[-–—]\s*$", s[:a])),
            len(set(t for t in rawvals if t > 0)),
            bool(a and s[a - 1].isalpha()),
            bool(b < len(s) and s[b].isalpha()),
            bool(
                re.search(
                    r"заб[еи]|отда|отда[дт]|уступ|возьм|бюджет|предлож|готов|выкуп|беру|купл|рассмотр",
                    s,
                    re.I,
                )
            ),
            bool(
                re.search(
                    r"дорого|дешевле|нет|мало|торг|отдам|готов|уступ|прод|интересно", seller1, re.I
                )
            ),
        ]
        for j in BINARY_INDEX:
            add("b" + str(j) + str(int(scalar[j])))
        size = str(min(10, len(lt) + len(rt)))
        add("msglen" + size, "msize" + str(min(12, len(ms))), "u" + str(min(10, len(unique))))
        for k in list(f):
            if k.startswith(("form", "l0", "r0", "b", "msglen", "rawlen", "num", "tail")):
                f[v + k] = 0.55
        comparisons = amount_features(cs, allvals, i, a, b, base, amt)
        yield ans, f, scalar + comparisons


def prepare(rows):
    h = FeatureHasher(n_features=2**19, input_type="dict", dtype=np.float32)
    acc = []
    blocks = []
    dense = []
    inds = []
    ans = []
    for idx, r in enumerate(rows):
        for a, f, x in features(r):
            acc.append(f)
            dense.append(x)
            inds.append(idx)
            ans.append(a)
            if len(acc) >= 250:
                blocks.append(h.transform(acc))
                acc = []
    if acc:
        blocks.append(h.transform(acc))
    return vstack(blocks), np.asarray(dense, np.float32), np.array(inds), ans


def amount_features(candidates, values, msg, start, end, base, amount):
    earlier, later = [], []
    for (j, a, b, _), (other_base, other_amount) in zip(candidates, values):
        if not base or not other_base or (j == msg and a < end and start < b):
            continue
        side = earlier if (j, a) < (msg, start) else later
        side.append((other_base, other_amount))
    result = []
    for peers in (earlier, later):
        result.extend(
            [
                len(peers),
                any(x > base for x, _ in peers),
                any(x < base for x, _ in peers),
                any(v > amount for _, v in peers),
                any(v < amount for _, v in peers),
            ]
        )
    return result


def group_chats(rows):
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for col in ("chat_id", "payload"):
            prev = seen.setdefault((col, row[col]), i)
            parents[root(i)] = root(prev)
    return np.array([root(i) for i in range(len(rows))])


def splits(ids, rows, groups, n, seed):
    strata = [rows[i]["vertical"] + str(rows[i]["target"] == "NONE") for i in ids]
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for a, b in splitter.split(ids, strata, groups[ids]):
        yield ids[a], ids[b]


def best_per_chat(indices, names, scores):
    best = {}
    for i, name, score in zip(indices, names, scores):
        if i not in best or score > best[i][1]:
            best[i] = (name, score)
    return best


def thresholds(ids, rows, best):
    cuts = {}
    for v in VERTICALS:
        sample = [i for i in ids if rows[i]["vertical"] == v]
        total = sum(rows[i]["target"] != "NONE" for i in sample)
        curve = []
        for cut in np.arange(0.16, 0.71, 0.025):
            accepted = [i for i in sample if i in best and best[i][1] >= cut]
            correct = sum(best[i][0] == rows[i]["target"] for i in accepted)
            curve.append((2 * correct / max(1, total + len(accepted)), cut))
        peak = max(x for x, _ in curve)
        cuts[v] = np.median([t for x, t in curve if x >= peak - 0.0015])
    return cuts


def competition(indices, names, scores):
    features = []
    bounds = np.r_[0, np.flatnonzero(np.diff(indices)) + 1, len(indices)]
    for lo, hi in zip(bounds, bounds[1:]):
        unique = {}
        for j in range(lo, hi):
            unique[names[j]] = max(scores[j], unique.get(names[j], -np.inf))
        ranked = sorted(unique, key=unique.get, reverse=True)
        highest = magnitude(ranked[0])[1]
        for j in range(lo, hi):
            name = names[j]
            other = next((unique[n] for n in ranked[:2] if n != name), -14)
            features.append(
                [
                    scores[j],
                    other,
                    scores[j] - other,
                    unique[name],
                    math.log((1 + magnitude(name)[1]) / (1 + highest)),
                ]
            )
    return np.array(features)


@dataclass
class SkResult:
    rows: list
    chat: np.ndarray
    names: np.ndarray
    prob: np.ndarray
    raw: np.ndarray
    cuts: dict
    best: dict

    def predict(self, i):
        text, score = self.best.get(i, (NONE, 0))
        return text if score >= self.cuts[self.rows[i]["vertical"]] else NONE


def fit_score(train, val, test):
    rows = train + val + test
    X, numeric, chat, names = prepare(rows)
    names = np.asarray(names)
    y = np.array([rows[i].get("target") == a for i, a in zip(chat, names)])
    train_ids = np.arange(len(train))
    folds = list(splits(train_ids, train, group_chats(train), 4, 21))
    fold = np.full(len(rows), -1)
    for k, (_, held) in enumerate(folds):
        fold[held] = k
    fold = fold[chat]
    training = fold >= 0

    def linear_scores(source, dest):
        model = LogisticRegression(solver="liblinear", C=0.32, max_iter=150, random_state=2)
        model.fit(X[source], y[source])
        return model.decision_function(X[dest])

    def boost_scores(source, dest, scores):
        extra = competition(chat, names, scores)
        features = np.column_stack([numeric, extra])
        model = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=0.07,
            l2_regularization=4, early_stopping=False, random_state=44)
        model.fit(features[source], y[source])
        return model.predict_proba(features[dest])[:, 1]

    raw = np.zeros(len(chat))
    prob = np.zeros(len(chat))
    for k in range(len(folds)):
        held = fold == k
        raw[held] = linear_scores(training & ~held, held)

    inner = [raw.copy() for _ in folds]
    for k in range(len(folds)):
        for j in range(k):
            pair = (fold == k) | (fold == j)
            scores = linear_scores(training & ~pair, pair)
            inner[k][fold == j] = scores[fold[pair] == j]
            inner[j][fold == k] = scores[fold[pair] == k]
    for k, scores in enumerate(inner):
        held = fold == k
        prob[held] = boost_scores(training & ~held, held, scores)

    cuts = thresholds(train_ids, train, best_per_chat(chat[training], names[training], prob[training]))
    raw[~training] = linear_scores(training, ~training)
    prob[~training] = boost_scores(training, ~training, raw)
    return SkResult(rows, chat, names, prob, raw, cuts, best_per_chat(chat, names, prob))
