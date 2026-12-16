import json
import zlib
from collections import defaultdict

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .candidates import magnitude, mask, spans
from .data import NONE, VERTICALS, dialogue, looks_like_price, macro_f1
from .sk_scorer import group_chats
from .spans import message_starts, span_score, top_span

FEATURES = ["sk_prob", "sk_logit", "sk_gap_to_best", "sk_best_prob", "sk_is_best",
            "bert_score", "bert_gap_to_best", "bert_best_score", "bert_top_score", "bert_is_best", "bert_exact_span",
            "models_agree", "from_bert_only", "n_candidates", "vertical", "is_max_amount"]
SK_ONLY = ["sk_prob", "sk_logit", "sk_gap_to_best", "sk_best_prob", "sk_is_best",
           "n_candidates", "vertical", "is_max_amount"]
VERTICAL = FEATURES.index("vertical")


def candidate_table(sk, rows, offset, windows):
    order = defaultdict(list)
    for idx in np.flatnonzero((sk.chat >= offset) & (sk.chat < offset + len(rows))):
        order[int(sk.chat[idx]) - offset].append(idx)
    X, y, grp, cand = [], [], [], []
    for ri, row in enumerate(rows):
        text = dialogue(row)[0]
        starts = message_starts(row)
        wins = windows.get(ri, [])
        msgs = json.loads(row["payload"])
        positions = [(i, a, b) for i, m in enumerate(msgs) if not m["side"] for a, b in spans(mask(m["text"]))]
        idxs = order.get(ri, [])
        assert len(positions) == len(idxs), row["chat_id"]
        c = {}
        for (i, a, b), idx in zip(positions, idxs):
            d = c.setdefault(sk.names[idx], dict(p=-1.0, r=-30.0, b=-30.0, ex=0, extra=0))
            d["p"] = max(d["p"], float(sk.prob[idx])); d["r"] = max(d["r"], float(sk.raw[idx]))
            bs, ex = span_score(wins, starts[i] + a, starts[i] + b)
            if bs > d["b"]:
                d["b"], d["ex"] = bs, ex
        top_score, top_text = top_span(wins, text)
        if top_text and looks_like_price(top_text) and top_text not in c:
            c[top_text] = dict(p=-1.0, r=-30.0, b=top_score, ex=1, extra=1)
        if not c:
            continue
        sk_best = max(c, key=lambda k: c[k]["p"]); b_best = max(c, key=lambda k: c[k]["b"])
        amounts = {k: magnitude(k)[1] for k in c}; amax = max(amounts.values())
        for k, d in c.items():
            X.append([d["p"], d["r"], c[sk_best]["p"] - d["p"], c[sk_best]["p"], int(k == sk_best),
                      d["b"], c[b_best]["b"] - d["b"], c[b_best]["b"], top_score, int(k == b_best), d["ex"],
                      int(sk_best == b_best), d["extra"], len(c), VERTICALS.index(row["vertical"]),
                      int(amounts[k] == amax and amax > 0)])
            y.append(int(k == row["target"])); grp.append(ri); cand.append(k)
    return np.array(X, np.float32), np.array(y), np.array(grp), cand


class Judge:
    def __init__(self, columns):
        self.cols = [FEATURES.index(c) for c in columns]

    def fit(self, X, y):
        X = X[:, self.cols]
        v = self.cols.index(VERTICAL)
        num = [i for i in range(X.shape[1]) if i != v]
        self.model = make_pipeline(
            ColumnTransformer([("num", StandardScaler(), num), ("vertical", OneHotEncoder(handle_unknown="ignore"), [v])]),
            LogisticRegression(C=0.5, max_iter=2000))
        self.model.fit(X, y)
        return self

    def proba(self, X):
        return self.model.predict_proba(X[:, self.cols])[:, 1]


def best_candidates(P, grp, cand, n):
    best = {}
    for p, g, k in zip(P, grp, cand):
        if g not in best or p > best[g][1]:
            best[g] = (k, p)
    return [best.get(i, (NONE, 0.0)) for i in range(n)]


def choose_threshold(rows, best, ids):
    grid = np.arange(0.10, 0.80, 0.025)
    ids = list(ids)

    def score(t):
        preds = [NONE] * len(rows)
        for i in ids:
            preds[i] = best[i][0] if best[i][1] >= t else NONE
        return macro_f1(rows, preds, ids)[0]

    s = [score(t) for t in grid]
    peak = max(s)
    return float(np.median([t for t, x in zip(grid, s) if x >= peak - 0.0015]))


def _cv_proba(val, X, y, grp, columns, ids, strata, groups, seed, n_splits):
    P = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
            ids, [strata[i] for i in ids], groups[ids]):
        trs, tes = set(ids[tr]), set(ids[te])
        mtr = np.array([g in trs for g in grp]); mte = np.array([g in tes for g in grp])
        P[mte] = Judge(columns).fit(X[mtr], y[mtr]).proba(X[mte])
    return P


def cross_validate(val, X, y, grp, cand, columns, seed):
    groups = group_chats(val)
    strata = [r["vertical"] + str(r["target"] == NONE) for r in val]
    preds = [NONE] * len(val)
    ids = np.arange(len(val))
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 100).split(ids, strata, groups):
        trs, tes = set(tr), set(te)
        inner = _cv_proba(val, X, y, grp, columns, tr, strata, groups, seed, 4)
        mtr = np.array([g in trs for g in grp]); mte = np.array([g in tes for g in grp])
        cut = choose_threshold(val, best_candidates(np.where(mtr, inner, -1), grp, cand, len(val)), tr)
        P = Judge(columns).fit(X[mtr], y[mtr]).proba(X[mte])
        best = best_candidates(P, grp[mte], [k for k, m in zip(cand, mte) if m], len(val))
        for i in te:
            preds[i] = best[i][0] if best[i][1] >= cut else NONE
    return preds


def halves(rows):
    return [[i for i, r in enumerate(rows) if zlib.crc32(r["chat_id"].encode()) % 2 == k] for k in (0, 1)]


def evaluate(val, table, reference, seeds=3):
    X, y, grp, cand = table
    out = {}
    for name, cols in [("judge: sklearn features only", SK_ONLY), ("judge: sklearn + BERT (hybrid)", FEATURES)]:
        runs = [cross_validate(val, X, y, grp, cand, cols, s) for s in range(seeds)]
        scores = [macro_f1(val, p) for p in runs]
        gain = [[macro_f1(val, p, h)[0] - macro_f1(val, reference, h)[0] for h in halves(val)] for p in runs]
        out[name] = dict(macro=float(np.mean([s[0] for s in scores])), std=float(np.std([s[0] for s in scores])),
                         per_vertical={v: float(np.mean([s[1][v] for s in scores])) for v in VERTICALS},
                         gain_on_halves=np.mean(gain, axis=0).round(4).tolist())
    return out


def fit_predict(val, val_table, test, test_table, seeds=3):
    Xv, yv, gv, cv = val_table
    Xt, _, gt, ct = test_table
    groups = group_chats(val)
    strata = [r["vertical"] + str(r["target"] == NONE) for r in val]
    ids = np.arange(len(val))
    Pv = np.nanmean([_cv_proba(val, Xv, yv, gv, FEATURES, ids, strata, groups, s, 5) for s in range(seeds)], axis=0)
    cut = choose_threshold(val, best_candidates(Pv, gv, cv, len(val)), ids)
    Pt = np.mean([Judge(FEATURES).fit(Xv, yv).proba(Xt) for _ in range(seeds)], axis=0)
    best = best_candidates(Pt, gt, ct, len(test))
    return [k if p >= cut else NONE for k, p in best], cut
