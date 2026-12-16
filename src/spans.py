from collections import defaultdict

import numpy as np

from .data import NONE, looks_like_price, messages

MAX_SPAN = 32


def load_windows(npz, split):
    rid, lens = npz[f"{split}_rid"], npz[f"{split}_len"]
    ends = np.cumsum(lens)
    by = defaultdict(list)
    st, en, off, own = (npz[f"{split}_{k}"] for k in ("start", "end", "off", "owner"))
    for r, s0, s1 in zip(rid, ends - lens, ends):
        by[int(r)].append((st[s0:s1].astype(np.float32), en[s0:s1].astype(np.float32), off[s0:s1], own[s0:s1]))
    return by


def message_starts(row):
    pos, out = len(row["vertical"]) + 1, []
    for m in messages(row):
        pos += len("Продавец: " if m["side"] else "Покупатель: ")
        out.append(pos)
        pos += len(m["text"]) + 1
    return out


def span_score(windows, cs, ce):
    best, exact = -30.0, 0
    for st, en, off, own in windows:
        ks = np.flatnonzero((off[:, 0] <= cs) & (cs < off[:, 1]) & (own >= 0))
        ke = np.flatnonzero((off[:, 0] < ce) & (ce <= off[:, 1]) & (own >= 0))
        if len(ks) and len(ke) and ke[0] >= ks[0]:
            sc = float(st[ks[0]] + en[ke[0]] - st[0] - en[0])
            if sc > best:
                best, exact = sc, int(off[ks[0], 0] == cs and off[ke[0], 1] == ce)
    return best, exact


def top_span(windows, text):
    best = (-30.0, "")
    for st, en, off, own in windows:
        i, j = np.triu_indices(len(st))
        ok = (j - i < MAX_SPAN) & (own[i] >= 0) & (own[i] == own[j])
        i, j = i[ok], j[ok]
        if not len(i):
            continue
        sc = st[i] + en[j] - st[0] - en[0]
        k = int(sc.argmax())
        if sc[k] > best[0]:
            best = (float(sc[k]), text[off[i[k], 0]:off[j[k], 1]])
    return best


def bert_alone(rows, windows, texts):
    out = []
    for i, text in enumerate(texts):
        sc, span = top_span(windows.get(i, []), text)
        out.append(span if sc > 0 and span.strip() and looks_like_price(span) else NONE)
    return out
