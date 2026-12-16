import argparse
import csv
import os
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "2")

import numpy as np

from src import judge
from src.data import NONE, VERTICALS, dialogue, find_data_dir, load, macro_f1, messages
from src.sk_scorer import fit_score
from src.spans import bert_alone, load_windows


def show(name, rows, preds):
    m, f = macro_f1(rows, preds)
    print(f"{name:34s} macro={m:.4f}  " + "  ".join(f"{v}={f[v]:.3f}" for v in VERTICALS), flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, help="folder with train.csv, val.csv, test.csv (default: ./data or .)")
    ap.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="BERT model and logits")
    ap.add_argument("--out", type=Path, default=Path("answer.csv"))
    ap.add_argument("--seeds", type=int, default=3, help="seeds for the judge's cross-validation")
    a = ap.parse_args()

    t0 = time.time()
    data = a.data or find_data_dir()
    train, val, test = (load(data, n) for n in ("train", "val", "test"))
    print(f"train / val / test: {len(train)} {len(val)} {len(test)}")

    sk = fit_score(train, val, test)
    off_val, off_test = len(train), len(train) + len(val)
    sk_val = [sk.predict(off_val + i) for i in range(len(val))]
    base = show("scikit-learn", val, sk_val)

    logits = a.artifacts / "bert_logits.npz"
    if logits.exists():
        print(f"{logits} found, BERT training skipped")
    else:
        from src import bert
        model, tok = bert.train(train, out_dir=a.artifacts / "bert")
        bert.save_logits(model, tok, {"val": val, "test": test}, logits)
    npz = np.load(logits)
    assert list(npz["val_ids"]) == [r["chat_id"] for r in val], "logits do not match val.csv"
    assert list(npz["test_ids"]) == [r["chat_id"] for r in test], "logits do not match test.csv"
    win_val, win_test = load_windows(npz, "val"), load_windows(npz, "test")
    show("BERT", val, bert_alone(val, win_val, [dialogue(r)[0] for r in val]))

    table_val = judge.candidate_table(sk, val, off_val, win_val)
    table_test = judge.candidate_table(sk, test, off_test, win_test)
    res = judge.evaluate(val, table_val, sk_val, seeds=a.seeds)
    for name, r in res.items():
        print(f"{name:34s} macro={r['macro']:.4f} ±{r['std']:.4f}  "
              + "  ".join(f"{v}={r['per_vertical'][v]:.3f}" for v in VERTICALS)
              + f"  gain vs scikit-learn on val halves: {r['gain_on_halves']}")
    h = res["judge: sklearn + BERT (hybrid)"]
    accept = h["macro"] - base >= 0.01 and min(h["gain_on_halves"]) > 0
    if accept:
        preds, cut = judge.fit_predict(val, table_val, test, table_test, seeds=a.seeds)
        print(f"hybrid accepted, judge threshold {cut:.3f}")
    else:
        preds = [sk.predict(off_test + i) for i in range(len(test))]
        print("hybrid NOT accepted, answer = scikit-learn")

    for r, p in zip(test, preds):
        assert p == NONE or any(p in m["text"] for m in messages(r) if not m["side"]), p
    ids = [r["chat_id"] for r in test]
    assert len(set(ids)) == len(ids) and all(p.strip() for p in preds)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        w.writerows(zip(ids, preds))
    back = list(csv.DictReader(a.out.open(encoding="utf-8", newline="")))
    assert [b["chat_id"] for b in back] == ids and [b["target_price"] for b in back] == preds
    print(f"{a.out}: {len(back)} rows, with price {sum(p != NONE for p in preds)}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
