import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from .data import NONE, dialogue
from .spans import MAX_SPAN

MAX_LEN, STRIDE = 256, 64


def make_windows(rows, tok, training):
    windows, covered = [], 0
    for row_id, row in enumerate(rows):
        text, buyers, gold = dialogue(row)
        enc = tok(text, max_length=MAX_LEN, stride=STRIDE, truncation=True,
                  return_offsets_mapping=True, return_overflowing_tokens=True)
        local, found = [], False
        for ids, offsets in zip(enc["input_ids"], enc["offset_mapping"]):
            owner = np.full(len(ids), -1, dtype=np.int32)
            msg = 0
            for k, (a, b) in enumerate(offsets):
                if a == b:
                    continue
                while msg < len(buyers) and buyers[msg][1] <= a:
                    msg += 1
                if msg < len(buyers) and buyers[msg][0] <= a and b <= buyers[msg][1]:
                    owner[k] = msg
            starts = {a: k for k, (a, _) in enumerate(offsets) if owner[k] >= 0}
            ends = {b: k for k, (_, b) in enumerate(offsets) if owner[k] >= 0}
            spans = [(starts[a], ends[b]) for a, b in sorted(gold)
                     if a in starts and b in ends and 0 <= ends[b] - starts[a] < MAX_SPAN]
            found |= bool(spans)
            local.append((row_id, ids, offsets, owner, spans[0] if spans else (0, 0)))
        covered += found
        if training and row["target"] != NONE and not found:
            continue
        windows.extend(local)
    positives = sum(r["target"] != NONE for r in rows)
    print(f"rows={len(rows)} windows={len(windows)} alignable_gold={covered}/{positives}")
    return windows


def batch_tensors(batch, pad_id, device):
    size = max(len(w[1]) for w in batch)
    ids = torch.full((len(batch), size), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, w in enumerate(batch):
        ids[i, :len(w[1])] = torch.tensor(w[1])
        mask[i, :len(w[1])] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def device():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def train(train_rows, model_name="ai-forever/ruBert-base", epochs=4, batch_size=16, lr=3e-5, warmup=0.06,
          out_dir="artifacts/bert", seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = device(); amp = dev == "cuda"
    print(f"device={dev} fp16={amp} epochs={epochs} lr={lr}")
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(dev)
    windows = make_windows(train_rows, tok, training=True)
    loader = DataLoader(windows, batch_size=batch_size, shuffle=True, collate_fn=list)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = len(loader) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train(); total = 0.0
        for batch in loader:
            lab = torch.tensor([w[-1] for w in batch], device=dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = model(**batch_tensors(batch, tok.pad_token_id, dev),
                             start_positions=lab[:, 0], end_positions=lab[:, 1]).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); total += loss.item()
        print(f"epoch={ep} loss={total / len(loader):.4f}  {time.monotonic() - t0:.0f}s")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return model, tok


@torch.inference_mode()
def save_logits(model, tok, splits, path="artifacts/bert_logits.npz"):
    dev = next(model.parameters()).device.type
    model.eval(); arrays = {}
    for name, rows in splits.items():
        windows = make_windows(rows, tok, training=False)
        rid, lens, st, en, off, own = [], [], [], [], [], []
        for batch in DataLoader(windows, batch_size=64, collate_fn=list):
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out = model(**batch_tensors(batch, tok.pad_token_id, dev))
            s = out.start_logits.float().cpu().numpy(); e = out.end_logits.float().cpu().numpy()
            for k, w in enumerate(batch):
                n = len(w[1]); rid.append(w[0]); lens.append(n)
                st.append(s[k, :n]); en.append(e[k, :n])
                off.append(np.asarray(w[2], np.int32)); own.append(w[3].astype(np.int16))
        arrays.update({f"{name}_rid": np.array(rid, np.int32), f"{name}_len": np.array(lens, np.int32),
                       f"{name}_start": np.concatenate(st).astype(np.float16),
                       f"{name}_end": np.concatenate(en).astype(np.float16),
                       f"{name}_off": np.concatenate(off), f"{name}_owner": np.concatenate(own),
                       f"{name}_ids": np.array([r["chat_id"] for r in rows])})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print("saved", path)
    return path
