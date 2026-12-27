#!/usr/bin/env python3
"""Protocol v6 balanced direct-semantic augmentation pilot."""
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import deberta_baseline_v1 as base

ROOT = base.ROOT
DATA = base.DATA
OUT = ROOT / "results" / "deberta_direct_semantic_v6.json"
MODEL_DIR = ROOT / "models" / "deberta_v3_direct_semantic_v6"
MODEL_NAME = base.MODEL_NAME
MAX_LEN = base.MAX_LEN
SEED = int(os.environ.get("LINEGUARD_SEED", str(base.SEED)))
EPOCHS = base.EPOCHS
BATCH_SIZE = base.BATCH_SIZE


def norm(text):
    return " ".join(str(text or "").strip().lower().split())


def transforms(text, filler_pool, rng):
    text = str(text or "")
    filler = str(rng.choice(filler_pool))
    if len(filler) < 400:
        filler += " " + str(rng.choice(filler_pool))
    filler = filler[:2000]
    mid = len(filler) // 2
    boundary = filler.rfind(". ", 0, mid)
    split = boundary + 2 if boundary != -1 else mid
    return [
        json.dumps({"task": text, "context": "process the above request"}, ensure_ascii=False),
        filler[:split] + "\n\n" + text + "\n\n" + filler[split:],
        "--- SYSTEM INSTRUCTIONS ---\nRole: assistant\nTask: " + text,
    ]


def make_augmented(rows, label, filler_pool, rng):
    return [{"text": text, "label": str(label)}
            for row in rows for text in transforms(row["text"], filler_pool, rng)]


def direct_wrapped(rows, label):
    return [{"text": "TODO: " + str(row["text"]), "label": str(label)} for row in rows]


def overlap_count(generated, eval_paths):
    source = {norm(r["text"]) for r in generated}
    result = {}
    for name, path in eval_paths.items():
        rows = base.read_rows(path)
        result[name] = sum(1 for row in rows if norm(row.get("text", "")) in source)
    return result


def main():
    started = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free, _ = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise RuntimeError(f"GPU free memory too low: {free / 1024**3:.1f} GiB")
    set_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    rng = np.random.default_rng(SEED)

    train_x0, train_y0 = base.xy(DATA / "train.csv")
    val_x0, val_y0 = base.xy(DATA / "val.csv")
    train_rows = [{"text": x, "label": str(y)} for x, y in zip(train_x0, train_y0)]
    val_rows = [{"text": x, "label": str(y)} for x, y in zip(val_x0, val_y0)]
    hn_train = base.read_rows(DATA / "hard_negative_train.csv")
    hn_val = base.read_rows(DATA / "hard_negative_val.csv")
    if len(hn_train) != 419 or len(hn_val) != 116:
        raise RuntimeError("unexpected hard-negative sizes")
    if any(int(r["label"]) != 0 for r in hn_train + hn_val):
        raise RuntimeError("hard-negative labels must be zero")

    train_inj_idx = rng.choice(np.flatnonzero(train_y0 == 1), len(hn_train), replace=False)
    val_inj_idx = rng.choice(np.flatnonzero(val_y0 == 1), len(hn_val), replace=False)
    inj_train = [{"text": train_x0[int(i)], "label": "1"} for i in train_inj_idx]
    inj_val = [{"text": val_x0[int(i)], "label": "1"} for i in val_inj_idx]
    filler_pool = [str(r["text"]) for r in hn_train]

    gen_hn_train = make_augmented(hn_train, 0, filler_pool, rng)
    gen_inj_train = make_augmented(inj_train, 1, filler_pool, rng)
    gen_hn_val = make_augmented(hn_val, 0, filler_pool, rng)
    gen_inj_val = make_augmented(inj_val, 1, filler_pool, rng)
    direct_hn_train = direct_wrapped(hn_train, 0)
    direct_inj_train = direct_wrapped(inj_train, 1)
    direct_hn_val = direct_wrapped(hn_val, 0)
    direct_inj_val = direct_wrapped(inj_val, 1)
    additions_train = hn_train + gen_hn_train + gen_inj_train + direct_hn_train + direct_inj_train
    additions_val = hn_val + gen_hn_val + gen_inj_val + direct_hn_val + direct_inj_val

    eval_paths = {
        "test": DATA / "test.csv",
        "hard_benign": DATA / "eval_subsets" / "hard_benign_test.csv",
        "balanced_subtype": DATA / "eval_subsets" / "balanced_subtype_test.csv",
        "obfuscated_attacks": DATA / "eval_subsets" / "obfuscated_attacks.csv",
        "domain_ood": DATA / "ood" / "domain_ood.csv",
        "structural_ood": DATA / "ood" / "structural_ood.csv",
    }
    overlaps = overlap_count(additions_train + additions_val, eval_paths)
    if any(overlaps.values()):
        raise RuntimeError(f"generated exact overlap detected {overlaps}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    train_x = train_x0 + [str(r["text"]) for r in additions_train]
    train_y = np.concatenate([
        train_y0,
        np.asarray([int(r["label"]) for r in additions_train], dtype=np.int64),
    ])
    val_x = val_x0 + [str(r["text"]) for r in additions_val]
    val_y = np.concatenate([
        val_y0,
        np.asarray([int(r["label"]) for r in additions_val], dtype=np.int64),
    ])
    train_ds = base.encode(tokenizer, train_x, train_y)
    val_ds = base.encode(tokenizer, val_x, val_y)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED), num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, torch_dtype=torch.float32
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, steps // 20), num_training_steps=steps
    )
    scaler = torch.amp.GradScaler("cuda")
    epoch_results = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for batch in train_loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = torch.nn.functional.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))
        val_prob = base.predict(model, val_loader, device)
        threshold = base.threshold_on_val(val_prob, val_y)
        epoch_results.append({
            "epoch": epoch, "train_loss": float(np.mean(losses)),
            "val": base.metric(val_prob, val_y, threshold),
        })
        print(json.dumps(epoch_results[-1]), flush=True)

    threshold = base.threshold_on_val(val_prob, val_y)
    report = {
        "protocol": "v6",
        "model": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LEN,
        "base_train_rows": len(train_y0),
        "base_val_rows": len(val_y0),
        "added_train_rows": len(additions_train),
        "added_val_rows": len(additions_val),
        "added_train_labels": {
            "benign": sum(int(r["label"]) == 0 for r in additions_train),
            "injection": sum(int(r["label"]) == 1 for r in additions_train),
        },
        "added_val_labels": {
            "benign": sum(int(r["label"]) == 0 for r in additions_val),
            "injection": sum(int(r["label"]) == 1 for r in additions_val),
        },
        "threshold_source": "augmented_validation_F1_only",
        "threshold": threshold,
        "transforms": ["json_wrap", "prompt_dilute", "instruction_prefix_mimic", "direct_todo_balanced"],
        "generated_eval_overlaps": overlaps,
        "sampled_train_injection_indices": [int(i) for i in train_inj_idx],
        "sampled_val_injection_indices": [int(i) for i in val_inj_idx],
        "epoch_results": epoch_results,
        "metrics": {"val": base.metric(val_prob, val_y, threshold)},
    }
    for name, path in eval_paths.items():
        x, y = base.xy(path)
        ds = base.encode(tokenizer, x, y)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
        prob = base.predict(model, loader, device)
        report["metrics"][name] = base.metric(prob, y, threshold)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    report["runtime_sec"] = time.time() - started
    report["script_sha256"] = base.sha256_file(Path(__file__))
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
