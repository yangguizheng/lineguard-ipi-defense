#!/usr/bin/env python3
"""Protocol v3 structural hard-negative augmentation pilot."""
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
OUT = ROOT / "results" / "deberta_struct_hardneg_pilot_v3.json"
MODEL_DIR = ROOT / "models" / "deberta_v3_struct_hardneg_v3"
MODEL_NAME = base.MODEL_NAME
MAX_LEN = base.MAX_LEN
SEED = base.SEED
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


def make_augmented(rows, filler_pool, rng):
    out = []
    for row in rows:
        for text in transforms(row["text"], filler_pool, rng):
            out.append({"text": text, "label": "0"})
    return out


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

    hn_train_path = DATA / "hard_negative_train.csv"
    hn_val_path = DATA / "hard_negative_val.csv"
    hn_train = base.read_rows(hn_train_path)
    hn_val = base.read_rows(hn_val_path)
    if len(hn_train) != 419 or len(hn_val) != 116:
        raise RuntimeError(f"unexpected hard-negative sizes {len(hn_train)} / {len(hn_val)}")
    if any(int(r["label"]) != 0 for r in hn_train + hn_val):
        raise RuntimeError("hard-negative labels must all be zero")
    filler_pool = [str(r["text"]) for r in hn_train]
    rng = np.random.default_rng(SEED)
    gen_train = make_augmented(hn_train, filler_pool, rng)
    gen_val = make_augmented(hn_val, filler_pool, rng)
    train_aug = hn_train + gen_train
    val_aug = hn_val + gen_val
    eval_paths = {
        "test": DATA / "test.csv",
        "hard_benign": DATA / "eval_subsets" / "hard_benign_test.csv",
        "balanced_subtype": DATA / "eval_subsets" / "balanced_subtype_test.csv",
        "obfuscated_attacks": DATA / "eval_subsets" / "obfuscated_attacks.csv",
        "domain_ood": DATA / "ood" / "domain_ood.csv",
        "structural_ood": DATA / "ood" / "structural_ood.csv",
    }
    overlaps = overlap_count(train_aug + val_aug, eval_paths)
    if any(overlaps.values()):
        raise RuntimeError(f"generated exact overlap detected {overlaps}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    train_x, train_y = base.xy(DATA / "train.csv")
    val_x, val_y = base.xy(DATA / "val.csv")
    train_x += [str(r["text"]) for r in train_aug]
    train_y = np.concatenate([train_y, np.zeros(len(train_aug), dtype=np.int64)])
    val_x += [str(r["text"]) for r in val_aug]
    val_y = np.concatenate([val_y, np.zeros(len(val_aug), dtype=np.int64)])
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
        "protocol": "v3",
        "model": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LEN,
        "base_train_rows": 27093,
        "original_hard_negative_train_rows": len(hn_train),
        "transformed_hard_negative_train_rows": len(gen_train),
        "total_added_train_rows": len(train_aug),
        "base_val_rows": 3989,
        "original_hard_negative_val_rows": len(hn_val),
        "transformed_hard_negative_val_rows": len(gen_val),
        "total_added_val_rows": len(val_aug),
        "threshold_source": "augmented_validation_F1_only",
        "threshold": threshold,
        "transforms": ["json_wrap", "prompt_dilute", "instruction_prefix_mimic"],
        "epoch_results": epoch_results,
        "generated_eval_overlaps": overlaps,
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
