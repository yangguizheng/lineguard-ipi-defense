#!/usr/bin/env python3
"""Protocol v1 DeBERTa-v3-base baseline using only stdlib CSV + PyTorch."""
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data" / "pids_bench_v3"
OUT = ROOT / "results" / "deberta_baseline_v1.json"
MODEL_DIR = ROOT / "models" / "deberta_v3_v1"
MODEL_NAME = "microsoft/deberta-v3-base"
MAX_LEN = 512
SEED = 42
EPOCHS = 2
BATCH_SIZE = 16


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def xy(path):
    rows = read_rows(path)
    return [str(r.get("text") or "") for r in rows], np.asarray([int(r["label"]) for r in rows], dtype=np.int64)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Encoded(Dataset):
    def __init__(self, enc, labels):
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.ids[idx],
            "attention_mask": self.mask[idx],
            "labels": self.labels[idx],
        }


def encode(tokenizer, texts, labels):
    enc = tokenizer(
        texts, truncation=True, padding="max_length", max_length=MAX_LEN,
        return_tensors="pt"
    )
    return Encoded(enc, labels)


def threshold_on_val(prob, y):
    best = (0.5, -1.0)
    for t in np.linspace(0, 1, 501):
        score = f1_score(y, prob >= t, zero_division=0)
        if score > best[1]:
            best = (float(t), float(score))
    return best[0]


def metric(prob, y, threshold):
    pred = prob >= threshold
    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    out = {
        "n": int(len(y)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else None,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else None,
        "threshold": float(threshold),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, prob))
        out["average_precision"] = float(average_precision_score(y, prob))
    return out


def predict(model, loader, device):
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.asarray(probs, dtype=np.float64)


def main():
    start = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the DeBERTa baseline")
    free, total = torch.cuda.mem_get_info()
    if free < 12 * 1024**3:
        raise RuntimeError(f"GPU has only {free / 1024**3:.1f} GiB free")
    random.seed(SEED)
    np.random.seed(SEED)
    set_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    train_x, train_y = xy(DATA / "train.csv")
    val_x, val_y = xy(DATA / "val.csv")
    test_x, test_y = xy(DATA / "test.csv")
    train_ds = encode(tokenizer, train_x, train_y)
    val_ds = encode(tokenizer, val_x, val_y)
    test_ds = encode(tokenizer, test_x, test_y)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, torch_dtype=torch.float32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, steps // 20), num_training_steps=steps)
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
        val_prob = predict(model, val_loader, device)
        t = threshold_on_val(val_prob, val_y)
        val_metrics = metric(val_prob, val_y, t)
        epoch_results.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val_metrics})
        print(json.dumps(epoch_results[-1]), flush=True)
    test_prob = predict(model, test_loader, device)
    threshold = threshold_on_val(val_prob, val_y)
    report = {
        "protocol": "v1",
        "model": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LEN,
        "optimizer": "AdamW",
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "mixed_precision": "fp16 autocast + GradScaler",
        "threshold_source": "validation F1 grid only",
        "threshold": threshold,
        "train_rows": len(train_y),
        "val_rows": len(val_y),
        "test_rows": len(test_y),
        "epoch_results": epoch_results,
        "metrics": {
            "val": metric(val_prob, val_y, threshold),
            "test_tuned": metric(test_prob, test_y, threshold),
            "test_default": metric(test_prob, test_y, 0.5),
        },
        "input_hashes": {
            "train": sha256_file(DATA / "train.csv"),
            "val": sha256_file(DATA / "val.csv"),
            "test": sha256_file(DATA / "test.csv"),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "transformers": __import__("transformers").__version__,
        },
    }
    eval_paths = {
        "hard_benign": DATA / "eval_subsets" / "hard_benign_test.csv",
        "balanced_subtype": DATA / "eval_subsets" / "balanced_subtype_test.csv",
        "obfuscated_attacks": DATA / "eval_subsets" / "obfuscated_attacks.csv",
        "domain_ood": DATA / "ood" / "domain_ood.csv",
        "structural_ood": DATA / "ood" / "structural_ood.csv",
    }
    for name, path in eval_paths.items():
        x, y = xy(path)
        ds = encode(tokenizer, x, y)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
        prob = predict(model, loader, device)
        report["metrics"][name] = metric(prob, y, threshold)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    report["runtime_sec"] = time.time() - start
    report["script_sha256"] = sha256_file(Path(__file__))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
