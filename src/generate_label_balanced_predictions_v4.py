#!/usr/bin/env python3
"""Generate row-level DeBERTa baseline scores for residual-error audit."""
import os
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data" / "pids_bench_v3"
MODEL_DIR = ROOT / "models" / "deberta_v3_label_balanced_v4"
OUT = ROOT / "predictions"
MAX_LEN = 512


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_rows(model, tokenizer, rows, device):
    texts = [str(r.get("text") or "") for r in rows]
    enc = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"])
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    scores = []
    model.eval()
    with torch.no_grad():
        for ids, mask in loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            scores.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.asarray(scores, dtype=float)


def text_hash(text):
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), num_labels=2).to(device)
    splits = {
        "val": DATA / "val.csv",
        "test": DATA / "test.csv",
        "hard_benign": DATA / "eval_subsets" / "hard_benign_test.csv",
        "balanced_subtype": DATA / "eval_subsets" / "balanced_subtype_test.csv",
        "obfuscated_attacks": DATA / "eval_subsets" / "obfuscated_attacks.csv",
        "domain_ood": DATA / "ood" / "domain_ood.csv",
        "structural_ood": DATA / "ood" / "structural_ood.csv",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in splits.items():
        rows = read_rows(path)
        scores = score_rows(model, tokenizer, rows, device)
        fields = ["split", "row_index", "label", "probability", "text_sha256"]
        extra = ["parent_seed_id", "attack_type", "obfuscation", "source_type", "transform_type", "domain", "ood_type"]
        fields.extend(extra)
        out_path = OUT / f"deberta_label_balanced_v4_{name}.csv"
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i, (row, prob) in enumerate(zip(rows, scores)):
                item = {
                    "split": name,
                    "row_index": i,
                    "label": row.get("label", ""),
                    "probability": f"{float(prob):.10f}",
                    "text_sha256": text_hash(row.get("text", "")),
                }
                for col in extra:
                    item[col] = row.get(col, "")
                writer.writerow(item)
        print(name, len(rows), out_path)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
