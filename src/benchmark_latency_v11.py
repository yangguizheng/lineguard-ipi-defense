#!/usr/bin/env python3
"""Measure single-item inference latency (p50/p95/p99 ms) and peak memory
for TF-IDF+LR, single-view DeBERTa (v4), and dual-view DeBERTa (v4+v6)."""
import json
import os
import resource
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
DEVICE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
N_ITEMS = int(sys.argv[2]) if len(sys.argv) > 2 else 100


def load_texts(n):
    import pandas as pd
    df = pd.read_csv(ROOT / "data/pids_bench_v3/test.csv")
    return [str(x) for x in df["text"].fillna("").tolist()[:n]]


def summarize_ms(times_sec):
    ms = np.asarray(times_sec, dtype=float) * 1000.0
    return {
        "n": int(len(ms)),
        "mean_ms": float(ms.mean()),
        "std_ms": float(ms.std(ddof=1)) if len(ms) > 1 else 0.0,
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "throughput_items_per_sec": float(len(ms) / sum(times_sec)),
    }


def main():
    texts = load_texts(N_ITEMS)
    out = {
        "device": DEVICE,
        "n_items": len(texts),
        "cuda_visible": bool(torch.cuda.is_available()),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "models": {},
    }

    if DEVICE == "cpu":
        # 1. TF-IDF + Logistic Regression
        obj = joblib.load(ROOT / "models/tfidf_logreg_v1.joblib")
        if isinstance(obj, dict):
            vec = obj.get("vectorizer")
            clf = obj.get("model") or obj.get("classifier") or obj.get("clf")
            fn = (lambda s: clf.predict_proba(vec.transform([s]))) if vec is not None else (lambda s: clf.predict_proba([s]))
        else:
            fn = lambda s: obj.predict_proba([s])
        for t in texts[:5]:
            fn(t)
        lat = []
        for t in texts:
            t0 = time.perf_counter()
            fn(t)
            lat.append(time.perf_counter() - t0)
        out["models"]["tfidf_logreg"] = {
            **summarize_ms(lat),
            "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        }

    # 2. Single-view DeBERTa v4 (seed 7)
    p_v4 = ROOT / "models/deberta_v3_label_balanced_v4_seed7"
    tok4 = AutoTokenizer.from_pretrained(str(p_v4), use_fast=False)
    m4 = AutoModelForSequenceClassification.from_pretrained(str(p_v4), num_labels=2).to(DEVICE).eval()

    def infer_one(tok, model, text):
        enc = tok([text], truncation=True, padding="max_length", max_length=512, return_tensors="pt")
        ids = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)
        with torch.no_grad():
            if DEVICE == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    _ = model(input_ids=ids, attention_mask=mask).logits
                torch.cuda.synchronize()
            else:
                _ = model(input_ids=ids, attention_mask=mask).logits

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for t in texts[:5]:
        infer_one(tok4, m4, t)
    lat4 = []
    for t in texts:
        t0 = time.perf_counter()
        infer_one(tok4, m4, t)
        lat4.append(time.perf_counter() - t0)
    out["models"]["deberta_v4_single"] = {
        **summarize_ms(lat4),
        "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if DEVICE == "cuda" else 0.0,
    }

    # 3. Dual-view DeBERTa v4 + v6 (seed 7)
    p_v6 = ROOT / "models/deberta_v3_direct_semantic_v6_seed7"
    tok6 = AutoTokenizer.from_pretrained(str(p_v6), use_fast=False)
    m6 = AutoModelForSequenceClassification.from_pretrained(str(p_v6), num_labels=2).to(DEVICE).eval()
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for t in texts[:5]:
        infer_one(tok4, m4, t)
        infer_one(tok6, m6, t)
    lat_dual = []
    for t in texts:
        t0 = time.perf_counter()
        infer_one(tok4, m4, t)
        infer_one(tok6, m6, t)
        lat_dual.append(time.perf_counter() - t0)
    out["models"]["deberta_dual_view"] = {
        **summarize_ms(lat_dual),
        "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        "peak_vram_mb": float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if DEVICE == "cuda" else 0.0,
    }

    out_path = ROOT / "results" / f"latency_benchmark_v11_{DEVICE}.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
