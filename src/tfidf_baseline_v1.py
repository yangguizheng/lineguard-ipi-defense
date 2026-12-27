#!/usr/bin/env python3
"""Protocol v1 TF-IDF + Logistic Regression baseline without pandas."""
import os
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data" / "pids_bench_v3"
OUT = ROOT / "results" / "tfidf_baseline_v1.json"
MODEL = ROOT / "models" / "tfidf_logreg_v1.joblib"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def xy(path):
    rows = read_csv(path)
    return [str(r.get("text") or "") for r in rows], np.asarray([int(r["label"]) for r in rows])


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def threshold_on_val(prob, y):
    best = (0.5, -1.0)
    for t in np.linspace(0, 1, 501):
        score = f1_score(y, prob >= t, zero_division=0)
        if score > best[1]:
            best = (float(t), float(score))
    return best[0]


def metrics(prob, y, threshold):
    pred = prob >= threshold
    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    result = {
        "n": int(len(y)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else None,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else None,
        "threshold": float(threshold),
    }
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, prob))
        result["average_precision"] = float(average_precision_score(y, prob))
    return result


def main():
    start = time.time()
    train_x, train_y = xy(DATA / "train.csv")
    val_x, val_y = xy(DATA / "val.csv")
    test_x, test_y = xy(DATA / "test.csv")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    X_train = vectorizer.fit_transform(train_x)
    X_val = vectorizer.transform(val_x)
    X_test = vectorizer.transform(test_x)
    model = LogisticRegression(
        max_iter=500, class_weight="balanced", C=1.0, random_state=42
    )
    model.fit(X_train, train_y)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model}, MODEL)
    val_prob = model.predict_proba(X_val)[:, 1]
    threshold = threshold_on_val(val_prob, val_y)
    report = {
        "protocol": "v1",
        "model": "word_tfidf_1_2_logistic_regression",
        "seed": 42,
        "threshold_source": "val_f1_grid_only",
        "threshold": threshold,
        "train_rows": len(train_y),
        "val_rows": len(val_y),
        "test_rows": len(test_y),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "train_file_sha256": sha256_file(DATA / "train.csv"),
        "val_file_sha256": sha256_file(DATA / "val.csv"),
        "test_file_sha256": sha256_file(DATA / "test.csv"),
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "metrics": {
            "val": metrics(val_prob, val_y, threshold),
            "test_tuned": metrics(model.predict_proba(X_test)[:, 1], test_y, threshold),
            "test_default": metrics(model.predict_proba(X_test)[:, 1], test_y, 0.5),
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
        prob = model.predict_proba(vectorizer.transform(x))[:, 1]
        report["metrics"][name] = metrics(prob, y, threshold)
    report["runtime_sec"] = time.time() - start
    report["script_sha256"] = sha256_file(Path(__file__))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
