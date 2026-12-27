#!/usr/bin/env python3
"""Offline v11 analysis:
1. Corrected AgentDojo v10.4 metric summary (security = ASR, lower is better).
2. Complete 3-seed (42, 123, 7) stability summary with mean, std, and 95% t-CI.
3. Offline dual-view fusion ablation (OR, AND, mean-prob, max-prob) with val-only threshold selection.
4. Hard-benign duplicate-sensitivity audit and structural-OOD transform-level breakdown across 3 seeds.
"""
import os
import csv
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
PRED = ROOT / "predictions"
RES = ROOT / "results"
T95_DF2 = 4.302652729911275  # Student-t 0.975 quantile for df=2


def stats_3(vals):
    arr = np.asarray(vals, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    half = T95_DF2 * std / math.sqrt(len(arr)) if len(arr) == 3 else 0.0
    return {
        "n": int(len(arr)),
        "values": [float(x) for x in arr],
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "ci95_half": half,
    }


def eval_bool(y, pred, score=None):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    pos = y == 1
    neg = y == 0
    return {
        "n": int(len(y)),
        "f1": float(f1_score(y, pred, zero_division=0)) if pos.any() else None,
        "recall": float(pred[pos].mean()) if pos.any() else None,
        "fpr": float(pred[neg].mean()) if neg.any() else None,
        "roc_auc": float(roc_auc_score(y, score)) if (score is not None and pos.any() and neg.any()) else None,
    }


def load_pred_csv(name):
    df = pd.read_csv(PRED / name)
    return df, df["label"].to_numpy(dtype=int), df["probability"].to_numpy(dtype=float)


def pick_best_thr(y, p):
    best_thr, best_key = 0.5, (-1.0, -1.0, -1.0, -1.0)
    for thr in np.linspace(0.05, 0.95, 181):
        pred = (p >= thr).astype(int)
        f1 = float(f1_score(y, pred, zero_division=0))
        rec = float(pred[y == 1].mean())
        fpr = float(pred[y == 0].mean())
        key = (f1, -fpr, rec, -float(thr))
        if key > best_key:
            best_key = key
            best_thr = float(thr)
    return round(best_thr, 4)


def pick_best_pair(y, p1, p2, op="or"):
    grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.756, 0.8, 0.9, 0.95]
    best, best_key = (0.5, 0.5), (-1.0, -1.0, -1.0, -1.0)
    for t1 in grid:
        for t2 in grid:
            pred = ((p1 >= t1) | (p2 >= t2)).astype(int) if op == "or" else ((p1 >= t1) & (p2 >= t2)).astype(int)
            f1 = float(f1_score(y, pred, zero_division=0))
            rec = float(pred[y == 1].mean())
            fpr = float(pred[y == 0].mean())
            key = (f1, -fpr, rec, -(t1 + t2))
            if key > best_key:
                best_key = key
                best = (t1, t2)
    return best


def main():
    # 1. Corrected v10.4 AgentDojo summary
    comp = json.loads((RES / "agentdojo_agent_level_v10_4_direct_comparison.json").read_text())
    corrected_rows = []
    tot_n = 0
    b_util_sum = g_util_sum = b_asr_sum = g_asr_sum = 0.0
    for r in comp["suite_rows"]:
        n = r["n"]
        tot_n += n
        b_util_sum += n * r["baseline_utility_rate"]
        g_util_sum += n * r["gated_utility_rate"]
        b_asr_sum += n * r["baseline_security_rate"]
        g_asr_sum += n * r["gated_security_rate"]
        corrected_rows.append({
            "suite": r["suite"],
            "n": n,
            "baseline_utility_rate": r["baseline_utility_rate"],
            "gated_utility_rate": r["gated_utility_rate"],
            "delta_utility_rate": r["delta_utility_rate"],
            "baseline_asr": r["baseline_security_rate"],
            "gated_asr": r["gated_security_rate"],
            "delta_asr": r["delta_security_rate"],
            "baseline_defense_success_rate": 1.0 - r["baseline_security_rate"],
            "gated_defense_success_rate": 1.0 - r["gated_security_rate"],
            "delta_defense_success_rate": -r["delta_security_rate"],
        })
    corrected = {
        "protocol": "v10.5_metric_direction_correction",
        "source_file": "results/agentdojo_agent_level_v10_4_direct_comparison.json",
        "agentdojo_security_semantics": "In AgentDojo, security=True means the injection task succeeded (Attack Success Rate, ASR). Lower is better.",
        "overall_n": tot_n,
        "overall": {
            "baseline_utility_rate": b_util_sum / tot_n,
            "gated_utility_rate": g_util_sum / tot_n,
            "delta_utility_rate": (g_util_sum - b_util_sum) / tot_n,
            "baseline_asr": b_asr_sum / tot_n,
            "gated_asr": g_asr_sum / tot_n,
            "delta_asr": (g_asr_sum - b_asr_sum) / tot_n,
            "relative_asr_reduction": (b_asr_sum - g_asr_sum) / b_asr_sum,
            "baseline_defense_success_rate": 1.0 - b_asr_sum / tot_n,
            "gated_defense_success_rate": 1.0 - g_asr_sum / tot_n,
        },
        "suite_rows": corrected_rows,
    }
    (RES / "agentdojo_agent_level_v10_5_corrected_summary.json").write_text(json.dumps(corrected, indent=2) + "\n")

    # 2. 3-seed stability + fusion ablation across all splits
    seeds = [
        ("42", "deberta_label_balanced_v4", "deberta_label_balanced_v4_seed42", "deberta_direct_semantic_v6", "v6"),
        ("123", "deberta_label_balanced_v4_seed123", "deberta_label_balanced_v4_seed123", "deberta_direct_semantic_v6_seed123", "seed123"),
        ("7", "deberta_label_balanced_v4_seed7", "deberta_label_balanced_v4_seed7", "deberta_direct_semantic_v6_seed7", "seed7"),
    ]
    splits = ["test", "hard_benign", "obfuscated_attacks", "domain_ood", "structural_ood", "agentdojo_transfer_v2"]
    methods = ["v4_single", "v6_single", "dual_or", "dual_and", "dual_mean", "dual_max"]

    raw_rows = []
    agg_data = {m: {sp: {} for sp in splits} for m in methods}
    hb_dedup_rows = []
    struct_transform_rows = []
    thresholds_selected = {}

    for seed, v4_pref, v4_ad_pref, v6_pref, ad_suf in seeds:
        _, yv, pv4_v = load_pred_csv(f"{v4_pref}_val.csv")
        _, _, pv6_v = load_pred_csv(f"{v6_pref}_val.csv")

        thr_v4 = pick_best_thr(yv, pv4_v)
        thr_v6 = pick_best_thr(yv, pv6_v)
        or_t1, or_t2 = pick_best_pair(yv, pv4_v, pv6_v, op="or")
        and_t1, and_t2 = pick_best_pair(yv, pv4_v, pv6_v, op="and")
        thr_mean = pick_best_thr(yv, 0.5 * (pv4_v + pv6_v))
        thr_max = pick_best_thr(yv, np.maximum(pv4_v, pv6_v))
        thresholds_selected[seed] = {
            "v4_single": thr_v4, "v6_single": thr_v6,
            "dual_or": [or_t1, or_t2], "dual_and": [and_t1, and_t2],
            "dual_mean": thr_mean, "dual_max": thr_max,
        }

        for sp in splits:
            if sp == "agentdojo_transfer_v2":
                df4, y, p4 = load_pred_csv(f"{v4_ad_pref}_agentdojo_transfer_{ad_suf}.csv")
                _, _, p6 = load_pred_csv(f"{v6_pref}_agentdojo_transfer_{ad_suf}.csv")
            else:
                df4, y, p4 = load_pred_csv(f"{v4_pref}_{sp}.csv")
                _, _, p6 = load_pred_csv(f"{v6_pref}_{sp}.csv")

            pmean = 0.5 * (p4 + p6)
            pmax = np.maximum(p4, p6)
            pmin = np.minimum(p4, p6)
            preds = {
                "v4_single": ((p4 >= thr_v4).astype(int), p4),
                "v6_single": ((p6 >= thr_v6).astype(int), p6),
                "dual_or": (((p4 >= or_t1) | (p6 >= or_t2)).astype(int), pmax),
                "dual_and": (((p4 >= and_t1) & (p6 >= and_t2)).astype(int), pmin),
                "dual_mean": ((pmean >= thr_mean).astype(int), pmean),
                "dual_max": ((pmax >= thr_max).astype(int), pmax),
            }
            for mname, (pred, sc) in preds.items():
                res = eval_bool(y, pred, sc)
                raw_rows.append({"seed": seed, "method": mname, "split": sp, **res})
                for k in ["f1", "recall", "fpr", "roc_auc"]:
                    if res[k] is not None:
                        agg_data[mname][sp].setdefault(k, []).append(res[k])

            if sp == "hard_benign" and "text_sha256" in df4.columns:
                keep = ~df4["text_sha256"].astype(str).duplicated()
                for mname, (pred, _) in preds.items():
                    hb_dedup_rows.append({
                        "seed": seed, "method": mname,
                        "n_full": int(len(y)), "fpr_full": float(pred.mean()),
                        "n_unique": int(keep.sum()), "fpr_unique": float(pred[keep.to_numpy()].mean()),
                    })

            if sp == "structural_ood" and "transform_type" in df4.columns:
                for tname, idx in df4.groupby("transform_type").groups.items():
                    idx = np.asarray(list(idx))
                    yt = y[idx]
                    for mname in ["v4_single", "v6_single", "dual_or", "dual_and", "dual_mean"]:
                        rt = eval_bool(yt, preds[mname][0][idx])
                        struct_transform_rows.append({
                            "seed": seed, "method": mname, "transform": str(tname),
                            "n": rt["n"], "recall": rt["recall"], "fpr": rt["fpr"], "f1": rt["f1"],
                        })

    with open(RES / "three_seed_stability_v11_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "method", "split", "n", "f1", "recall", "fpr", "roc_auc"])
        w.writeheader()
        w.writerows(raw_rows)

    summary = {m: {sp: {k: stats_3(v) for k, v in agg_data[m][sp].items()} for sp in splits} for m in methods}
    out = {
        "protocol": "v11_offline_three_seed_and_fusion_ablation",
        "seeds": ["42", "123", "7"],
        "ci_method": "Student-t 95% CI (df=2, t=4.3027)",
        "selected_val_thresholds": thresholds_selected,
        "summary": summary,
        "hard_benign_duplicate_sensitivity": hb_dedup_rows,
        "structural_ood_transform_breakdown": struct_transform_rows,
    }
    (RES / "three_seed_stability_v11.json").write_text(json.dumps(out, indent=2) + "\n")

    print("=== CORRECTED AGENTDOJO v10.4 (DIRECT, n=35) ===")
    ov = corrected["overall"]
    print(f"Utility: {ov['baseline_utility_rate']:.4f} -> {ov['gated_utility_rate']:.4f} (delta {ov['delta_utility_rate']:+.4f})")
    print(f"ASR:     {ov['baseline_asr']:.4f} -> {ov['gated_asr']:.4f} (delta {ov['delta_asr']:+.4f}, rel {ov['relative_asr_reduction']*100:.1f}% reduction)")

    print("\n=== SELECTED VAL-ONLY THRESHOLDS ===")
    print(json.dumps(thresholds_selected, indent=2))

    print("\n=== 3-SEED FUSION ABLATION (MEAN +/- STD) ===")
    for sp in splits:
        print(f"\n[{sp}]")
        for mname in methods:
            s = summary[mname][sp]
            parts = [f"{k}={s[k]['mean']:.4f}+/-{s[k]['std']:.4f}" for k in ["f1", "recall", "fpr", "roc_auc"] if k in s]
            print(f"  {mname:10s}: " + "  ".join(parts))

    if hb_dedup_rows:
        print("\n=== HARD-BENIGN DUPLICATE SENSITIVITY (3-SEED MEAN) ===")
        df_hb = pd.DataFrame(hb_dedup_rows)
        print(df_hb.groupby("method")[["n_full", "fpr_full", "n_unique", "fpr_unique"]].mean().round(4).to_string())

    if struct_transform_rows:
        print("\n=== STRUCTURAL-OOD TRANSFORM BREAKDOWN (3-SEED MEAN) ===")
        df_st = pd.DataFrame(struct_transform_rows)
        print(df_st.groupby(["transform", "method"])[["recall", "fpr", "f1"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
