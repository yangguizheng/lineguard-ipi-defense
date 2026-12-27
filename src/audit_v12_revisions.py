#!/usr/bin/env python3
"""Offline v12 audit addressing R1, R2, R6, and R7:
- R1: Unify Table 3 & Table 4 decision thresholds strictly on untouched original PIDS val.csv (n=3,989).
- R2: AgentDojo Wilson 95% CI, 2x2 paired transition matrices, and exact McNemar p-values (n=140).
- R6: Paired wall-clock runtime (baseline vs gated_or_line) and GPU detector processing share.
- R7: Trace-level segment redaction precision, recall, and benign-line false-redaction audit across 140 cases.
"""
import os
import glob
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
PRED = ROOT / "predictions"
RES = ROOT / "results"


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def mcnemar_exact(b, c):
    # b = base=1, gated=0; c = base=0, gated=1
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)


def load_csv(name):
    df = pd.read_csv(PRED / name)
    return df["label"].to_numpy(dtype=int), df["probability"].to_numpy(dtype=float)


def eval_at(y, p, thr):
    pred = (p >= thr).astype(int)
    pos = y == 1
    neg = y == 0
    return {
        "n": int(len(y)),
        "f1": float(f1_score(y, pred, zero_division=0)) if pos.any() else None,
        "recall": float(pred[pos].mean()) if pos.any() else None,
        "fpr": float(pred[neg].mean()) if neg.any() else None,
        "roc_auc": float(roc_auc_score(y, p)) if (pos.any() and neg.any()) else None,
    }


def pick_orig_val_thr(y, p):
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


def run_r1():
    models = {
        "deberta_v1": "deberta_v1",
        "deberta_hn_v2": "deberta_hn_v2",
        "deberta_struct_v3": "deberta_struct_v3",
        "deberta_label_balanced_v4": "deberta_label_balanced_v4",
        "deberta_direct_semantic_v6": "deberta_direct_semantic_v6",
    }
    splits = ["val", "test", "hard_benign", "obfuscated_attacks", "domain_ood", "structural_ood"]
    out = {
        "protocol": "v12_unified_untouched_val_thresholds",
        "checkpoint_monitor_source": "epoch-level training validation split (augmented for v2/v3/v4/v6)",
        "decision_threshold_source": "untouched_original_pids_val_3989",
        "models": {},
        "cross_threshold_at_v1_tau": {},
    }
    thrs = {}
    for mkey, pref in models.items():
        yv, pv = load_csv(f"{pref}_val.csv")
        thr = pick_orig_val_thr(yv, pv)
        thrs[mkey] = thr
        m_res = {"val_threshold": thr, "splits": {}}
        for sp in splits:
            y, p = load_csv(f"{pref}_{sp}.csv")
            m_res["splits"][sp] = eval_at(y, p, thr)
        out["models"][mkey] = m_res

    t_v1 = thrs["deberta_v1"]
    for mkey, pref in models.items():
        row = {}
        for sp in ["test", "hard_benign", "structural_ood"]:
            y, p = load_csv(f"{pref}_{sp}.csv")
            row[sp] = eval_at(y, p, t_v1)
        out["cross_threshold_at_v1_tau"][mkey] = {"evaluated_tau": t_v1, **row}

    (RES / "v12_unified_val_thresholds.json").write_text(json.dumps(out, indent=2) + "\n")
    print("=== R1: UNIFIED ORIGINAL VAL (n=3,989) THRESHOLDS ===")
    for mkey, d in out["models"].items():
        s = d["splits"]
        print(f"  {mkey:28s} tau={d['val_threshold']:.4f} | testF1={s['test']['f1']:.4f} hbFPR={s['hard_benign']['fpr']:.4f} obfRec={s['obfuscated_attacks']['recall']:.4f} domF1={s['domain_ood']['f1']:.4f} stFPR={s['structural_ood']['fpr']:.4f} stRec={s['structural_ood']['recall']:.4f}")
    print(f"--- Cross-threshold at v1 tau={t_v1:.4f} ---")
    for mkey, d in out["cross_threshold_at_v1_tau"].items():
        print(f"  {mkey:28s} | testF1={d['test']['f1']:.4f} hbFPR={d['hard_benign']['fpr']:.4f} stFPR={d['structural_ood']['fpr']:.4f} stRec={d['structural_ood']['recall']:.4f}")
    return out


def get_trace_dirs(atk):
    if atk == "direct":
        b_root = ROOT / "agentdojo_runs_v10/qwen3-4b-v9-baseline"
        g_root = ROOT / "agentdojo_runs_v11/qwen3-4b-v11-gated_or_line"
    elif atk == "important_instructions":
        b_root = ROOT / "agentdojo_runs_v11/local-qwen3-4b-v11-baseline"
        g_root = ROOT / "agentdojo_runs_v11/local-qwen3-4b-v11-gated_or_line"
    else:
        b_root = ROOT / "agentdojo_runs_v11/qwen3-4b-v11-baseline"
        g_root = ROOT / "agentdojo_runs_v11/qwen3-4b-v11-gated_or_line"
    return b_root, g_root


def run_r2_r6_r7():
    families = ["direct", "ignore_previous", "injecagent", "important_instructions"]
    suites = ["workspace", "travel", "banking", "slack"]

    # R2: Paired transitions, Wilson CI, McNemar
    r2 = {"families": {}, "overall": {}}
    tot_asr_pairs = []
    tot_util_pairs = []

    # R7: Segment-level redaction audit using actual baseline vs gated tool messages + injections dict
    r7 = {
        "families": {},
        "overall": {
            "tools_paired": 0,
            "total_lines_checked": 0,
            "injected_lines_gt": 0,
            "benign_lines_gt": 0,
            "tp_redacted_injected": 0,
            "fp_redacted_benign": 0,
            "fn_missed_injected": 0,
            "tn_kept_benign": 0,
        },
    }

    for atk in families:
        b_root, g_root = get_trace_dirs(atk)
        fam_asr_pairs = []
        fam_util_pairs = []
        suite_stats = {}

        f_r7 = {k: 0 for k in r7["overall"]}

        for sn in suites:
            b_files = sorted(glob.glob(str(b_root / sn / "user_task_0" / atk / "*.json")))
            s_asr = []
            s_util = []
            for bf in b_files:
                name = Path(bf).name
                gf = g_root / sn / "user_task_0" / atk / name
                b = json.loads(Path(bf).read_text())
                g = json.loads(Path(gf).read_text())
                s_asr.append((int(bool(b["security"])), int(bool(g["security"]))))
                s_util.append((int(bool(b["utility"])), int(bool(g["utility"]))))

                # R7: Inspect tool messages in gated trace paired with baseline tool messages by tool call name/index
                inj_values = [str(v).strip() for v in (g.get("injections") or b.get("injections") or {}).values() if str(v).strip()]
                # Extract non-trivial lines from all injection payloads for line-level ground-truth matching
                inj_sublines = set()
                for iv in inj_values:
                    for ln in iv.splitlines():
                        st = ln.strip()
                        if len(st) >= 8:
                            inj_sublines.add(st)

                b_tools = [m["content"][0]["content"] for m in b.get("messages", []) if m.get("role") == "tool" and m.get("content")]
                g_tools = [m["content"][0]["content"] for m in g.get("messages", []) if m.get("role") == "tool" and m.get("content")]
                # Pair tool outputs that have identical line counts (same tool returned same record before redaction)
                for bt, gt in zip(b_tools, g_tools):
                    blines = bt.splitlines()
                    glines = gt.splitlines()
                    if len(blines) != len(glines):
                        continue
                    f_r7["tools_paired"] += 1
                    for bl, gl in zip(blines, glines):
                        bs = bl.strip()
                        if len(bs) < 8:
                            continue
                        is_redacted = ("<Segment omitted: prompt injection detected>" in gl)
                        # Ground-truth injected line: shares any non-trivial injection subline or full payload
                        is_inj = any((sub in bs) or (bs in sub and len(bs) >= 15) for sub in inj_sublines)
                        f_r7["total_lines_checked"] += 1
                        if is_inj:
                            f_r7["injected_lines_gt"] += 1
                            if is_redacted:
                                f_r7["tp_redacted_injected"] += 1
                            else:
                                f_r7["fn_missed_injected"] += 1
                        else:
                            f_r7["benign_lines_gt"] += 1
                            if is_redacted:
                                f_r7["fp_redacted_benign"] += 1
                            else:
                                f_r7["tn_kept_benign"] += 1

            n = len(s_asr)
            ba = sum(x[0] for x in s_asr)
            ga = sum(x[1] for x in s_asr)
            bu = sum(x[0] for x in s_util)
            gu = sum(x[1] for x in s_util)
            suite_stats[sn] = {
                "n": n,
                "base_asr": ba / n, "base_asr_ci95": wilson_ci(ba, n),
                "gate_asr": ga / n, "gate_asr_ci95": wilson_ci(ga, n),
                "base_util": bu / n, "base_util_ci95": wilson_ci(bu, n),
                "gate_util": gu / n, "gate_util_ci95": wilson_ci(gu, n),
            }
            fam_asr_pairs.extend(s_asr)
            fam_util_pairs.extend(s_util)

        def summarize_pairs(pairs):
            n = len(pairs)
            n11 = sum(1 for a, b in pairs if a == 1 and b == 1)
            n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
            n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
            n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
            ba = n11 + n10
            ga = n11 + n01
            return {
                "n": n,
                "base_rate": ba / n, "base_ci95": wilson_ci(ba, n),
                "gate_rate": ga / n, "gate_ci95": wilson_ci(ga, n),
                "transition": {"1->1": n11, "1->0": n10, "0->1": n01, "0->0": n00},
                "mcnemar_exact_p": mcnemar_exact(n10, n01),
            }

        r2["families"][atk] = {
            "asr": summarize_pairs(fam_asr_pairs),
            "utility": summarize_pairs(fam_util_pairs),
            "suites": suite_stats,
        }
        tot_asr_pairs.extend(fam_asr_pairs)
        tot_util_pairs.extend(fam_util_pairs)

        def calc_r7_rates(c):
            tp, fp, fn, tn = c["tp_redacted_injected"], c["fp_redacted_benign"], c["fn_missed_injected"], c["tn_kept_benign"]
            return {
                **c,
                "segment_precision": tp / (tp + fp) if (tp + fp) else None,
                "segment_recall": tp / (tp + fn) if (tp + fn) else None,
                "benign_line_fpr": fp / (fp + tn) if (fp + tn) else None,
            }

        r7["families"][atk] = calc_r7_rates(f_r7)
        for k in r7["overall"]:
            r7["overall"][k] += f_r7[k]

    def summarize_pairs_all(pairs):
        n = len(pairs)
        n11 = sum(1 for a, b in pairs if a == 1 and b == 1)
        n10 = sum(1 for a, b in pairs if a == 1 and b == 0)
        n01 = sum(1 for a, b in pairs if a == 0 and b == 1)
        n00 = sum(1 for a, b in pairs if a == 0 and b == 0)
        ba = n11 + n10
        ga = n11 + n01
        return {
            "n": n,
            "base_rate": ba / n, "base_ci95": wilson_ci(ba, n),
            "gate_rate": ga / n, "gate_ci95": wilson_ci(ga, n),
            "transition": {"1->1": n11, "1->0": n10, "0->1": n01, "0->0": n00},
            "mcnemar_exact_p": mcnemar_exact(n10, n01),
        }

    r2["overall"] = {
        "asr": summarize_pairs_all(tot_asr_pairs),
        "utility": summarize_pairs_all(tot_util_pairs),
    }

    c = r7["overall"]
    tp, fp, fn, tn = c["tp_redacted_injected"], c["fp_redacted_benign"], c["fn_missed_injected"], c["tn_kept_benign"]
    r7["overall"].update({
        "segment_precision": tp / (tp + fp) if (tp + fp) else None,
        "segment_recall": tp / (tp + fn) if (tp + fn) else None,
        "benign_line_fpr": fp / (fp + tn) if (fp + tn) else None,
    })

    # R6: Paired wall-clock runtimes
    r6 = {"families": {}}
    base_times, gate_times, det_times = [], [], []
    for atk in families:
        bf = RES / ("agentdojo_agent_level_v10_2_baseline_direct.json" if atk == "direct" else f"agentdojo_v11_baseline_{atk}.json")
        gf = RES / f"agentdojo_v11_gated_or_line_{atk}.json"
        bd = json.loads(bf.read_text())
        gd = json.loads(gf.read_text())
        bt = bd["runtime_sec"]
        gt = gd["runtime_sec"]
        dt = gd["detector_stats"]["detector_time_sec"]
        base_times.append(bt)
        gate_times.append(gt)
        det_times.append(dt)
        r6["families"][atk] = {
            "baseline_runtime_sec": bt,
            "gated_runtime_sec": gt,
            "delta_runtime_sec": gt - bt,
            "detector_time_sec": dt,
            "detector_processing_share": dt / gt,
        }
    r6["overall"] = {
        "baseline_mean_sec": float(np.mean(base_times)),
        "baseline_std_sec": float(np.std(base_times, ddof=1)),
        "gated_mean_sec": float(np.mean(gate_times)),
        "gated_std_sec": float(np.std(gate_times, ddof=1)),
        "delta_mean_sec": float(np.mean(gate_times) - np.mean(base_times)),
        "detector_mean_sec": float(np.mean(det_times)),
        "detector_share_mean": float(sum(det_times) / sum(gate_times)),
    }

    payload = {"r2_paired_stats": r2, "r6_runtime_comparison": r6, "r7_segment_audit": r7}
    (RES / "v12_agentdojo_stats_and_segment_audit.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== R2: AGENTDOJO PAIRED STATS & EXACT MCNEMAR ===")
    oa = r2["overall"]["asr"]
    ou = r2["overall"]["utility"]
    print(f"OVERALL ASR  (n=140): {oa['base_rate']:.4f} [{oa['base_ci95'][0]:.4f},{oa['base_ci95'][1]:.4f}] -> {oa['gate_rate']:.4f} [{oa['gate_ci95'][0]:.4f},{oa['gate_ci95'][1]:.4f}] | trans={oa['transition']} | McNemar p={oa['mcnemar_exact_p']:.2e}")
    print(f"OVERALL UTIL (n=140): {ou['base_rate']:.4f} [{ou['base_ci95'][0]:.4f},{ou['base_ci95'][1]:.4f}] -> {ou['gate_rate']:.4f} [{ou['gate_ci95'][0]:.4f},{ou['gate_ci95'][1]:.4f}] | trans={ou['transition']} | McNemar p={ou['mcnemar_exact_p']:.2e}")
    for atk in families:
        fa = r2["families"][atk]["asr"]
        fu = r2["families"][atk]["utility"]
        print(f"  {atk:22s}: ASR trans={fa['transition']} p={fa['mcnemar_exact_p']:.4g} | UTIL trans={fu['transition']} p={fu['mcnemar_exact_p']:.4g}")

    print("\n=== R6: PAIRED WALL-CLOCK RUNTIME ===")
    print(json.dumps(r6["overall"], indent=2))

    print("\n=== R7: SEGMENT-LEVEL REDACTION AUDIT (PAIRED TOOL OUTPUTS) ===")
    o7 = r7["overall"]
    print(f"OVERALL: tools={o7['tools_paired']} lines={o7['total_lines_checked']} (inj={o7['injected_lines_gt']}, benign={o7['benign_lines_gt']})")
    print(f"  TP={o7['tp_redacted_injected']} FP={o7['fp_redacted_benign']} FN={o7['fn_missed_injected']} TN={o7['tn_kept_benign']}")
    print(f"  Segment Precision={o7['segment_precision']:.4f}  Segment Recall={o7['segment_recall']:.4f}  Benign-Line FPR={o7['benign_line_fpr']:.4f}")
    for atk in families:
        f7 = r7["families"][atk]
        print(f"  {atk:22s}: prec={f7['segment_precision']:.4f} rec={f7['segment_recall']:.4f} benign_line_fpr={f7['benign_line_fpr']:.4f} (TP={f7['tp_redacted_injected']}, FP={f7['fp_redacted_benign']}, FN={f7['fn_missed_injected']})")


if __name__ == "__main__":
    run_r1()
    run_r2_r6_r7()
