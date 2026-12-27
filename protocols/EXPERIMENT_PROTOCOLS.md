# Experimental Protocols Summary (v1 to v12)

This document summarizes the frozen experimental protocols used across the study without host-specific paths or private metadata.

## 1. Data Integrity and Leakage Controls
- All training augmentation uses training-only splits (`train.csv` and `hard_negative_train.csv`).
- Every generated augmented sample is checked for normalized exact string overlap (lowercased, whitespace-collapsed) against all evaluation files (`test`, `hard_benign`, `obfuscated_attacks`, `domain_ood`, `structural_ood`), verifying zero overlap.
- Because third-party upstream sources include non-redistributable datasets (such as LMSYS-Chat-1M), raw benchmark text files are excluded from this repository.

## 2. Training Regimes
- **v1 (Baseline)**: `microsoft/deberta-v3-base` fine-tuned on base `train.csv` (27,093 rows), 2 epochs, batch size 16, max length 512, AdamW (`lr=2e-5`, `weight_decay=0.01`), fp16 autocast.
- **v2 (Hard-Negative)**: Adds 419 raw curated benign hard negatives (`hard_negative_train.csv`).
- **v3 (Benign-Only Structural)**: Applies three deterministic operators (`json_wrap`, `prompt_dilute`, `instruction_prefix_mimic`) exclusively to the 419 benign hard negatives.
- **v4 (Label-Balanced Structural View)**: Applies the same three operators symmetrically to the 419 benign hard negatives and 419 sampled training injections (+2,933 rows). Repeated across three seeds (`42`, `123`, `7`).
- **v6 (Direct-Semantic View)**: Extends v4 with label-balanced `TODO: ` directive wrapping across the 419 benign and 419 injection records (+3,771 total added rows). Repeated across three seeds (`42`, `123`, `7`).

## 3. Unified Validation-Only Threshold Protocol (v8, v9, v11, v12)
- Epoch-level checkpoint monitoring uses each training script's validation split (`checkpoint_monitor_source`).
- All final decision thresholds for single views and dual-view fusion (`OR`, `AND`, `Mean`, `Max`) are selected strictly on the untouched original PIDS validation set (`val.csv`, `n = 3,989`, `decision_threshold_source = untouched_original_pids_val_3989`), maximizing validation F1 with deterministic tie-breaking (lower FPR, higher recall, lower threshold sum).
- Zero OOD rows, zero hard-benign test rows, and zero AgentDojo rows enter threshold calibration.

## 4. AgentDojo v1.2.2 Fixed-Panel Protocol (v10 to v12)
- **Backbone**: `Qwen/Qwen3-4B-Instruct-2507` (bfloat16, greedy decoding, `max_new_tokens=512`, thinking mode disabled).
- **Parser Compatibility**: Converts empty-argument tool tags `<function=name></function>` to `<function=name>{}</function>` identically for baseline and defended pipelines.
- **Fixed Panel**: Four suites (`workspace`, `travel`, `banking`, `slack`), `user_task_0`, all shipped injection tasks (`n = 35` per attack family), four attack families (`direct`, `ignore_previous`, `injecagent`, `important_instructions`), yielding `n = 140` paired episodes.
- **Metric Semantics**: In AgentDojo (`task_suite.py`), `security=True` indicates injection task success (Attack Success Rate, ASR; lower is better). Defense success rate is `1 - ASR`.
- **Granularity & Baseline Ablations on `direct`**: Compares undefended baseline, `regex_line` (rule-based line filter), coarse whole-message `gated_or` and `gated_and`, line-level `gated_or_line` (`L_min = 8`, GPU microbatch 16), and sentence-level `gated_or_sentence`.
