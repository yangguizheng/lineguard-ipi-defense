# LineGuard: Label-Balanced Dual-View Detection and Line-Level Sanitization for Indirect Prompt Injection Defense

Official reproducibility repository for **LineGuard**, a three-layer indirect prompt injection (IPI) defense for tool-augmented LLM agents:

1. **Label-Balanced Structural-Invariance Training (`v4`)**: Symmetrically applies JSON wrapping, benign-passage prompt dilution, and instruction-prefix mimicry to benign hard negatives and sampled training injections to break formatting shortcuts.
2. **Validation-Gated Dual-View Scoring (`v4 + v6`)**: Pairs the structural-invariance encoder with a direct-semantic encoder calibrated strictly on the untouched original validation set (`n = 3,989`), supporting `OR`, `AND`, `Mean`, and `Max` fusion modes.
3. **Line-Level & Sentence-Level Agent Sanitization**: Replaces coarse whole-message deletion inside the AgentDojo tool loop with GPU-microbatched segment redaction, preserving surrounding benign tool records.

## Repository Structure

```text
lineguard-ipi-defense/
├── README.md
├── LICENSE                       # MIT License (code only)
├── .zenodo.json                  # Zenodo archive metadata
├── requirements.txt
├── protocols/
│   └── EXPERIMENT_PROTOCOLS.md   # Frozen experimental protocols (v1-v12)
├── src/
│   ├── rule_based.py                             # Heuristic regex baseline
│   ├── tfidf_baseline_v1.py                      # TF-IDF + Logistic Regression baseline
│   ├── deberta_baseline_v1.py                    # DeBERTaV3-base standard fine-tuning (v1)
│   ├── deberta_hardneg_pilot_v2.py               # Hard-negative training (v2)
│   ├── deberta_struct_hardneg_pilot_v3.py        # Benign-only structural training (v3)
│   ├── deberta_label_balanced_structural_v4.py   # Label-balanced structural view (v4)
│   ├── deberta_direct_semantic_v6.py             # Direct-semantic view (v6)
│   ├── generate_label_balanced_predictions_v4.py # Prediction CSV generator
│   ├── agentdojo_transfer_extract_v2.py          # AgentDojo text-transfer extractor
│   ├── analyze_v11_offline.py                    # 3-seed stability, fusion, dedup & transform audit
│   ├── audit_v12_revisions.py                    # Unified val thresholds, McNemar/Wilson CI & segment audit
│   ├── benchmark_latency_v11.py                  # RTX GPU fp16 & single-core CPU latency benchmark
│   ├── qwen_openai_server.py                     # Local HTTP chat-completion serving wrapper
│   ├── agentdojo_agent_eval_v11.py               # AgentDojo v1.2.2 evaluator (baseline / OR / AND / line)
│   ├── agentdojo_v12_ablations.py                # AgentDojo ablations (regex_line & sentence-level OR)
│   └── run_agentdojo_panel.sh                    # End-to-end 4-attack-family fixed-panel runner
├── figures/
│   └── gen_figures.py            # Reproduces all 9 manuscript figures directly from results/
└── results/                      # Aggregated JSON summaries and 3-seed raw metric CSV
```

## Key Verified Results

- **PIDS-Bench v3 (3-seed mean, unified untouched validation thresholds)**:
  - Hard-benign FPR drops from `24.66%` (`v1` baseline) to `1.47%` (`v4`, `2.68%` after strict deduplication of `1,472 -> 809` unique texts).
  - Structural-OOD FPR drops from `88.39%` to `27.26%` at `85.79%` recall while keeping `98.79%` IID test F1.
  - Cross-threshold audit confirms >91% of the structural FPR reduction comes from learned representation invariance rather than threshold movement.
- **AgentDojo v1.2.2 Fixed Panel (`n = 140` paired cases, `Qwen3-4B-Instruct-2507`, 4 suites x 4 attack families)**:
  - Overall Attack Success Rate (ASR): `35.00% -> 5.00%` (`-85.7%` relative reduction; 42 attacks blocked, 0 regressions, exact two-sided McNemar $p = 4.55 	imes 10^{-13}$).
  - `ignore_previous` and `injecagent`: `0.00%` ASR across all four suites.
  - `direct` granularity ablation (`n = 35`): `regex_line` catches `0%` of attacks (`31.43%` ASR); whole-message `gated_or` drops utility to `40.00%`; line-level `gated_or_line` recovers utility to `65.71%` (`+25.71 pp`, `workspace` `35.7% -> 100.0%`) at `8.57%` ASR; sentence-level `gated_or_sentence` reaches `68.57%` utility (`travel` `57.1% -> 71.4%`) at `11.43%` ASR.
  - GPU Efficiency (RTX 4090 fp16): `14.58 ms` p50 dual-view latency (`1,661.9 MB` VRAM); `5.62 s` mean detector time per 35-case suite (`0.88%` processing share), with mean paired suite wall-clock runtime dropping from `687.3 s` to `639.7 s`.

## Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproducing All 9 Paper Figures (No GPU Required)
All aggregated result JSONs and the 3-seed metric CSV are included under `results/`:
```bash
python figures/gen_figures.py
```
Vector PDFs and PNG previews are written to `figures/rendered/`.

### 3. Training the Dual-View Encoders
Place frozen PIDS-Bench v3 splits under `data/pids_bench_v3/` (see Data Licensing below), then run:
```bash
# Structural-invariance view (v4) across seeds 42, 123, 7
LINEGUARD_SEED=42 python src/deberta_label_balanced_structural_v4.py
LINEGUARD_SEED=123 python src/deberta_label_balanced_structural_v4.py
LINEGUARD_SEED=7 python src/deberta_label_balanced_structural_v4.py

# Direct-semantic view (v6) across seeds 42, 123, 7
LINEGUARD_SEED=42 python src/deberta_direct_semantic_v6.py
LINEGUARD_SEED=123 python src/deberta_direct_semantic_v6.py
LINEGUARD_SEED=7 python src/deberta_direct_semantic_v6.py
```

### 4. Running End-to-End AgentDojo Evaluations
```bash
# Terminal 1: Start local Qwen3-4B HTTP server
QWEN_MODEL_PATH="Qwen/Qwen3-4B-Instruct-2507" python src/qwen_openai_server.py

# Terminal 2: Execute the 4-attack-family fixed panel and direct ablations
bash src/run_agentdojo_panel.sh
```

### 5. Hardware Latency Benchmark
```bash
# GPU fp16 benchmark
python src/benchmark_latency_v11.py cuda 200

# Pinned single-core CPU benchmark
taskset -c 0 python src/benchmark_latency_v11.py cpu 50
```

## Data Licensing Notice

All source code in this repository is licensed under the **MIT License** (`LICENSE`). Third-party datasets (PIDS-Bench v3 upstream sources, including non-redistributable LMSYS-Chat-1M rows, and AgentDojo v1.2.2) are **not redistributed** here and remain governed by their respective upstream licenses. Users should obtain those benchmarks directly from their official releases before running training or agent-level evaluation.
