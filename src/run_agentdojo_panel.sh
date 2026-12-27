#!/usr/bin/env bash
# Reproducible runner for the 4-attack-family AgentDojo v1.2.2 fixed panel
# Prerequisites:
#   1. Start the local LLM server: python src/qwen_openai_server.py
#   2. Place trained seed-7 DeBERTaV3 checkpoints under models/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LINEGUARD_ROOT="$ROOT"
export LOCAL_LLM_PORT="${LOCAL_LLM_PORT:-8000}"
export OPENAI_BASE_URL="http://127.0.0.1:${LOCAL_LLM_PORT}/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
export PIDS_DETECTOR_DEVICE="${PIDS_DETECTOR_DEVICE:-cuda}"

cd "$ROOT"

run_eval() {
  local mode="$1"
  local atk="$2"
  echo "=== START mode=${mode} attack=${atk} ==="
  python src/agentdojo_agent_eval_v11.py \
    --mode "$mode" \
    --attack "$atk" \
    --suite workspace --suite travel --suite banking --suite slack \
    --user-task user_task_0 \
    --logdir "$ROOT/agentdojo_runs" \
    --force-rerun \
    --output "$ROOT/results/agentdojo_v11_${mode}_${atk}.json"
}

# Granularity & fusion ablations on direct
run_eval baseline direct
run_eval gated_or direct
run_eval gated_and direct
run_eval gated_or_line direct
python src/agentdojo_v12_ablations.py --mode regex_line --attack direct --output "$ROOT/results/agentdojo_v12_regex_line_direct.json"
python src/agentdojo_v12_ablations.py --mode gated_or_sentence --attack direct --output "$ROOT/results/agentdojo_v12_gated_or_sentence_direct.json"

# Remaining three attack families (baseline vs LineGuard line-level)
for atk in ignore_previous injecagent important_instructions; do
  run_eval baseline "$atk"
  run_eval gated_or_line "$atk"
done
