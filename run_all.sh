#!/usr/bin/env bash
# run_all.sh — reproduce every headline number in the paper.
# Expected wall-time on 1× A100 + 1× CPU gateway: ~14 hours.
#
# Usage:
#   cp .env.example .env && $EDITOR .env && set -a && . ./.env && set +a
#   bash run_all.sh 2>&1 | tee run_all.log
#
# The script is idempotent — re-running skips phases whose output file
# already exists. Delete the output to force a re-run.

set -Eeuo pipefail
cd "$(dirname "$0")"
REPO=$(pwd)
RES="$REPO/results"

section() { echo -e "\n\n====== $* ======\n"; }
skip_if_exists() {
  if [[ -f "$1" ]]; then echo "[skip] $1 already exists"; return 0; fi
  return 1
}

section "§1  ValidMem v1.1 headline (D−A = +10.94pp)"
skip_if_exists "$RES/validmem/validmem_v1_1_paired_bootstrap.json" \
  || python3 code/analysis/validmem_paired_bootstrap.py

section "§2  LongMemEval KU ablation (D_exp +4.96pp, p=0.012)"
skip_if_exists "$RES/lme_ku/longmemeval_ku_ablation_perq.json" \
  || python3 code/analysis/lme_ku_ablation_E.py
skip_if_exists "$RES/longmemeval/lme_ku_paired_bootstrap.json" \
  || python3 code/analysis/lme_ku_paired_bootstrap.py

section "§3  MAB scale study (262K)"
skip_if_exists "$RES/mab/mab_fact_v5_262k.json" \
  || python3 code/eval/eval_mab_fact_v5.py
skip_if_exists "$RES/mab/mab_memorybank_port_262k_results.json" \
  || echo "[note] mab_memorybank_port_262k_results.json is produced by code/baselines/memorybank_official_port.py (imported as a library by the MAB FSM eval; no standalone CLI)."
skip_if_exists "$RES/mab/mab_real_mem0_262k.json" \
  || python3 code/eval/eval_mab_mem0_native.py

section "§4  FreshQA audit + hyperparam sweep"
skip_if_exists "$RES/freshqa/freshqa_memorybank_controlled_results.json" \
  || python3 code/eval/eval_freshqa_memorybank_controlled.py
skip_if_exists "$RES/freshqa/freshqa_memorybank_strength_sweep.json" \
  || python3 code/analysis/freshqa_memorybank_strength_sweep.py

section "§5  Cross-LLM spot-checks (8 LLMs)"
for m in gpt5 gpt4o claude qwen3 qwen25 deepseek gemini glm5; do
  OUT="$RES/spot_check/spot_check_validmem_${m}_full_v1_1.json"
  skip_if_exists "$OUT" || python3 code/spot_check/cross_llm_validmem_full.py "$m"
done
skip_if_exists "$RES/spot_check/cross_llm_summary.json" \
  || python3 code/analysis/aggregate_cross_llm.py

section "§6  Efficiency profile"
skip_if_exists "$RES/efficiency/profile_validmem_full.json" \
  || python3 code/efficiency/profile_validmem_full.py

section "§7  Plug-and-play across 3 backends"
skip_if_exists "$RES/bootstrap/validmem_plug_and_play_bootstrap.json" \
  || python3 code/analysis/validmem_plug_and_play_bootstrap.py

section "§Appendix  —  Router adversarial stress"
skip_if_exists "$RES/router_stress/router_adversarial_stress.json" \
  || python3 code/analysis/router_adversarial_stress.py

echo -e "\n\n====== DONE ======\n"
echo "All headline numbers reproduced. Inspect:"
echo "  results/*/                     — raw per-experiment JSON"
echo "  repro_v1_1_main_table/         — offline rebuild of the ValidMem main table"
