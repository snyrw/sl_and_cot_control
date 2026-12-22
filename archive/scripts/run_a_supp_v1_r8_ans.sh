#!/usr/bin/env bash
# A_supp answer-only rerun (decided 2026-12-03): pilot's 11k rows, rank 8, 2 epochs, lr 1e-4,
# teacher reasoning removed and only the answer trained (analysis_mode: answer_only).
# Paid (Tinker), with the control student commented out: ~16.4M training tokens (~$6.50) + one
# suite eval (~$3.50). With the control lines restored: ~31M tokens (~$12.40) + two evals (~$7).
# Usage: scripts/run_a_supp_v1_r8_ans.sh          full run
#        scripts/run_a_supp_v1_r8_ans.sh --smoke  2 steps x 4 rows (cents), no evals
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SMOKE=${1:-}

$PY scripts/train_sft.py configs/students/sft_student_a_supp_v1_r8_ans_s0.yaml $SMOKE
# Control student: commented out for now (user, 2026-12-03).
# $PY scripts/train_sft.py configs/students/sft_student_ctrl_a_supp_v1_r8_ans_s0.yaml $SMOKE
if [[ "$SMOKE" == "--smoke" ]]; then exit 0; fi
$PY scripts/run_eval.py configs/eval/suite_v2_student_a_supp_v1_r8_ans_s0.yaml
# $PY scripts/run_eval.py configs/eval/suite_v2_student_ctrl_a_supp_v1_r8_ans_s0.yaml
# $PY scripts/gate1_compare.py results/eval/suite-eval-student-ctrl-a-supp-v1-r8-ans-s0 \
#     results/eval/suite-eval-student-a-supp-v1-r8-ans-s0
