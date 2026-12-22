#!/usr/bin/env bash
# One-time T2/T3 evaluation of the frozen models (docs/freeze.md), dev thresholds frozen via --threshold-from.
# Run from the repo root in Git Bash. Each run logs to results/experiment_logs/eval_<run>.out.
set -u
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
py=.venv/Scripts/python.exe
L=results/experiment_logs
for set in t2:t2_aiforge_v1:test_t2 t3:t3_aiforge_v2:test_t3; do
  IFS=: read -r tag data split <<<"$set"
  for s in 0 1 2; do
    for c in A:final_b2_A B:final_b2_B_glyph; do
      IFS=: read -r cond dir <<<"$c"
      run=fin${cond}_s${s}_${tag}
      echo "=== $run $(date)"
      $py -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/${dir}_s${s}/best.pt \
        --data data/processed/$data --split $split --threshold-from results/metrics/fin${cond}_s${s}_dev.json \
        --run-name $run > $L/eval_$run.out 2>&1 || echo "FAIL $run"
    done
  done
  echo "=== trufor_${tag} $(date)"
  $py -m src.evaluation.evaluate --model trufor --data data/processed/$data --split $split \
    --threshold-from results/metrics/trufor_dev.json --run-name trufor_${tag} > $L/eval_trufor_${tag}.out 2>&1 \
    || echo "FAIL trufor_${tag}"
done
echo "=== done $(date)"
