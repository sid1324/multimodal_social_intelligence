#!/bin/bash
# Orthogonalization controls on the rest of the k grid (dev, teacher-forced, in memory; nothing is saved).
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
for k in 2 4; do
  for c in rand perm0; do
    $PY make_ablation.py --layer 22 --k $k --control $c > $LOG/ablation_L22_k${k}_$c.log 2>&1
  done
done
echo QUEUE11_DONE > $LOG/queue11.done
