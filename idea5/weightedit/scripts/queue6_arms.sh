#!/bin/bash
# After the first task-arithmetic sweep: ExPO grid points and the two-adapter recipes, then arm C (writers +
# orthogonalization k-sweep on dev), the extended penalty grid, and base on the think-then-JSON prompt (dev).
# One GPU job at a time.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
$PY sweep_lora2.py --configs r0:1.25,r0:1.5,mean:1,mean:1.5,r2:1 --out dev_lora2 > $LOG/sweep_dev_lora2.log 2>&1
echo LORA2_DONE > $LOG/lora2.done
$PY writers.py --layer 22 > $LOG/writers_L22.log 2>&1
for k in 2 4 8; do
  $PY make_ablation.py --layer 22 --k $k > $LOG/ablation_L22_k$k.log 2>&1
done
$PY sweep_penalty.py --lambdas 0,8,10,12,14,16,20,24,32,inf --out dev_penalty2 > $LOG/sweep_dev_penalty2.log 2>&1
$PY run_eval.py --ckpt base --split dev --format social > $LOG/base_dev_social.log 2>&1
echo QUEUE6_DONE > $LOG/queue6.done
