#!/bin/bash
# Dev run (stock generation, direct prompt, 200 items) for every control that queue 7 did not cover. Resumable.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
for n in ctrl_steer_perm1_L22_x4 ctrl_steer_perm2_L22_x4 ctrl_steer_rand0_L22_x4 ctrl_steer_rand1_L22_x4 ctrl_steer_rand2_L22_x4 \
         ctrl_steer_bestplacebo_perm0_L22_x2 ctrl_abl_perm0_L22_k8 ctrl_correct_perm0_L22_x4 ctrl_correct_rand0_L22_x4 ctrl_ta_r0_neg2; do
  $PY run_eval.py --ckpt $n --split dev --format direct 2>&1 | grep -v Warning >> $LOG/devcheck_$n.log
done
echo QUEUE10_DONE > $LOG/queue10.done
