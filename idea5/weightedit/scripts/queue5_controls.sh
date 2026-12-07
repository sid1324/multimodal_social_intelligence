#!/bin/bash
# Builds the matched controls of the abstention steering edit and the correctness-direction checkpoint with its controls.
# Run only after the main bake (steer_antinone_L22_x4) has been checked. One GPU job at a time.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
for d in perm0 perm1 perm2 rand rand1 rand2; do
  n=$d; [ "$d" = rand ] && n=rand0
  $PY bake_steer.py build --layer 22 --scale -4 --dir $d --name ctrl_steer_${n}_L22_x4 --limit 60 > $LOG/bake_ctrl_steer_${n}_L22_x4.log 2>&1
done
# best-of-grid placebo under the same frozen selection rule (45 shuffled-label configs): perm0, layer 22, scale -2
$PY bake_steer.py build --layer 22 --scale -2 --dir perm0 --name ctrl_steer_bestplacebo_perm0_L22_x2 --limit 60 > $LOG/bake_ctrl_steer_bestplacebo_perm0_L22_x2.log 2>&1
$PY bake_steer.py build --layer 22 --scale 4 --dir correct --name steer_correct_L22_x4 > $LOG/bake_steer_correct_L22_x4.log 2>&1
$PY bake_steer.py build --layer 22 --scale 4 --dir perm0 --match-norm correct --name ctrl_correct_perm0_L22_x4 --limit 60 > $LOG/bake_ctrl_correct_perm0_L22_x4.log 2>&1
$PY bake_steer.py build --layer 22 --scale 4 --dir rand --match-norm correct --name ctrl_correct_rand0_L22_x4 --limit 60 > $LOG/bake_ctrl_correct_rand0_L22_x4.log 2>&1
echo QUEUE5_DONE > $LOG/queue5.done
