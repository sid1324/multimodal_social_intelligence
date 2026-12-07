#!/bin/bash
# After queue 6: combination check (arm E) and the task-arithmetic checkpoint with its two controls.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
$PY dev_combo.py --alpha 2 --steer-layer 22 --steer-scale -4 > $LOG/dev_combo_r0_a2.log 2>&1
$PY make_lora_ckpt.py --alpha 2 --name ta_r0_a2 > $LOG/make_ta_r0_a2.log 2>&1
$PY make_lora_ckpt.py --alpha -2 --name ctrl_ta_r0_neg2 > $LOG/make_ctrl_ta_r0_neg2.log 2>&1
$PY make_lora_ckpt.py --recipe rand0 --alpha 2 --name ctrl_ta_rand0_a2 > $LOG/make_ctrl_ta_rand0_a2.log 2>&1
echo QUEUE8_DONE > $LOG/queue8.done
