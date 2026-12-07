#!/bin/bash
# Arm C checkpoints: abstention subspace projected out of the top-8 writers, plus two controls (same matrices).
# Arm E checkpoint: the arm-A steering edit stacked on the arm-B merge, plus a control with a placebo steering direction.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
$PY make_ablation.py --layer 22 --k 8 --name abl_none_L22_k8 --save > $LOG/make_abl_none_L22_k8.log 2>&1
$PY make_ablation.py --layer 22 --k 8 --control rand --name ctrl_abl_rand_L22_k8 --save > $LOG/make_ctrl_abl_rand_L22_k8.log 2>&1
$PY make_ablation.py --layer 22 --k 8 --control perm0 --name ctrl_abl_perm0_L22_k8 --save > $LOG/make_ctrl_abl_perm0_L22_k8.log 2>&1
$PY make_lora_ckpt.py --alpha 2 --steer-layer 22 --steer-scale -4 --steer-dir none --name combo_ta_r0_a2_steer_antinone_L22_x4 > $LOG/make_combo.log 2>&1
$PY make_lora_ckpt.py --alpha 2 --steer-layer 22 --steer-scale -4 --steer-dir perm0 --name ctrl_combo_ta_r0_a2_steer_perm0_L22_x4 > $LOG/make_ctrl_combo.log 2>&1
echo QUEUE9_DONE > $LOG/queue9.done
