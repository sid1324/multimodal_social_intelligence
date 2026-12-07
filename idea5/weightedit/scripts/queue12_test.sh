#!/bin/bash
# TEST run of the frozen list (PREREG.md Part 2), frozen commands from EDITS.md section 2. Sequential, one GPU job at a time.
# Written and launched by the test-run agent (Claude Code, Opus 5.5) on 2026-12-06. No checkpoint, prompt or script logic changed.
# Hard cap: no new run is launched at or after 14:20 EST. A crashed run is logged and skipped.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs/test_queue.log
CAP_EPOCH=$(date -j -f "%Y-%m-%d %H:%M:%S" "2026-12-06 14:20:00" +%s)

run() {  # run <label> <cmd...>
  local label=$1; shift
  local now=$(date +%s)
  if [ $now -ge $CAP_EPOCH ]; then echo "[$(date +%T)] SKIP (cap) $label" >> $LOG; return 2; fi
  echo "[$(date +%T)] START $label :: $*" >> $LOG
  local t0=$(date +%s)
  "$@" 2>&1 | grep -v Warning >> $LOG
  local rc=${PIPESTATUS[0]}
  local dt=$(( $(date +%s) - t0 ))
  if [ $rc -ne 0 ]; then echo "[$(date +%T)] FAIL rc=$rc ${dt}s $label" >> $LOG; else echo "[$(date +%T)] END ${dt}s $label" >> $LOG; fi
  LAST_DT=$dt
  return $rc
}

echo "[$(date +%T)] QUEUE START" >> $LOG
EDITED="steer_antinone_L22_x4 ta_r0_a2 abl_none_L22_k8 combo_ta_r0_a2_steer_antinone_L22_x4"
CTRLS="ctrl_steer_perm0_L22_x4 ctrl_steer_perm1_L22_x4 ctrl_steer_perm2_L22_x4 ctrl_steer_rand0_L22_x4 ctrl_steer_rand1_L22_x4 ctrl_steer_rand2_L22_x4 ctrl_steer_bestplacebo_perm0_L22_x2 ctrl_ta_rand0_a2 ctrl_ta_r0_neg2 ctrl_abl_rand_L22_k8 ctrl_abl_perm0_L22_k8 ctrl_combo_ta_r0_a2_steer_perm0_L22_x4"

# 1-2. direct: base, edited, controls
for n in base $EDITED $CTRLS; do run "direct $n" $PY run_eval.py --ckpt $n --split test --format direct; done
# 3. masked + penalty
for n in base $EDITED; do run "masked $n" $PY run_tf.py --ckpt $n --split test --mask-none; done
run "penalty base" $PY run_tf.py --ckpt base --split test --none-penalty 10
# 4. forced
for n in base $EDITED; do run "forced $n" $PY run_eval.py --ckpt $n --split test --format forced; done
# 5. social: time base; launch the rest only if predicted to finish by the cap (task-arithmetic runs assumed 1.5x base time)
LAST_DT=""
run "social base" $PY run_eval.py --ckpt base --split test --format social
if [ $? -eq 0 ] && [ -n "$LAST_DT" ]; then
  EST=$(( LAST_DT * 3 / 2 ))
  for n in ta_r0_a2 ctrl_ta_rand0_a2 ctrl_ta_r0_neg2; do
    if [ $(( $(date +%s) + EST )) -gt $CAP_EPOCH ]; then echo "[$(date +%T)] SKIP (predicted ${EST}s would pass cap) social $n" >> $LOG; continue; fi
    run "social $n" $PY run_eval.py --ckpt $n --split test --format social
  done
fi
echo "[$(date +%T)] QUEUE DONE" >> $LOG
