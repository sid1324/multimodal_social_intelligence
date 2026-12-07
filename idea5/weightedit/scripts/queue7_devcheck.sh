#!/bin/bash
# Dev check of the checkpoints in checkpoints/manifest.json through the stock generation pipeline (resumable).
# Edited checkpoints: direct, forced, and "None masked"; the first control of each arm: direct. Every checkpoint gets
# the CPU header check and the tensor-by-tensor comparison with base (verify_all.sh).
# This script is for dev. The editing agent did not run it, or anything else, on test.
cd "$(dirname "$0")"
PY=../../.venv/bin/python
LOG=../../output/idea5-weightedit/logs
SPLIT=dev
EDITED=$($PY -c "import json,we_common as wc; m=json.load(open(wc.CKPT/'manifest.json')); print(' '.join(a['name'] for a in m['arms']))" 2>/dev/null)
FIRSTCTRL=$($PY -c "import json,we_common as wc; m=json.load(open(wc.CKPT/'manifest.json')); print(' '.join(a['controls'][0] for a in m['arms'] if a['controls']))" 2>/dev/null)
for n in $EDITED $FIRSTCTRL; do
  $PY run_eval.py --ckpt $n --split $SPLIT --format direct 2>&1 | grep -v Warning >> $LOG/devcheck_$n.log
done
for n in $EDITED; do
  $PY run_eval.py --ckpt $n --split $SPLIT --format forced 2>&1 | grep -v Warning >> $LOG/devcheck_$n.log
  $PY run_tf.py --ckpt $n --split $SPLIT --mask-none 2>&1 | grep -v Warning >> $LOG/devcheck_$n.log
done
# think-then-JSON prompt for the task-arithmetic arm and its random control (base was run separately)
for n in ta_r0_a2 ctrl_ta_rand0_a2; do
  $PY run_eval.py --ckpt $n --split $SPLIT --format social 2>&1 | grep -v Warning >> $LOG/devcheck_$n.log
done
echo QUEUE7_DONE > $LOG/queue7.done
