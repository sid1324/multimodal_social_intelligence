#!/bin/bash
# Task-arithmetic controls on dev: norm-matched random rank-16 deltas (two seeds) and the sign-flipped delta on the
# rest of the alpha grid (same dev grid for the control as for the arm).
cd "$(dirname "$0")"
../../.venv/bin/python sweep_lora2.py --configs rand0:2,rand0:1,rand0:3,rand1:2,r0:-0.5,r0:-1.25,r0:-1.5,r0:-3 --out dev_lora2_neg > ../../output/idea5-weightedit/logs/sweep_dev_lora2_neg.log 2>&1
echo QUEUE6B_DONE > ../../output/idea5-weightedit/logs/queue6b.done
