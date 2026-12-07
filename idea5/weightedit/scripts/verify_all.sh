#!/bin/bash
# CPU-only: header check + tensor-by-tensor comparison with base for every checkpoint that has no VERIFY.json yet.
cd "$(dirname "$0")"
for d in ../../output/idea5-weightedit/checkpoints/*/; do
  n=$(basename "$d")
  [ -f "$d/EDIT.json" ] || continue
  [ -f "$d/VERIFY.json" ] && continue
  ../../.venv-lang/bin/python check_header.py "$n" && ../../.venv/bin/python verify_ckpt.py "$n" --cpu 2>&1 | grep -v Warning
done
