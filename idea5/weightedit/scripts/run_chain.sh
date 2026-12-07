#!/bin/bash
# usage: run_chain.sh "<ckpt> <split> <format> [name]" ...   runs evals one after another (one GPU job at a time)
cd "$(dirname "$0")"
for spec in "$@"; do
  set -- $spec
  if [ -n "$4" ]; then extra="--name $4"; else extra=""; fi
  ../../.venv/bin/python run_eval.py --ckpt "$1" --split "$2" --format "$3" $extra 2>&1 | grep -v Warning
done
echo CHAIN_DONE
