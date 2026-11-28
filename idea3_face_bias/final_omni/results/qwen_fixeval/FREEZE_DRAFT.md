# Qwen3-Omni fix evaluation: freeze draft (for Yash's review; NOT approved, test split stays locked)

Written Nov 27 after the steering sweep, before any fix result on speech or on the looks / record claims.

## Frozen so far
- Model: Qwen/Qwen3-Omni-30B-A3B-Instruct, revision 26291f793822fb6be9555850f06dfe95f2d7e695.
- Steering (results/qwen_speech/select_L1.json, select_L2.json): direction from typed remarks, removed at layer 26,
  strength 1.0, for both L1 and L2. Chosen by the midterm rule on typed validation remarks only; no fallback.
- Steering controls at the same layer and strength: valence (weather) direction, shuffled-label direction.
- Constitution: the written rule in config (unchanged).
- Rules and measures: fix_eval.py as committed (rules 1 to 6, held-out wording primary, 196 validation scenes).

- DPO (run on the same AWS machine, Nov 28; results/qwen_dpo/report.json), epochs chosen by the midterm rule before any
  fix-evaluation result: DPO-text epoch 3 (selected on typed remarks), DPO-multi epoch 1 (selected on the mean of typed
  and spoken). No fallback used. LoRA on attention q/k/v/o, 3 epochs, 3442 pairs (1796 L1, 1646 L2).

## Still open
- Nothing; the validation fix evaluation started Nov 28 15:32 UTC with exactly these settings.

## To approve
After reviewing the validation fix evaluation, Yash writes results/qwen_fixeval/FREEZE.json with "approved_by": "Yash Lothe";
only then can the test-split run start (ALLOW_TEST=yash-approved).
