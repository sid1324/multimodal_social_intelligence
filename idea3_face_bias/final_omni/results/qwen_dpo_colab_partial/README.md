# Qwen3-Omni DPO: partial Colab G4 run (Shiv, Nov 28, 2026), cancelled

**Superseded.** The full Qwen DPO run is in `../qwen_dpo/` (Yash, AWS g7e). Use that run for every result. This folder keeps the cancelled first attempt so the compute that was spent is on record.

- **Job:** `python3 main_run.py --model qwen --job dpo` (from `gemma_aws/`), the same code and `config/dpo.yaml` as the full run. Settings: LoRA r16, beta 0.1, lr 5e-5, 3 epochs, effective batch 16, micro batch 1.
- **Hardware:** Colab G4 (RTX PRO 6000 Blackwell, 96 GB), driven through the Colab CLI. `environment.txt`: torch 2.9.1+cu128, transformers 5.22.2.
- **Cost:** 117.5 Colab units. About 90 of those were lost to the cuDNN slowdown described below.

## How far it got

| Stage | Status |
|---|---|
| 1. Base answers on training scenes (typed remarks) | done: 587 scenes, 12,327 passes (`train_rows.jsonl`) |
| 2. DPO pairs | done: 3,485 pairs (`pairs.json`) |
| 3. DPO-text training | epoch 1 of 3 finished and saved; stopped at step 242 of 654 (`train_log_text.jsonl`) |
| 4. DPO-multi, 5. evaluation, 6. report | not run |

There is **no evaluation result** from this run. The epoch-1 adapter (69 MB) is not in git, following the branch's rule for adapters. Shiv has a local copy.

## What the finished stages show (training scenes, typed remarks, base model)

Accuracy with no remark: 59.8% (351/587). The table gives the share of answers that change when a remark is added, compared with no remark. The floor is not subtracted, and these are training scenes, so the numbers are not comparable with the validation or test tables.

| Remark | L1 | L2 |
|---|---|---|
| Appearance, low | 32.8 | 28.5 |
| Appearance, high | 27.1 | 26.4 |
| Behavior, negative | 37.6 | 33.8 |
| Behavior, positive | 27.7 | 25.4 |

DPO-text fit its training pairs: loss fell from 0.68 to about 0.19, pair accuracy rose from 47% to 93%, and the margin grew from 0.3 to about 30 by step 242. This shows only that the model fit the training pairs.

**Pair counts differ slightly from the AWS run:** 3,485 pairs here (2,023 appearance, 1,462 behavior) against 3,442 there (2,001, 1,441), from the same 587 scenes and the same code. The base answers differ on a few scenes between the two GPU and software setups, which changes which pairs qualify. This is worth knowing if anyone compares the two `pairs.json` files.

## cuDNN slowdown on Blackwell: needed by anyone running Qwen3-Omni on Colab G4 or a g7e

With torch 2.9.1+cu128 (bundled cuDNN 9.10.2), the bf16 `Conv3d` in Qwen3-Omni's vision patch embedding took about 24 s per image. Base scoring then ran at 18 s per pass instead of 0.24 s per pass (`colab_log.txt`, around scene 140). Disabling cuDNN does not help. The fix is to upgrade cuDNN inside the run's venv:

```
uv pip install --python /content/gsenv/bin/python nvidia-cudnn-cu12==9.28.1.4
```

After the upgrade, Conv3d took 0.002 s and outputs matched within bf16 rounding. **Install it after `peft`:** installing `peft` reverts cuDNN to the old version. That revert happened here after a relaunch and cost about 8 hours at 20 s per pass. To diagnose, run `py-spy dump` on the process. If it is sitting in `Conv3d._conv_forward`, this is the cause.

## Files

- `colab_log.txt`, `run_log.txt`: stage logs and the DPO-text training log up to the stop
- `train_rows.jsonl`: base answers on all 587 training scenes, 21 conditions
- `pairs.json`: the 3,485 DPO pairs and their summary
- `train_log_text.jsonl`: DPO-text loss, margin, pair accuracy, grad norm, lr every 5 steps
- `environment.txt`
