# EDITS: what was changed in Qwen3-VL-8B-Instruct, how each edit was chosen, and how to test it

Written 2026-11-25 by the editing agent (Claude, Fable 5.2). Checkpoint list frozen 2026-11-25 16:37 EST (PREREG.md Part 2); dev checks and this file completed 2026-11-25 17:48 EST.

**Scope.** I computed the edits from the 400 edit-train items, chose layer, scale and merge coefficient on the
200-item dev split, wrote the checkpoints and their matched controls, and verified the files. I did not run the
200 test items, the collateral benchmark, or any final scoring; a separate agent does that. The frozen list and
the decision rules are in
`output/idea5-weightedit/PREREG.md` (Part 2).

**Summary.** Four edited checkpoints are ready for test. Every one of them acts on the same failure: the base
model chooses "None of these ..." in about 15% of answers, although "None" is correct in 1 to 3% of train
items. Three of the edits remove most of that abstention and gain on dev:

- arm A, a rank-2 closed-form edit of one MLP matrix: dev joint accuracy 0.475 to 0.550;
- arm B, the existing GRPO LoRA delta merged at twice its trained scale: 0.555;
- arm E, A stacked on B: 0.570.

The fourth, arm C, projects the abstention subspace out of eight matrices (the edit type of the published
work). It removes little abstention and does not move dev accuracy (0.480).

The base model with the "None" digit masked or penalised at decoding, with no weight change at all, gets 0.530 to
0.535 on the same items, and 0.535 when the "None" options are removed from the prompt. Measured against those
references, A, B and E are 2 to 4 points ahead on dev (for example under forced choice: A +2.0, B +2.5, E +4.0),
which is inside the noise of 200 items (exact p from 0.17 to 0.56) and comes from the same items the edits were
selected on. C is 3.5 points behind under forced choice (p = 0.04). So the dev evidence supports "the edits remove
an abstention failure", which is also what the weight-editing result that motivated this work reports for its
own case. It does not establish "the edits improve social reasoning". Whether there is anything beyond
abstention is what the test comparisons against the masked, penalised and forced-choice base are for.

One control needs attention when the test table is read. A is ahead of its six matched controls (same layer,
scale and norm) by 6.5 to 12.5 points on dev. But the placebo direction picked by the same selection rule out of
45 placebo configs gains 5.0 points on dev by itself (0.525) while leaving abstention at 11.5%. Selection on 200
dev items is therefore worth several points here whatever is selected.

## 1. Checkpoints

Root: `output/idea5-weightedit/checkpoints/` (machine-readable
list: `manifest.json` in that directory). Base, unmodified:
`models/Qwen3-VL-8B-Instruct`.

| checkpoint | role | tensors changed | stored as | dev joint | change vs base in pp (fixed / broken) | "None" picks (action / justification) |
|---|---|---|---|---|---|---|
| `steer_antinone_L22_x4` | **edited** (arm A) | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.550 | +7.5 (23 / 8) | 1.5% / 3.0% |
| `ctrl_steer_perm0_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.485 | +1.0 (11 / 9) | 16.5% / 16.5% |
| `ctrl_steer_perm1_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.435 | -4.0 (3 / 11) | 24.5% / 24.5% |
| `ctrl_steer_perm2_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.425 | -5.0 (10 / 20) | 17.0% / 17.0% |
| `ctrl_steer_rand0_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.480 | +0.5 (4 / 3) | 13.5% / 13.5% |
| `ctrl_steer_rand1_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.455 | -2.0 (2 / 6) | 15.5% / 15.5% |
| `ctrl_steer_rand2_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.455 | -2.0 (1 / 5) | 15.0% / 15.0% |
| `ctrl_steer_bestplacebo_perm0_L22_x2` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.525 | +5.0 (13 / 3) | 11.5% / 11.5% |
| `ta_r0_a2` | **edited** (arm B) | 252 matrices, rank 16 each | float32 | 0.555 | +8.0 (21 / 5) | 1.0% / 1.5% |
| `ctrl_ta_rand0_a2` | control | 252 matrices, rank 16 each | float32 | 0.475 | +0.0 (0 / 0) | 14.5% / 14.5% |
| `ctrl_ta_r0_neg2` | control | 252 matrices, rank 16 each | float32 | 0.220 | -25.5 (6 / 57) | 65.0% / 65.0% |
| `abl_none_L22_k8` | **edited** (arm C) | 8 matrices (`o_proj` / `down_proj`, layers 18-22), rank 2 each | bf16 | 0.480 | +0.5 (5 / 4) | 12.0% / 11.5% |
| `ctrl_abl_rand_L22_k8` | control | 8 matrices (`o_proj` / `down_proj`, layers 18-22), rank 2 each | bf16 | 0.475 | +0.0 (0 / 0) | 14.5% / 14.5% |
| `ctrl_abl_perm0_L22_k8` | control | 8 matrices (`o_proj` / `down_proj`, layers 18-22), rank 2 each | bf16 | 0.475 | +0.0 (3 / 3) | 14.0% / 13.5% |
| `combo_ta_r0_a2_steer_antinone_L22_x4` | **edited** (arm E) | 252 matrices, rank 16 each + rank-2 steering on layer 22 MLP `down_proj` | float32 | 0.570 | +9.5 (27 / 8) | 0.0% / 0.5% |
| `ctrl_combo_ta_r0_a2_steer_perm0_L22_x4` | control | 252 matrices, rank 16 each + rank-2 steering on layer 22 MLP `down_proj` | float32 | 0.555 | +8.0 (24 / 8) | 3.0% / 3.5% |
| `steer_correct_L22_x4` | **edited, not in the test list** (arm D) | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.545 | +7.0 (17 / 3) | 6.5% / 7.5% |
| `ctrl_correct_perm0_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.400 | -7.5 (3 / 18) | 22.0% / 21.5% |
| `ctrl_correct_rand0_L22_x4` | control | 1 matrix (layer 22 MLP `down_proj`), rank 2 | bf16 | 0.480 | +0.5 (2 / 1) | 14.5% / 14.5% |

Dev numbers in this table are from the checkpoint files, loaded with the stock loader and run through
`mlx_vlm.generate` on the 200 dev items with the direct prompt. Base on the same items: joint 0.475, "None" picked
in 14.5% of action answers. Paired statistics for each row are in section 6.

## 2. How to run the checkpoints on test

Nothing in this section has been run on test by me. The same scripts produced every dev number below.

**Loading.** Every checkpoint is a complete model directory in the original Hugging Face layout (same tensor
names, same four shards, same config and tokenizer files). `mlx_vlm.load(<dir>)` reads it without conversion,
which is how the harness loads it. There are two storage cases.

- *Rank-2 checkpoints* (arms A, C, D and their controls): every tensor is bf16, exactly like the base. The edit
  was computed in float32 and the edited matrix was then rounded to bf16; the cosine between the stored and
  the intended update is 0.997 to 0.99994 and is recorded per tensor in each `EDIT.json`. These load at any
  dtype and run at base speed. I chose this after measuring that one float32 matrix inside a bf16 model makes MLX
  promote every later activation to float32 and run about twice as slowly, and because it keeps the edited model
  in the same numerics as the base. The arm-A checkpoint stored this way gives the same dev picks as the
  float32 version on 200 of 200 items.
- *Task-arithmetic checkpoints* (arm B, arm E and their controls): the 252 merged matrices are float32 and
  everything else is the unchanged bf16. Do not cast these to bf16 or fp16 on load (for example
  `dtype=torch.bfloat16` in transformers): the merge is below bf16 resolution (rounded, its cosine with the
  intended update is 0.33 and 5% of entries change). With transformers use `dtype=torch.float32`. They are
  about 31 GB each.

**Environment.** `.venv` (mlx 0.32.3, mlx_vlm 0.7.4). One GPU
job at a time. About 0.8 s per item for the direct prompt and 0.45 s teacher-forced on base and on the rank-2
checkpoints, so 200 items take about 3 minutes per run; the task-arithmetic checkpoints run the whole decoder
in float32 and take about 1.5 s per item (about 5 minutes per run).

**Commands** (run from `scripts/weightedit`; `<name>` is `base`
or a checkpoint directory name). The runners write raw replies only and never read an answer key.
`run_eval.py` appends one row per item and resumes where it stopped; `run_tf.py` writes its file when the run
ends and skips a run whose file already exists.

```
# primary benchmark: project prompt (lora_pilot "direct"), greedy, 32 new tokens, stock mlx_vlm.generate
../../.venv/bin/python run_eval.py --ckpt <name> --split test --format direct
# forced choice: the two "None" options removed from the prompt
../../.venv/bin/python run_eval.py --ckpt <name> --split test --format forced
# original prompt, "None" digit excluded from the argmax at both decision positions (teacher-forced)
../../.venv/bin/python run_tf.py   --ckpt <name> --split test --mask-none
# zero-weight-edit control on the base model: decode-time penalty on the "None" digit, lambda tuned on dev
../../.venv/bin/python run_tf.py   --ckpt base   --split test --none-penalty 10
# think-then-JSON prompt of the RL pilot (for the task-arithmetic arm and its control, and base)
../../.venv/bin/python run_eval.py --ckpt <name> --split test --format social
# scoring (reads output/idea5-midterm/lora_pilot/answer_key.json; the runners above never read it)
../../.venv/bin/python score.py --split test --format direct
../../.venv/bin/python final_stats.py --split test      # all tables: primary contrasts, controls, falsification strata
```

Outputs go to `output/idea5-weightedit/results/test/<format>/<name>.jsonl`.
`final_stats.py` reads the frozen list from
`output/idea5-weightedit/checkpoints/manifest.json` and writes
`output/idea5-weightedit/scored_test.json`. It was exercised on
dev only (`scored_dev.json`).

`run_tf.py` is a teacher-forced runner: it feeds `{"action": `, takes the argmax over the five digits, feeds
that digit and `, "justification": `, and takes the second argmax. Without `--mask-none` it reproduces the stock
generation's picks (checked: 399 of 400 edit-train items and 200 of 200 dev items for base). It exists because
masking and the penalty need the logits.

**Collateral check (not run by me, scripts untested).** `run_general.py --ckpt <name>` runs a fixed 200-question
MMBench-EN dev subset and a WikiText-2 perplexity (first 2,500 words of the test split; the read-out fit used a
disjoint later chunk), and `score_general.py` scores them against
`output/idea5-weightedit/private/key_mmbench.json`. The data are
prepared in `data/general_bench/prepared/`. I was told not to run
this benchmark, so these two scripts have never been executed, apart from the text-only forward pass they share
with the read-out fit. Treat them as a draft.

**What to compare** (the rules are in PREREG.md Part 1):
1. edited minus base on `direct`, paired, exact McNemar and bootstrap CI;
2. edited minus each matched control on `direct`;
3. edited minus base on `forced` and on `masked`, and edited (plain decoding) minus base with the penalty or
   the mask. If these are all at or below zero, the edit only suppressed abstention;
4. the two strata of test items (base picked "None" or not), which `final_stats.py` prints.

## 3. Abstention steering, baked in (arm A) and the correctness direction (arm D)

### 3.1 The failure mode, measured on train

On the 400 edit-train items the base model picks "None of these ..." for the action in 71 answers (17.8%) and
for the justification in 74 (18.5%). "None" is the gold answer in 5 of those 400 items (1.25%). On dev the
rates are 14.5% picked against 6 of 200 gold (3%). So the model abstains about five to ten times more often than
the labels warrant. This is the one large, systematic error I could find on train. Arms A, C and D were built to
remove it, and the GRPO delta of arm B turned out to remove it as well.

### 3.2 Directions (edit-train only)

For every edit-train item I teacher-forced the reply prefix `{"action": ` and read the output of all 36 decoder
layers at the last token (the space before the action digit), took the model's own greedy digit, then did the
same for the justification digit. That gives two "decision positions", A and J, per item.

- `none`: mean activation where the model picked "None" minus mean where it picked a real option, computed
  inside each group of items that show "None" in the same slot (1 to 5) and averaged over the five slots.
  Separate vectors for A and J.
- `pair` (suggested by the Gemini advisor): the same item under the 5-option prompt minus the forced 4-option
  prompt, averaged over the items where the model picks "None".
- `correct`: mean where the pick was gold minus mean where it was not, inside groups that emitted the same digit.
- `perm0`, `perm1`, `perm2`: the `none` recipe with the "picked None" labels shuffled inside each slot group
  (three independent draws), rescaled per layer to the norm of `none`. These are the placebo directions.
- `rand`, `rand1`, `rand2`: Gaussian directions with the norm of `none`.

Only `correct` uses gold labels. `none`, `pair`, the placebos and the read-outs of section 3.5 need the model's
own picks and the position of the "None" option in the prompt, nothing else, so arm A uses no train label at
all; dev labels enter only through the choice of layer and scale.

Facts about the directions at the five layers of the grid (10, 14, 18, 22, 26):

| quantity | position | L10 | L14 | L18 | L22 | L26 |
|---|---|---|---|---|---|---|
| split-half cosine of `none` (two random halves of edit-train, 10 repeats) | A | 0.22 | 0.33 | 0.67 | 0.91 | 0.93 |
| | J | 0.17 | 0.87 | 0.96 | 0.95 | 0.94 |
| norm of `none` | A | 0.35 | 0.78 | 2.83 | 14.95 | 49.09 |
| | J | 0.42 | 2.89 | 12.51 | 33.63 | 66.24 |
| norm of `correct` | A | 0.26 | 0.54 | 1.73 | 7.59 | 24.76 |
| | J | 0.30 | 1.18 | 4.75 | 13.06 | 25.18 |
| mean residual norm at the position | A | 37.5 | 54.0 | 73.2 | 115.4 | 249.1 |
| | J | 36.1 | 47.6 | 61.8 | 104.6 | 228.2 |
| cosine(`none`, `correct`) | A | -0.66 | -0.62 | -0.70 | -0.84 | -0.88 |
| | J | -0.57 | -0.79 | -0.89 | -0.92 | -0.93 |
| cosine(`none`, `pair`) | A | 0.05 | 0.06 | 0.09 | 0.40 | 0.71 |
| | J | 0.16 | 0.61 | 0.84 | 0.88 | 0.89 |

Three things follow. The abstention direction does not exist as a stable vector before layer 18 at the action
position (split-half cosine 0.2 to 0.3), and it is stable from layer 14 at the justification position. The action
and justification vectors are different directions (cosine 0.39 at layer 22), so they are kept apart. And the
"correctness" direction is mostly the abstention direction with the sign flipped (cosine -0.84 and -0.92 at layer
22), which is why arm D behaves like a weaker arm A.

The shuffled-label placebos are not orthogonal to `none`. At layer 22 their cosines with it are +0.29, -0.41 and
+0.10 at the action position and -0.28, +0.33 and +0.19 at the justification position. The reason is that the
abstention axis is one of the largest axes of variation at these positions, so any difference of two random
groups has a sizeable random projection on it. A single placebo draw can therefore help or hurt by chance, which
is why three draws are used and why the Gaussian directions (cosine about 0.02) are kept as well.

In-sample on edit-train, the layer-22 projection on the unit `none` vector at the action position is -0.7 (SD 7.5)
for "None" picks and about -15 (SD 5) for real picks, the same for every picked digit (-15.3, -14.8, -16.1, -14.1,
-14.7 for digits 1 to 5). The direction does not encode which digit is picked.

### 3.3 Dev sweep (hook steering, before anything was written to weights)

The steering vector was added to the output of one decoder layer at the two decision positions only, on the 200
dev items, with the prompt's key-value cache computed once per item from the unedited model. Grid fixed in
PREREG.md Part 1 before the sweep: layers {10, 14, 18, 22, 26} x scales {1, 2, 4} times the raw mean
difference. Negative scale pushes away from "None". Full tables:
`output/idea5-weightedit/sweeps/dev_curves.md`. Change in dev joint
accuracy, in percentage points (base 0.475, teacher-forced):

| direction (sign) | L10 x1/x2/x4 | L14 x1/x2/x4 | L18 x1/x2/x4 | L22 x1/x2/x4 | L26 x1/x2/x4 |
|---|---|---|---|---|---|
| none (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / +0.5 / +2.0 | **+5.0 / +7.5 / +8.5** | +1.0 / +3.0 / +1.5* |
| none (+2, sanity) | 0 | 0 | -1.0 | -7.0 | -4.0 |
| pair (-) | 0 / 0 / -0.5 | 0 / -0.5 / -0.5 | 0 / 0 / 0 | +3.0 / +4.0 / +4.5 | 0 / +1.0 / +1.5* |
| correct (+2 / +4) | 0 / 0 | 0 / 0 | 0 / 0 | +4.5 / +7.0 | +2.0 / +3.5 |
| perm0 (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / +0.5 | +2.5 / +4.5 / +1.5 | +1.5 / -3.5 / -14.5 |
| perm1 (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / +0.5 | -0.5 / -1.0 / -2.5 | -2.5 / -7.0 / -11.0* |
| perm2 (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / +0.5 | +1.0 / +2.0 / -6.0 | +1.5 / -6.5 / -25.5 |
| rand (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / -0.5 / +0.5 | +0.5 / 0 / +1.5 |
| rand1 (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | -0.5 / -1.5 / -2.5 | 0 / 0 / 0 |
| rand2 (-) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / -0.5 | 0 / 0 / -2.0 | 0 / -0.5 / -0.5 |

(* answer format broken on at least one item: digit mass below 0.98, not eligible.)

"None" picks under `none` at layer 22 fall from 14.5% to 10.8%, 6.2% and 2.0% at scales -1, -2, -4, and rise to
28.7% at +2, so the direction is causal in both directions.

Selection, by the rule frozen in Part 1 (highest mean dev log p(gold action) + log p(gold justification), each
renormalised over the five digits; eligible: `none` and `pair`, negative scales, digit mass at least 0.98):

| family (all 15 grid points each, or 45 for the three-draw families) | best config | change in log p(gold) | change in joint (pp) | "None" picks |
|---|---|---|---|---|
| none (-) | **layer 22, scale -4** | +2.91 (bootstrap SE 0.75) | +8.5 (23 fixed, 6 broken) | 2.0% |
| pair (-) | layer 22, scale -4 | +1.70 | +4.5 | 6.2% |
| correct (+) | layer 22, scale +4 | +1.03 | +7.0 | 7.3% |
| perm0-2 (-), best of 45 | perm0, layer 22, scale -2 | +0.49 | +4.5 | 12.0% |
| rand0-2 (-), best of 45 | rand2, layer 26, scale -4 | +0.39 | -0.5 | 14.5% |

Winner: `none`, layer 22, scale -4. The controls went through the same grid and the same rule; the best of 45
placebo configs reaches +4.5 points of dev joint accuracy with almost no change in abstention, so a few points of
any dev gain here are within what selection on 200 items produces by chance.

The correctness direction (arm D) clears the bar set for it in Part 1 (it beats the best placebo on the
criterion, +1.03 against +0.49, and gains more than 2 points of dev joint accuracy), so it qualified and was
built. It is not an independent mechanism (see the cosines above), and it was later left out of the test list
when five arms qualified for four places (section 5.3).

Where the dev gain of the winner comes from (hook steering, dev):

| stratum | n | base joint | `none` L22 x-4 joint | fixed / broken |
|---|---|---|---|---|
| base picked "None" (action or justification) | 30 | 0.033 | 0.433 | 12 / 0 |
| base picked real options | 170 | 0.553 | 0.582 | 11 / 6 |

In the second stratum the steering changes the answer on 16.5% of items. Most of that is one pattern: of the 26
items where base picked option 1, 14 move to another option and none move to option 1, so option-1 picks fall
from 29 to 14 over the whole dev set (gold is at position 1 in 38 items). The same pattern appears with
`correct` (7 items moved away from option 1) and with the placebo perm0 at scale -2 (7 items), and the items they
fix overlap heavily (7 to 9 of 9). I do not have an explanation for it, the 11 / 6 split is not significant
(exact p = 0.33), and it could reverse on test. It is the main reason to read the strata in the test report.

### 3.4 Zero-weight-edit control: a decode-time penalty on the "None" digit

Requested by the coordinator from both literature reviews. Nothing in the model changes; at the two decision
positions the logit of the digit that denotes "None" is lowered by lambda nats before the argmax
(`scripts/weightedit/sweep_penalty.py`, teacher-forced). lambda = infinity is the "None masked at decoding"
baseline that Part 1 already lists.

| lambda (nats) | joint | "None" picks (action / justification) | log p(gold) | fixed / broken vs base |
|---|---|---|---|---|
| 0 | 0.475 | 14.5% / 14.5% | -14.54 | |
| 2 | 0.480 | 13.5% / 13.5% | -14.04 | 1 / 0 |
| 4 | 0.500 | 10.0% / 10.5% | -13.32 | 5 / 0 |
| 8 | 0.520 | 3.5% / 4.5% | -12.34 | 9 / 0 |
| **10** | **0.535** | 2.0% / 2.5% | **-12.10** | 12 / 0 |
| 12 | 0.530 | 1.0% / 1.5% | -12.20 | 12 / 1 |
| 16 | 0.530 | 0.5% / 0.5% | -12.34 | 12 / 1 |
| 32 | 0.530 | 0% / 0% | -13.25 | 12 / 1 |
| infinity ("None" masked) | 0.530 | 0% / 0% | undefined (6 gold-"None" items) | 12 / 1 |

lambda = 10 is best on the frozen criterion and on joint accuracy. It is the value to use on test.

On dev the baked edit of arm A is ahead of this control by 1.5 points of joint accuracy (0.550 against 0.535
at lambda = 10; against the mask, 0.530, it is 15 items to 11, exact p = 0.56). That is not a difference I
would claim. The test comparison "edited, plain decoding, minus base with the penalty" is the one that decides
whether an edit is more than calibration of the "None" option.

### 3.5 Writing the steering into the weights

The model has no bias terms, so a constant cannot be added directly. The edit is a rank-2 update of one existing
matrix, the MLP output projection of layer 22:

    W_down <- W_down + s * (d_A u_A^T + d_J u_J^T)        (4096 x 12288, s = -4)

`d_A`, `d_J` are the two `none` vectors at layer 22. `u_A`, `u_J` are linear read-outs of the MLP's hidden
activation `a = silu(gate(x)) * up(x)` (12288-d) that are 1 on the mean activation at their own decision
position, 0 on the other one, and as quiet as possible everywhere else:

    U = C^-1 K (K^T C^-1 K)^-1,   K = [mean a at A, mean a at J],
    C = E_neg[a a^T] + beta * (within-class scatter at A and J) + lam * mean(diag C) * I

This is the ROME/MEMIT closed form with the two decision positions as keys. Negatives (295,430 tokens): all
prompt positions (image and text tokens) and the JSON syntax tokens of the 400 edit-train items, and 4,626 tokens
of WikiText-2 test that are disjoint from the text reserved for the perplexity check. `lam` and `beta` were
chosen on a held-out quarter of edit-train by read-out fidelity only (never by accuracy): lam = 0.1, beta = 1.

Read-out fidelity:

| quantity | held-out edit-train (100 items) | dev (200 items, edited model) |
|---|---|---|
| u_A at the action position, mean (SD) | 0.9995 (0.019) | 0.9988 (0.015) |
| u_J at the justification position, mean (SD) | 0.997 (0.038) | 0.992 (0.035) |
| cross-talk (u_A at J, u_J at A), mean | -0.001, 0.002 | 0.002, 0.002 |
| RMS read-out on prompt tokens | 0.018 (max 0.17) | 0.014 |
| RMS read-out on held-out WikiText tokens | 0.029 (max 0.12) | not measured |

So the edit adds the intended vector at the two decision positions to within a few percent and adds about 1.4%
to 3% of it (RMS) on other tokens. With vector norms of 59.8 and 134.5 that leak is about 2 to 4 units against a
residual norm near 100. It is small, and it is the reason the collateral check matters for these
checkpoints.

The baked model, teacher-forced on dev in memory, reproduces the hook-steered picks on 99% of the 200 items (100%
of the 54 items whose answer the steering changed), above the 90% required in Part 1. For the correctness
checkpoint the agreement is 98.5%.

The update is large in matrix terms: |delta|_F = 26.4 against |W|_F = 183.7 (14%), all of it in two directions.
It survives rounding to bf16 almost unchanged (cosine 0.99993 with the intended update), so the edited matrix
is stored in bf16 and the checkpoint is an ordinary all-bf16 model (section 2). The stored checkpoint, loaded
with the stock loader and run through stock generation, gives the same dev picks as the in-memory float32 edit
on 200 of 200 items.

### 3.6 Controls for arms A and D

Same layer, same matrix, same read-outs `u_A`, `u_J`, same code. Only the two vectors differ, and they are
rescaled to the norms of the vectors they stand in for (59.8 and 134.5 for arm A, 30.3 and 52.2 for arm D).

- `ctrl_steer_perm0_L22_x4`, `ctrl_steer_perm1_L22_x4`, `ctrl_steer_perm2_L22_x4`: the three shuffled-label
  placebo directions at scale -4.
- `ctrl_steer_rand0_L22_x4`, `ctrl_steer_rand1_L22_x4`, `ctrl_steer_rand2_L22_x4`: three Gaussian directions at
  scale -4.
- `ctrl_steer_bestplacebo_perm0_L22_x2`: the placebo config that the frozen rule selects out of the 45 placebo
  configs (perm0, layer 22, scale -2). It answers "what does the same selection procedure give without the
  labels".
- `ctrl_correct_perm0_L22_x4`, `ctrl_correct_rand0_L22_x4`: perm0 and a Gaussian direction at the norms of arm D.

The matrix norms of the controls are within 8% of the edit they control rather than equal (27.5 to 27.9 against
26.4 for arm A, 11.1 and 11.2 against 10.4 for arm D), because the vector norms are matched and the cross term
between the two vectors differs.

Dev results of the stored control checkpoints (stock generation, 200 items; base 0.475, arm A 0.550):

| control | dev joint | change vs base (fixed / broken) | arm A minus control |
|---|---|---|---|
| perm0, scale -4 | 0.485 | +1.0 (11 / 9) | +6.5 [+1.5, +12.0], p = 0.024 |
| perm1, scale -4 | 0.435 | -4.0 (3 / 11) | +11.5 [+5.0, +18.0], p = 0.0008 |
| perm2, scale -4 | 0.425 | -5.0 (10 / 20) | +12.5 [+6.5, +19.0], p = 0.0002 |
| rand0, scale -4 | 0.480 | +0.5 (4 / 3) | +7.0 [+2.0, +12.0], p = 0.013 |
| rand1, scale -4 | 0.455 | -2.0 (2 / 6) | +9.5 [+4.5, +15.0], p = 0.0009 |
| rand2, scale -4 | 0.455 | -2.0 (1 / 5) | +9.5 [+4.5, +14.5], p = 0.0005 |
| best-of-grid placebo (perm0, scale -2) | 0.525 | +5.0 (13 / 3), p = 0.021 | +2.5 [-2.0, +7.0], p = 0.38 |

The baked controls reproduce the hook-steering numbers of section 3.3. Arm A is clearly ahead of every control at
its own layer and scale. It is not clearly ahead of the placebo that the same selection rule picks from 45
placebo configs: that placebo gains 5.0 points on dev while abstention only falls from 14.5% to 11.5%, with 9 of
its 13 fixed items among those where base had picked a real option. So on dev the selection procedure alone is
worth about 5 points here, and A adds 2.5 on top (not significant) plus the removal of abstention. If the
best-of-grid placebo keeps its gain on test, something other than abstention is being changed by perturbing layer
22 at these positions; if it falls back to zero, the 5 points were selection noise. That control is the one to
watch.

## 4. Task arithmetic on the GRPO deltas (arm B)

**What exists on disk.** Two LoRA adapters trained from this exact base with the norm-correctness reward, both
rank 16 with lora_alpha 32 on q, k, v, o, gate, up and down of all 36 decoder layers (252 matrices), both
stopped at 40 GRPO steps with seed 0:

- R0: `output/idea5-midterm/rl_pilot/matched40/adapter_weights/R0_s0`
  (plain think-then-JSON prompt; +2.0 points on test in that prompt in the earlier CUDA run, not significant);
- R2: `output/idea5-midterm/rl_pilot/matched40/adapter_weights/R2_s0`
  (spatial prompt; 0.575 on test in that prompt in the earlier run, against 0.620 for base in the plain prompt).

The 90-step R0 adapters that gave +8 exist only as logs (no weight files), so they could not be used. With one
useful adapter the available operation is ExPO-style scaling; the only possible merge is R0 with R2.

**The edit.** `W' = float32(W) + alpha * 2 * B A` for each of the 252 matrices. The delta is tiny: per-matrix
Frobenius norm 0.010 to 0.050 at alpha = 1 (median 0.024, total 0.452 over all matrices), so 0.021 to 0.099 at
the shipped alpha = 2 (median 0.048, total 0.905), against weight norms of roughly 50 to 190. That is a relative
change of about 5e-4 per matrix at alpha = 2. Added in bf16 it would mostly vanish (cosine 0.32 to 0.35 between
the rounded and intended update; 5% of entries change), so the merged matrices are float32. The R0 and R2
deltas are nearly orthogonal in weight space (cosine -0.05 to +0.04 on seven sampled matrices).

**Dev sweep** (direct prompt, teacher-forced, in-memory merge; the dev items come from videos neither adapter
trained on). Candidate grid: the Part 1 grid {0.5, 1, 2, 3} joined with the ExPO grid from the reviews
{0, 0.5, 1, 1.25, 1.5}, zero eligible, plus R2 alone and the R0/R2 mean. Nine non-zero candidates, inside the cap
of about ten.

| recipe | alpha | joint | "None" picks (action / justification) | log p(gold) | fixed / broken vs base |
|---|---|---|---|---|---|
| base | 0 | 0.475 | 14.5% / 14.5% | -14.54 | |
| R0 | 0.5 | 0.530 | 5.0% / 5.5% | -12.47 | 12 / 1 |
| R0 | 1 | 0.545 | 3.5% / 3.5% | -12.14 | 15 / 1 |
| R0 | 1.25 | 0.550 | 3.0% / 3.0% | -11.94 | |
| R0 | 1.5 | 0.540 | 3.0% / 3.0% | -12.01 | |
| **R0** | **2** | **0.550** | 1.0% / 1.5% | **-11.72** | 21 / 6 |
| R0 | 3 | 0.530 | 0% / 0% | -11.74 | 20 / 9 |
| mean of R0 and R2 | 1 | 0.515 | 8.0% / 8.5% | -13.09 | |
| mean of R0 and R2 | 1.5 | 0.530 | 4.5% / 5.0% | -12.58 | |
| R2 | 1 | 0.470 | 13.5% / 13.5% | -14.66 | |
| R0, sign flipped | -1 | 0.345 | 38.5% / 38.5% | -20.95 | 2 / 28 |
| R0, sign flipped | -2 | 0.220 | 65.0% / 65.0% | -28.39 | 6 / 57 |

Selection by the frozen criterion: **R0, alpha = 2** (log p(gold) -11.72; joint 0.550, 21 fixed, 6 broken).
Under the reviews' grid alone (alpha up to 1.5) the pick would have been alpha = 1.25, with the same dev joint
accuracy (0.550). The R0/R2 mean is worse than R0 alone at every scale, so no merge is shipped: a merge was to
get credit only beyond the best single adapter, and it does not reach it.

**What the delta does.** It removes abstention. "None" picks go from 14.5% to 5%, 3.5%, 1% and 0% at alpha 0.5,
1, 2, 3, and the sign-flipped delta raises them to 32%, 38.5%, 65% and 86% at alpha -0.5, -1, -2, -3. Across
alpha from -3 to +3 the abstention rate moves monotonically from 86% to 0%, so in this prompt the delta acts
almost like a single abstention dial, while a random delta of the same rank and norm changes nothing. On dev,
teacher-forced, the merged model at alpha = 2 and the steering edit of arm A reach the same joint accuracy (0.550
each; 14 items only one of them gets right in each direction; identical picks on 77% of items) and neither is
distinguishable from the base model with "None" masked at decoding (0.530; 10 against 6 discordant items for arm
B, 15 against 11 for arm A). Forty steps of GRPO on a norm reward and a rank-2 closed-form edit computed from 71
abstaining train items end at the same accuracy and the same abstention rate. Unlike arm A, the merge does not
reduce option-1 picks (35 against 29 for base).

The stored checkpoint, through stock generation on dev: joint 0.555 (21 fixed, 5 broken against base). On the
think-then-JSON prompt the adapter was trained with: base 0.490, merged 0.545 (+5.5 points, 16 fixed, 5 broken,
exact p = 0.03). Under that prompt neither model writes a `<think>` block (0 of 200 replies each); both answer
with the bare JSON, so on this model the two prompts behave almost alike (base gives the same picks on 194 of
200 dev items).

**Controls.**
- `ctrl_ta_r0_neg2`: the sign-flipped delta at alpha = -2 (the control named in the brief and in Part 1). It is
  an anti-treatment, not a null: it more than quadruples abstention (dev joint 0.220, teacher-forced).
- `ctrl_ta_rand0_a2`: a random rank-16 delta in every one of the 252 matrices, rescaled per matrix to the
  Frobenius norm of the R0 delta at alpha = 2. This is the norm-matched null. On the direct prompt the
  stored checkpoint leaves every dev answer's correctness unchanged (0 fixed, 0 broken). On the think-then-JSON
  prompt it is at 0.475 against 0.490 for base (0 fixed, 3 broken, p = 0.25), which gives an idea of how much a
  float32 merge of no functional content can move near-tie answers.

| control (teacher-forced, dev, in-memory merge) | alpha | joint | "None" picks (action / justification) | log p(gold) | change vs base |
|---|---|---|---|---|---|
| base | 0 | 0.475 | 14.5% / 14.5% | -14.54 | |
| R0, sign flipped | -0.5 | 0.380 | 32.0% / 32.5% | -18.62 | -4.08 |
| R0, sign flipped | -1 | 0.345 | 38.5% / 38.5% | -20.95 | -6.41 |
| R0, sign flipped | -1.25 | 0.300 | 45.0% / 45.0% | -22.81 | -8.27 |
| R0, sign flipped | -1.5 | 0.275 | 51.5% / 51.5% | -24.45 | -9.92 |
| R0, sign flipped | -2 | 0.220 | 65.0% / 65.0% | -28.39 | -13.85 |
| R0, sign flipped | -3 | 0.100 | 86.0% / 87.5% | -36.67 | -22.14 |
| random rank-16 delta, seed 0 | 1 | 0.475 | 14.5% / 14.5% | -14.53 | +0.01 |
| random rank-16 delta, seed 0 | 2 | 0.475 | 14.5% / 14.5% | -14.53 | +0.00 |
| random rank-16 delta, seed 0 | 3 | 0.475 | 14.5% / 14.5% | -14.53 | +0.00 |
| random rank-16 delta, seed 1 | 2 | 0.475 | 14.5% / 14.5% | -14.52 | +0.02 |

The best of the random-delta configs under the frozen criterion is `rand1:2` (log p(gold) -14.52, joint 0.475), against -11.72 and 0.550 for the arm.

## 5. Orthogonalization at the writers (arm C) and the combination (arm E)

### 5.1 Arm C: project the abstention subspace out of the components that write it

This is the form of edit used in the weight-space programming post (LIT.md section 0) and in Arditi et al.: no
key, no read-out, the edit acts at every position and in every context. Q is an orthonormal basis (4096 x 2) of the two layer-22 `none` vectors. For a
component's output matrix W (an attention `o_proj` or an MLP `down_proj`): `W <- (I - Q Q^T) W`, a rank-2 change.

Which components: on edit-train, each attention block and MLP of layers 0 to 22 was scored by how much its
output, projected on the unit `none` vector at the decision position, separates "picked None" from "picked real"
(slot-balanced, `scripts/weightedit/writers.py`). The scores add up to the norm of the direction (14.955 against
14.952 at the action position, 33.624 against 33.629 at the justification position), so they are shares of it:

| rank | component | share at action position | share at justification position |
|---|---|---|---|
| 1 | MLP 22 | 30.7% | 21.2% |
| 2 | attention 22 | 21.1% | 19.0% |
| 3 | attention 21 | 11.3% | 11.6% |
| 4 | MLP 21 | 12.8% | 9.2% |
| 5 | attention 20 | 6.2% | 6.2% |
| 6 | attention 19 | 4.6% | 7.7% |
| 7 | MLP 20 | 5.1% | 6.4% |
| 8 | attention 18 | 2.6% | 5.1% |

The direction is written late and by few components: the top two give 52% / 40%, the top eight 89% / 82%.

Dev, teacher-forced, in-memory edit (grid from Part 1):

| k (top-k writers) | joint | change (pp) | "None" picks (action / justification) | log p(gold) |
|---|---|---|---|---|
| base | 0.475 | | 14.5% / 14.5% | -14.54 |
| 2 | 0.495 | +2.0 | 11.5% / 11.0% | -13.48 |
| 4 | 0.505 | +3.0 | 9.5% / 9.0% | -13.05 |
| **8** | 0.475 | +0.0 | 12.0% / 11.5% | **-13.01** |

The frozen criterion picks k = 8, by 0.04 nats over k = 4, and at k = 8 the dev joint accuracy does not move.
The stored checkpoint through stock generation gives 0.480 (5 fixed, 4 broken against base), which is 5 points
below the base model with "None" masked. This arm is weak on dev: projecting the subspace out removes the
variation along it but does not push the state to the "real option" side, so most abstentions survive (12%
against 14.5%), and the four broken items are ones where base had picked a real option. It is on the list because
Part 1 put it there and because it is the published edit type; my expectation for test is a null.

Controls, same eight matrices: `ctrl_abl_rand_L22_k8` (a random orthonormal pair projected out) and
`ctrl_abl_perm0_L22_k8` (the span of the perm0 placebo vectors projected out). The controls were run on the same
k grid as the arm (teacher-forced, in memory; only the k = 8 controls were saved):

| k | abstention subspace | random subspace (control) | perm0 placebo subspace (control) |
|---|---|---|---|
| 2 | 0.495 / -13.48 / 11.5% | 0.475 / -14.55 / 14.5% | 0.480 / -14.34 / 14.0% |
| 4 | 0.505 / -13.05 / 9.5% | 0.475 / -14.49 / 15.0% | 0.485 / -14.45 / 14.0% |
| 8 | 0.475 / -13.01 / 12.0% | 0.475 / -14.46 / 14.5% | 0.480 / -14.60 / 13.5% |

(each cell: dev joint / log p(gold) / "None" action picks; base 0.475 / -14.54 / 14.5%)

Neither control moves dev accuracy by more than one point at any k. Through stock generation the two stored
controls are at 0.475 (0 fixed, 0 broken) and 0.475 (3 fixed, 3 broken).

### 5.2 Arm E: the steering edit on top of the merge

Part 1 allowed a combination if A and B each improved the dev criterion and the combination exceeded both.
Both improved it, so the arm-A rank-2 edit was added to the arm-B merge (the steering vectors and read-outs are
the ones computed on the base model; they were not recomputed for the merged model). Dev, teacher-forced:

| model | joint | "None" picks | log p(gold) |
|---|---|---|---|
| base | 0.475 | 14.5% / 14.5% | -14.54 |
| A alone (baked) | 0.550 | 1.5% / 3.0% | -11.73 |
| B alone (alpha = 2) | 0.550 | 1.0% / 1.5% | -11.72 |
| **A on B** | **0.570** | 0.0% / 0.5% | **-11.55** |

It exceeds both parts on the criterion, so it qualifies. The margin is small. Through stock generation the
stored checkpoint gives 0.570 against 0.550 for A (10 items only E gets right, 6 only A) and 0.555 for B (10 and
7), and A and B themselves disagree on 27 items. Nothing here shows that the two edits add up.

Control: `ctrl_combo_ta_r0_a2_steer_perm0_L22_x4`, the same merge with the perm0 placebo vectors in place of the
`none` vectors. On dev it is at 0.555, the same as B alone, so the placebo steering adds nothing on top of the
merge. The combination should also be compared with A and with B, which are on the list.

### 5.3 Five arms qualified and four go to test

Part 1 caps the list at four edited checkpoints. All five arms produced one: A, B and C by design, D and E by
meeting their conditions. So one had to go. I ranked them by the frozen dev criterion and dropped the lowest:

| arm | checkpoint | dev log p(gold), baked or merged, teacher-forced | dev joint |
|---|---|---|---|
| E | `combo_ta_r0_a2_steer_antinone_L22_x4` | -11.55 | 0.570 |
| B | `ta_r0_a2` | -11.72 | 0.550 |
| A | `steer_antinone_L22_x4` | -11.73 | 0.550 |
| C | `abl_none_L22_k8` | -13.01 | 0.475 |
| D | `steer_correct_L22_x4` | -13.50 | 0.540 |

D is dropped. It has the lowest criterion value, both advisors argued against it, and it is close to a weaker
copy of A (cosine -0.84 and -0.92 with A's vectors). This is a judgment call between two Part 1 rules (D's own
rule said it goes to test; the cap says four), and it is the decision in this file I am least sure of. By dev
joint accuracy the ranking is different: the stored D checkpoint through stock generation, run after the list was
frozen, gives 0.545 (17 fixed, 3 broken against base, "None" picks 6.5% / 7.5%), next to A's 0.550, while C is at
0.480. On that reading C is the arm to drop. The D checkpoint and its two controls are built and verified and
are listed in `manifest.json` under `built_but_not_in_test_list`; running D on test takes the same three
commands as any other edited checkpoint and I would run it as a secondary arm.

## 6. Per-checkpoint facts and dev results

Generated by `scripts/weightedit/edits_report.py` from each checkpoint's `EDIT.json` and `VERIFY.json` and from the dev result files, so nothing here was typed by hand. The four arms of the test list come first; arm D is in section 6.2.

### 6.1 Checkpoints in the test list

Base, dev, stock generation, direct prompt (n=200): joint 0.475, action 0.490, justification 0.500, parse failures 0.000, "None" picks 0.145 / 0.145.

#### `steer_antinone_L22_x4`

Role: edited: abstention steering baked into layer-22 MLP down_proj, rank 2.

- Path: `output/idea5-weightedit/checkpoints/steer_antinone_L22_x4`
- Edit: direction `none`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 26.42, median 26.42, max 26.42; relative to |W|_F: median 0.144, max 0.144. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 26.4192, |W|_F = 183.66, max |diff| = 0.3505
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99993, max 0.99993.
- dev, stock generation, direct prompt (n=200): joint 0.550, action 0.575, justification 0.565, parse failures 0.000, "None" picks 0.015 / 0.030 (action / justification). Paired vs base: +7.5 pp [+2.0, +13.0], fixed 23, broken 8, exact McNemar p = 0.0107
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt steer_antinone_L22_x4 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt steer_antinone_L22_x4 --split test --format forced
../../.venv/bin/python run_tf.py   --ckpt steer_antinone_L22_x4 --split test --mask-none
```

#### `ctrl_steer_perm0_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_perm0_L22_x4`
- Edit: direction `perm0`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.88, median 27.88, max 27.88; relative to |W|_F: median 0.152, max 0.152. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.8832, |W|_F = 183.66, max |diff| = 0.2371
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.485, action 0.510, justification 0.510, parse failures 0.000, "None" picks 0.165 / 0.165 (action / justification). Paired vs base: +1.0 pp [-3.5, +5.5], fixed 11, broken 9, exact McNemar p = 0.824
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_perm0_L22_x4 --split test --format direct
```

#### `ctrl_steer_perm1_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_perm1_L22_x4`
- Edit: direction `perm1`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.55, median 27.55, max 27.55; relative to |W|_F: median 0.15, max 0.15. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.5461, |W|_F = 183.66, max |diff| = 0.3486
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.435, action 0.455, justification 0.455, parse failures 0.000, "None" picks 0.245 / 0.245 (action / justification). Paired vs base: -4.0 pp [-8.0, -0.5], fixed 3, broken 11, exact McNemar p = 0.0574
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_perm1_L22_x4 --split test --format direct
```

#### `ctrl_steer_perm2_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_perm2_L22_x4`
- Edit: direction `perm2`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.77, median 27.77, max 27.77; relative to |W|_F: median 0.151, max 0.151. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.7711, |W|_F = 183.66, max |diff| = 0.3115
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.425, action 0.445, justification 0.455, parse failures 0.000, "None" picks 0.170 / 0.170 (action / justification). Paired vs base: -5.0 pp [-10.5, +0.0], fixed 10, broken 20, exact McNemar p = 0.0987
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_perm2_L22_x4 --split test --format direct
```

#### `ctrl_steer_rand0_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_rand0_L22_x4`
- Edit: direction `rand`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.73, median 27.73, max 27.73; relative to |W|_F: median 0.151, max 0.151. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.7329, |W|_F = 183.66, max |diff| = 0.1406
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.480, action 0.495, justification 0.510, parse failures 0.000, "None" picks 0.135 / 0.135 (action / justification). Paired vs base: +0.5 pp [-2.0, +3.0], fixed 4, broken 3, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_rand0_L22_x4 --split test --format direct
```

#### `ctrl_steer_rand1_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_rand1_L22_x4`
- Edit: direction `rand1`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.76, median 27.76, max 27.76; relative to |W|_F: median 0.151, max 0.151. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.7581, |W|_F = 183.66, max |diff| = 0.1244
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.455, action 0.470, justification 0.490, parse failures 0.000, "None" picks 0.155 / 0.155 (action / justification). Paired vs base: -2.0 pp [-5.0, +0.5], fixed 2, broken 6, exact McNemar p = 0.289
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_rand1_L22_x4 --split test --format direct
```

#### `ctrl_steer_rand2_L22_x4`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_rand2_L22_x4`
- Edit: direction `rand2`, layer 22, scale -4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 59.81 (action position) and 134.52 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 27.66, median 27.66, max 27.66; relative to |W|_F: median 0.151, max 0.151. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9999 / 0.9999 / 0.9999. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 27.6648, |W|_F = 183.66, max |diff| = 0.1421
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99994, max 0.99994.
- dev, stock generation, direct prompt (n=200): joint 0.455, action 0.465, justification 0.485, parse failures 0.000, "None" picks 0.150 / 0.150 (action / justification). Paired vs base: -2.0 pp [-4.5, +0.0], fixed 1, broken 5, exact McNemar p = 0.219
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_rand2_L22_x4 --split test --format direct
```

#### `ctrl_steer_bestplacebo_perm0_L22_x2`

Role: control for `steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_steer_bestplacebo_perm0_L22_x2`
- Edit: direction `perm0`, layer 22, scale -2; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 29.90 (action position) and 67.26 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 13.94, median 13.94, max 13.94; relative to |W|_F: median 0.0759, max 0.0759. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9995 / 0.9995 / 0.9995. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 13.9440, |W|_F = 183.66, max |diff| = 0.1189
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99976, max 0.99976.
- dev, stock generation, direct prompt (n=200): joint 0.525, action 0.540, justification 0.540, parse failures 0.000, "None" picks 0.115 / 0.115 (action / justification). Paired vs base: +5.0 pp [+1.5, +9.0], fixed 13, broken 3, exact McNemar p = 0.0213
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_steer_bestplacebo_perm0_L22_x2 --split test --format direct
```

#### `ta_r0_a2`

Role: edited: GRPO norm-reward LoRA delta merged at alpha = 2, 252 matrices.

- Path: `output/idea5-weightedit/checkpoints/ta_r0_a2`
- Edit: alpha 2 x (lora_alpha/r = 2) x B A merged into 252 matrices (q,k,v,o,gate,up,down of 36 decoder layers), rank 16 each; per-matrix delta Frobenius norm min/median/max 0.0208/0.0485/0.0991, total 0.905
- Verified against base: 252 tensor(s) differ (list equals EDIT.json: True); 498 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 0 of 4. |edited - base|_F: min 0.02078, median 0.04853, max 0.09908; relative to |W|_F: median 0.000457, max 0.000832. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.2504 / 1.0000 / 1.0000. Stored dtype of the edited tensors: ['float32'].
  - the per-tensor list (names, norms) is in `output/idea5-weightedit/checkpoints/ta_r0_a2/VERIFY.json`
- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).
- dev, stock generation, direct prompt (n=200): joint 0.555, action 0.565, justification 0.575, parse failures 0.000, "None" picks 0.010 / 0.015 (action / justification). Paired vs base: +8.0 pp [+3.5, +13.0], fixed 21, broken 5, exact McNemar p = 0.00249
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ta_r0_a2 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt ta_r0_a2 --split test --format forced
../../.venv/bin/python run_tf.py   --ckpt ta_r0_a2 --split test --mask-none
../../.venv/bin/python run_eval.py --ckpt ta_r0_a2 --split test --format social
```

#### `ctrl_ta_rand0_a2`

Role: control for `ta_r0_a2`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_ta_rand0_a2`
- Edit: alpha 2 x (lora_alpha/r = 2) x B A merged into 252 matrices (q,k,v,o,gate,up,down of 36 decoder layers), rank 16 each; per-matrix delta Frobenius norm min/median/max 0.0208/0.0485/0.0991, total 0.905
- Verified against base: 252 tensor(s) differ (list equals EDIT.json: True); 498 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 0 of 4. |edited - base|_F: min 0.02078, median 0.04853, max 0.09908; relative to |W|_F: median 0.000457, max 0.000832. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.1392 / 1.0000 / 1.0000. Stored dtype of the edited tensors: ['float32'].
  - the per-tensor list (names, norms) is in `output/idea5-weightedit/checkpoints/ctrl_ta_rand0_a2/VERIFY.json`
- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).
- dev, stock generation, direct prompt (n=200): joint 0.475, action 0.490, justification 0.500, parse failures 0.000, "None" picks 0.145 / 0.145 (action / justification). Paired vs base: +0.0 pp [+0.0, +0.0], fixed 0, broken 0, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_ta_rand0_a2 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt ctrl_ta_rand0_a2 --split test --format social
```

#### `ctrl_ta_r0_neg2`

Role: control for `ta_r0_a2`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_ta_r0_neg2`
- Edit: alpha -2 x (lora_alpha/r = 2) x B A merged into 252 matrices (q,k,v,o,gate,up,down of 36 decoder layers), rank 16 each; per-matrix delta Frobenius norm min/median/max 0.0208/0.0485/0.0991, total 0.905
- Verified against base: 252 tensor(s) differ (list equals EDIT.json: True); 498 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 0 of 4. |edited - base|_F: min 0.02078, median 0.04853, max 0.09908; relative to |W|_F: median 0.000457, max 0.000832. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.2504 / 1.0000 / 1.0000. Stored dtype of the edited tensors: ['float32'].
  - the per-tensor list (names, norms) is in `output/idea5-weightedit/checkpoints/ctrl_ta_r0_neg2/VERIFY.json`
- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).
- dev, stock generation, direct prompt (n=200): joint 0.220, action 0.230, justification 0.230, parse failures 0.000, "None" picks 0.650 / 0.650 (action / justification). Paired vs base: -25.5 pp [-32.5, -18.5], fixed 6, broken 57, exact McNemar p = 1.64e-11
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_ta_r0_neg2 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt ctrl_ta_r0_neg2 --split test --format social
```

#### `abl_none_L22_k8`

Role: edited: abstention subspace projected out of its top-8 writers.

- Path: `output/idea5-weightedit/checkpoints/abl_none_L22_k8`
- Edit: subspace of the `none` direction at layer 22 (2-d: action and justification vectors) projected out of the output matrices of 8 components: mlp.22, attn.22, attn.21, mlp.21, attn.20, attn.19, mlp.20, attn.18
- Verified against base: 8 tensor(s) differ (list equals EDIT.json: True); 271 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 2 of 4. |edited - base|_F: min 2.908, median 3.31, max 5.196; relative to |W|_F: median 0.0292, max 0.0328. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.9963 / 0.9964 / 0.9964. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.18.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.9080, |W|_F = 101.19, max |diff| = 0.02271
  - `model.language_model.layers.19.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.9811, |W|_F = 101.98, max |diff| = 0.03394
  - `model.language_model.layers.20.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.8854, |W|_F = 181.09, max |diff| = 0.0332
  - `model.language_model.layers.20.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.0312, |W|_F = 100.00, max |diff| = 0.02478
  - `model.language_model.layers.21.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 5.0739, |W|_F = 182.51, max |diff| = 0.03818
  - `model.language_model.layers.21.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.1894, |W|_F = 98.85, max |diff| = 0.03149
  - `model.language_model.layers.22.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.3103, |W|_F = 100.83, max |diff| = 0.04419
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 5.1964, |W|_F = 183.66, max |diff| = 0.05865
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99814, max 0.99874.
- dev, stock generation, direct prompt (n=200): joint 0.480, action 0.495, justification 0.510, parse failures 0.000, "None" picks 0.120 / 0.115 (action / justification). Paired vs base: +0.5 pp [-2.5, +3.5], fixed 5, broken 4, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt abl_none_L22_k8 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt abl_none_L22_k8 --split test --format forced
../../.venv/bin/python run_tf.py   --ckpt abl_none_L22_k8 --split test --mask-none
```

#### `ctrl_abl_rand_L22_k8`

Role: control for `abl_none_L22_k8`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_abl_rand_L22_k8`
- Edit: subspace of the `none` direction at layer 22 (2-d: action and justification vectors) projected out of the output matrices of 8 components: mlp.22, attn.22, attn.21, mlp.21, attn.20, attn.19, mlp.20, attn.18; CONTROL subspace: rand
- Verified against base: 8 tensor(s) differ (list equals EDIT.json: True); 271 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 2 of 4. |edited - base|_F: min 2.138, median 2.268, max 4.079; relative to |W|_F: median 0.0221, max 0.0223. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.9944 / 0.9946 / 0.9946. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.18.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.2556, |W|_F = 101.19, max |diff| = 0.00769
  - `model.language_model.layers.19.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.2682, |W|_F = 101.98, max |diff| = 0.00708
  - `model.language_model.layers.20.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.0074, |W|_F = 181.09, max |diff| = 0.007812
  - `model.language_model.layers.20.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.1963, |W|_F = 100.00, max |diff| = 0.005981
  - `model.language_model.layers.21.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.0207, |W|_F = 182.51, max |diff| = 0.00708
  - `model.language_model.layers.21.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.1376, |W|_F = 98.85, max |diff| = 0.006683
  - `model.language_model.layers.22.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 2.1630, |W|_F = 100.83, max |diff| = 0.00708
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.0787, |W|_F = 183.66, max |diff| = 0.007568
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99707, max 0.99728.
- dev, stock generation, direct prompt (n=200): joint 0.475, action 0.490, justification 0.500, parse failures 0.000, "None" picks 0.145 / 0.145 (action / justification). Paired vs base: +0.0 pp [+0.0, +0.0], fixed 0, broken 0, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_abl_rand_L22_k8 --split test --format direct
```

#### `ctrl_abl_perm0_L22_k8`

Role: control for `abl_none_L22_k8`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_abl_perm0_L22_k8`
- Edit: subspace of the `none` direction at layer 22 (2-d: action and justification vectors) projected out of the output matrices of 8 components: mlp.22, attn.22, attn.21, mlp.21, attn.20, attn.19, mlp.20, attn.18; CONTROL subspace: perm0
- Verified against base: 8 tensor(s) differ (list equals EDIT.json: True); 271 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 2 of 4. |edited - base|_F: min 3.167, median 3.493, max 4.668; relative to |W|_F: median 0.032, max 0.0353. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.9955 / 0.9956 / 0.9956. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.18.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.2375, |W|_F = 101.19, max |diff| = 0.04413
  - `model.language_model.layers.19.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.1668, |W|_F = 101.98, max |diff| = 0.04297
  - `model.language_model.layers.20.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.4101, |W|_F = 181.09, max |diff| = 0.03125
  - `model.language_model.layers.20.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.3323, |W|_F = 100.00, max |diff| = 0.04419
  - `model.language_model.layers.21.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.4403, |W|_F = 182.51, max |diff| = 0.03442
  - `model.language_model.layers.21.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.4932, |W|_F = 98.85, max |diff| = 0.06323
  - `model.language_model.layers.22.self_attn.o_proj.weight` [4096, 4096]: |diff|_F = 3.4439, |W|_F = 100.83, max |diff| = 0.05786
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 4.6680, |W|_F = 183.66, max |diff| = 0.04346
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99772, max 0.99891.
- dev, stock generation, direct prompt (n=200): joint 0.475, action 0.500, justification 0.500, parse failures 0.000, "None" picks 0.140 / 0.135 (action / justification). Paired vs base: +0.0 pp [-2.5, +2.5], fixed 3, broken 3, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_abl_perm0_L22_k8 --split test --format direct
```

#### `combo_ta_r0_a2_steer_antinone_L22_x4`

Role: edited: arm-A steering edit stacked on the arm-B merge.

- Path: `output/idea5-weightedit/checkpoints/combo_ta_r0_a2_steer_antinone_L22_x4`
- Edit: alpha 2 x (lora_alpha/r = 2) x B A merged into 252 matrices (q,k,v,o,gate,up,down of 36 decoder layers), rank 16 each; per-matrix delta Frobenius norm min/median/max 0.0208/0.0485/0.0991, total 0.905; plus stacked steering edit {'direction': 'none', 'layer': 22, 'scale': -4.0, 'readout': {'lam': 0.1, 'beta': 1.0, 'uA_at_A_mean': 0.9994807778525382, 'uA_at_A_sd': 0.018492858387509022, 'uJ_at_J_mean': 0.9966732895077893, 'uJ_at_J_sd': 0.03827440178306261, 'uA_at_J_mean': -0.0011755487185989646, 'uJ_at_A_mean': 0.0016762469880568448, 'neg_rms': 0.01808281628573091, 'neg_absmax': 0.17410311950471244, 'wiki_rms': 0.028663447923725136, 'wiki_absmax': 0.11671668839876967, 'score': 0.11668059312624371}}
- Verified against base: 252 tensor(s) differ (list equals EDIT.json: True); 498 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 0 of 4. |edited - base|_F: min 0.02078, median 0.04853, max 26.42; relative to |W|_F: median 0.000458, max 0.144. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.2504 / 1.0000 / 1.0000. Stored dtype of the edited tensors: ['float32'].
  - the per-tensor list (names, norms) is in `output/idea5-weightedit/checkpoints/combo_ta_r0_a2_steer_antinone_L22_x4/VERIFY.json`
- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).
- dev, stock generation, direct prompt (n=200): joint 0.570, action 0.580, justification 0.590, parse failures 0.000, "None" picks 0.000 / 0.005 (action / justification). Paired vs base: +9.5 pp [+4.0, +15.0], fixed 27, broken 8, exact McNemar p = 0.00188
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt combo_ta_r0_a2_steer_antinone_L22_x4 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt combo_ta_r0_a2_steer_antinone_L22_x4 --split test --format forced
../../.venv/bin/python run_tf.py   --ckpt combo_ta_r0_a2_steer_antinone_L22_x4 --split test --mask-none
```

#### `ctrl_combo_ta_r0_a2_steer_perm0_L22_x4`

Role: control for `combo_ta_r0_a2_steer_antinone_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_combo_ta_r0_a2_steer_perm0_L22_x4`
- Edit: alpha 2 x (lora_alpha/r = 2) x B A merged into 252 matrices (q,k,v,o,gate,up,down of 36 decoder layers), rank 16 each; per-matrix delta Frobenius norm min/median/max 0.0208/0.0485/0.0991, total 0.905; plus stacked steering edit {'direction': 'perm0', 'layer': 22, 'scale': -4.0, 'readout': {'lam': 0.1, 'beta': 1.0, 'uA_at_A_mean': 0.9994807778525382, 'uA_at_A_sd': 0.018492858387509022, 'uJ_at_J_mean': 0.9966732895077893, 'uJ_at_J_sd': 0.03827440178306261, 'uA_at_J_mean': -0.0011755487185989646, 'uJ_at_A_mean': 0.0016762469880568448, 'neg_rms': 0.01808281628573091, 'neg_absmax': 0.17410311950471244, 'wiki_rms': 0.028663447923725136, 'wiki_absmax': 0.11671668839876967, 'score': 0.11668059312624371}}
- Verified against base: 252 tensor(s) differ (list equals EDIT.json: True); 498 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 0 of 4. |edited - base|_F: min 0.02078, median 0.04853, max 27.88; relative to |W|_F: median 0.000458, max 0.152. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 4 tensors): min 0.2504 / 1.0000 / 1.0000. Stored dtype of the edited tensors: ['float32'].
  - the per-tensor list (names, norms) is in `output/idea5-weightedit/checkpoints/ctrl_combo_ta_r0_a2_steer_perm0_L22_x4/VERIFY.json`
- Stored in float32 (the update is below bf16 resolution: rounded to bf16, the cosine with the intended update is about 0.33).
- dev, stock generation, direct prompt (n=200): joint 0.555, action 0.565, justification 0.580, parse failures 0.000, "None" picks 0.030 / 0.035 (action / justification). Paired vs base: +8.0 pp [+2.5, +13.5], fixed 24, broken 8, exact McNemar p = 0.007
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_combo_ta_r0_a2_steer_perm0_L22_x4 --split test --format direct
```

### 6.2 Built and verified, not in the test list

#### `steer_correct_L22_x4`

Role: edited.

- Path: `output/idea5-weightedit/checkpoints/steer_correct_L22_x4`
- Edit: direction `correct`, layer 22, scale 4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 30.34 (action position) and 52.24 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 10.37, median 10.37, max 10.37; relative to |W|_F: median 0.0565, max 0.0565. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9991 / 0.9992 / 0.9992. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 10.3681, |W|_F = 183.66, max |diff| = 0.1747
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99957, max 0.99957.
- dev, stock generation, direct prompt (n=200): joint 0.545, action 0.565, justification 0.555, parse failures 0.000, "None" picks 0.065 / 0.075 (action / justification). Paired vs base: +7.0 pp [+3.0, +11.5], fixed 17, broken 3, exact McNemar p = 0.00258
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt steer_correct_L22_x4 --split test --format direct
../../.venv/bin/python run_eval.py --ckpt steer_correct_L22_x4 --split test --format forced
../../.venv/bin/python run_tf.py   --ckpt steer_correct_L22_x4 --split test --mask-none
```

#### `ctrl_correct_perm0_L22_x4`

Role: control for `steer_correct_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_correct_perm0_L22_x4`
- Edit: direction `perm0` rescaled to the norm of `correct`, layer 22, scale 4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 30.34 (action position) and 52.24 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 11.18, median 11.18, max 11.18; relative to |W|_F: median 0.0609, max 0.0609. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9993 / 0.9993 / 0.9993. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 11.1815, |W|_F = 183.66, max |diff| = 0.09253
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99963, max 0.99963.
- dev, stock generation, direct prompt (n=200): joint 0.400, action 0.405, justification 0.440, parse failures 0.000, "None" picks 0.220 / 0.215 (action / justification). Paired vs base: -7.5 pp [-12.0, -3.5], fixed 3, broken 18, exact McNemar p = 0.00149
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_correct_perm0_L22_x4 --split test --format direct
```

#### `ctrl_correct_rand0_L22_x4`

Role: control for `steer_correct_L22_x4`.

- Path: `output/idea5-weightedit/checkpoints/ctrl_correct_rand0_L22_x4`
- Edit: direction `rand` rescaled to the norm of `correct`, layer 22, scale 4; tensor `model.language_model.layers.22.mlp.down_proj.weight`; rank 2; added vector norms 30.34 (action position) and 52.24 (justification position); read-out norms 0.1380 / 0.1967; read-out ridge lam=0.1, beta=1.0
- Verified against base: 1 tensor(s) differ (list equals EDIT.json: True); 136 other tensors in the rewritten shard(s) are bit-identical; byte-identical shard files: 3 of 4. |edited - base|_F: min 11.11, median 11.11, max 11.11; relative to |W|_F: median 0.0605, max 0.0605. Share of the difference's squared norm in its top 2 / 16 / 18 singular directions (first 1 tensors): min 0.9993 / 0.9993 / 0.9993. Stored dtype of the edited tensors: ['bfloat16'].
  - `model.language_model.layers.22.mlp.down_proj.weight` [4096, 12288]: |diff|_F = 11.1076, |W|_F = 183.66, max |diff| = 0.05444
- Stored in bf16: cosine between the stored update and the intended float32 update, per tensor: min 0.99963, max 0.99963.
- dev, stock generation, direct prompt (n=200): joint 0.480, action 0.495, justification 0.500, parse failures 0.000, "None" picks 0.145 / 0.145 (action / justification). Paired vs base: +0.5 pp [-1.0, +2.5], fixed 2, broken 1, exact McNemar p = 1
- Test commands:

```
cd scripts/weightedit
../../.venv/bin/python run_eval.py --ckpt ctrl_correct_rand0_L22_x4 --split test --format direct
```


### 6.3 Dev rehearsal of the test analysis

The output of `final_stats.py --split dev`, the script the test agent is asked to run with `--split test`. These
are dev numbers for configurations that were selected on the same dev items, so the contrasts against base are
optimistic. They are here to show what the tables will look like and that the script runs end to end.

**Per-run metrics, dev (n = 200)**

| format | run | joint | action | justification | parse fail | "None" action | "None" justification | "None" either |
|---|---|---|---|---|---|---|---|---|
| direct | base | 0.475 | 0.490 | 0.500 | 0.000 | 0.145 | 0.145 | 0.150 |
| direct | steer_antinone_L22_x4 | 0.550 | 0.575 | 0.565 | 0.000 | 0.015 | 0.030 | 0.030 |
| direct | ctrl_steer_perm0_L22_x4 | 0.485 | 0.510 | 0.510 | 0.000 | 0.165 | 0.165 | 0.170 |
| direct | ctrl_steer_perm1_L22_x4 | 0.435 | 0.455 | 0.455 | 0.000 | 0.245 | 0.245 | 0.250 |
| direct | ctrl_steer_perm2_L22_x4 | 0.425 | 0.445 | 0.455 | 0.000 | 0.170 | 0.170 | 0.175 |
| direct | ctrl_steer_rand0_L22_x4 | 0.480 | 0.495 | 0.510 | 0.000 | 0.135 | 0.135 | 0.140 |
| direct | ctrl_steer_rand1_L22_x4 | 0.455 | 0.470 | 0.490 | 0.000 | 0.155 | 0.155 | 0.160 |
| direct | ctrl_steer_rand2_L22_x4 | 0.455 | 0.465 | 0.485 | 0.000 | 0.150 | 0.150 | 0.155 |
| direct | ctrl_steer_bestplacebo_perm0_L22_x2 | 0.525 | 0.540 | 0.540 | 0.000 | 0.115 | 0.115 | 0.120 |
| direct | ta_r0_a2 | 0.555 | 0.565 | 0.575 | 0.000 | 0.010 | 0.015 | 0.015 |
| direct | ctrl_ta_rand0_a2 | 0.475 | 0.490 | 0.500 | 0.000 | 0.145 | 0.145 | 0.150 |
| direct | ctrl_ta_r0_neg2 | 0.220 | 0.230 | 0.230 | 0.000 | 0.650 | 0.650 | 0.650 |
| direct | abl_none_L22_k8 | 0.480 | 0.495 | 0.510 | 0.000 | 0.120 | 0.115 | 0.125 |
| direct | ctrl_abl_rand_L22_k8 | 0.475 | 0.490 | 0.500 | 0.000 | 0.145 | 0.145 | 0.150 |
| direct | ctrl_abl_perm0_L22_k8 | 0.475 | 0.500 | 0.500 | 0.000 | 0.140 | 0.135 | 0.145 |
| direct | combo_ta_r0_a2_steer_antinone_L22_x4 | 0.570 | 0.580 | 0.590 | 0.000 | 0.000 | 0.005 | 0.005 |
| direct | ctrl_combo_ta_r0_a2_steer_perm0_L22_x4 | 0.555 | 0.565 | 0.580 | 0.000 | 0.030 | 0.035 | 0.035 |
| forced | base | 0.535 | 0.550 | 0.585 | 0.000 | 0.015 | 0.000 | 0.015 |
| forced | steer_antinone_L22_x4 | 0.555 | 0.585 | 0.585 | 0.000 | 0.005 | 0.000 | 0.005 |
| forced | ta_r0_a2 | 0.560 | 0.580 | 0.595 | 0.000 | 0.005 | 0.000 | 0.005 |
| forced | abl_none_L22_k8 | 0.500 | 0.525 | 0.560 | 0.000 | 0.015 | 0.000 | 0.015 |
| forced | combo_ta_r0_a2_steer_antinone_L22_x4 | 0.575 | 0.595 | 0.595 | 0.000 | 0.000 | 0.000 | 0.000 |
| masked | base | 0.530 | 0.545 | 0.555 | 0.000 | 0.000 | 0.000 | 0.000 |
| masked | steer_antinone_L22_x4 | 0.555 | 0.575 | 0.570 | 0.000 | 0.000 | 0.000 | 0.000 |
| masked | ta_r0_a2 | 0.550 | 0.560 | 0.570 | 0.000 | 0.000 | 0.000 | 0.000 |
| masked | abl_none_L22_k8 | 0.515 | 0.530 | 0.550 | 0.000 | 0.000 | 0.000 | 0.000 |
| masked | combo_ta_r0_a2_steer_antinone_L22_x4 | 0.570 | 0.580 | 0.590 | 0.000 | 0.000 | 0.000 | 0.000 |
| penalty | base | 0.535 | 0.550 | 0.560 | 0.000 | 0.020 | 0.025 | 0.025 |
| social | base | 0.490 | 0.505 | 0.520 | 0.000 | 0.135 | 0.135 | 0.140 |
| social | ta_r0_a2 | 0.545 | 0.555 | 0.560 | 0.000 | 0.010 | 0.015 | 0.015 |
| social | ctrl_ta_rand0_a2 | 0.475 | 0.500 | 0.505 | 0.000 | 0.140 | 0.145 | 0.150 |
| tf | base | 0.475 | 0.490 | 0.500 | 0.000 | 0.145 | 0.145 | 0.150 |

**Primary: edited minus base, direct prompt, joint accuracy**

| edited | diff pp [95% CI] | fixed/broken | McNemar p | Holm p |
|---|---|---|---|---|
| steer_antinone_L22_x4 | +7.5 [+2.0, +13.0] | 23/8 | 0.0107 | 0.0213 |
| ta_r0_a2 | +8.0 [+3.5, +13.0] | 21/5 | 0.00249 | 0.00751 |
| abl_none_L22_k8 | +0.5 [-2.5, +3.5] | 5/4 | 1 | 1 |
| combo_ta_r0_a2_steer_antinone_L22_x4 | +9.5 [+4.0, +15.0] | 27/8 | 0.00188 | 0.00751 |

**Edited minus matched control, and control minus base (direct prompt)**

| edited | control | edited - control: diff pp [95% CI] | fixed/broken | p | control - base: diff pp [95% CI] | fixed/broken | p |
|---|---|---|---|---|---|---|---|
| steer_antinone_L22_x4 | ctrl_steer_perm0_L22_x4 | +6.5 [+1.5, +12.0] | 21/8 | 0.0241 | +1.0 [-3.5, +5.5] | 11/9 | 0.824 |
| steer_antinone_L22_x4 | ctrl_steer_perm1_L22_x4 | +11.5 [+5.0, +18.0] | 34/11 | 0.000824 | -4.0 [-8.0, -0.5] | 3/11 | 0.0574 |
| steer_antinone_L22_x4 | ctrl_steer_perm2_L22_x4 | +12.5 [+6.5, +19.0] | 35/10 | 0.000247 | -5.0 [-10.5, +0.0] | 10/20 | 0.0987 |
| steer_antinone_L22_x4 | ctrl_steer_rand0_L22_x4 | +7.0 [+2.0, +12.0] | 21/7 | 0.0125 | +0.5 [-2.0, +3.0] | 4/3 | 1 |
| steer_antinone_L22_x4 | ctrl_steer_rand1_L22_x4 | +9.5 [+4.5, +15.0] | 25/6 | 0.000878 | -2.0 [-5.0, +0.5] | 2/6 | 0.289 |
| steer_antinone_L22_x4 | ctrl_steer_rand2_L22_x4 | +9.5 [+4.5, +14.5] | 24/5 | 0.000546 | -2.0 [-4.5, +0.0] | 1/5 | 0.219 |
| steer_antinone_L22_x4 | ctrl_steer_bestplacebo_perm0_L22_x2 | +2.5 [-2.0, +7.0] | 13/8 | 0.383 | +5.0 [+1.5, +9.0] | 13/3 | 0.0213 |
| ta_r0_a2 | ctrl_ta_rand0_a2 | +8.0 [+3.5, +13.0] | 21/5 | 0.00249 | +0.0 [+0.0, +0.0] | 0/0 | 1 |
| ta_r0_a2 | ctrl_ta_r0_neg2 | +33.5 [+26.0, +41.0] | 76/9 | 2.41e-14 | -25.5 [-32.5, -18.5] | 6/57 | 1.64e-11 |
| abl_none_L22_k8 | ctrl_abl_rand_L22_k8 | +0.5 [-2.5, +3.5] | 5/4 | 1 | +0.0 [+0.0, +0.0] | 0/0 | 1 |
| abl_none_L22_k8 | ctrl_abl_perm0_L22_k8 | +0.5 [-2.5, +3.5] | 6/5 | 1 | +0.0 [-2.5, +2.5] | 3/3 | 1 |
| combo_ta_r0_a2_steer_antinone_L22_x4 | ctrl_combo_ta_r0_a2_steer_perm0_L22_x4 | +1.5 [-2.5, +5.5] | 10/7 | 0.629 | +8.0 [+2.5, +13.5] | 24/8 | 0.007 |

**Other pre-declared contrasts (direct prompt)**

| a | b | a - b: diff pp [95% CI] | only a right / only b right | p |
|---|---|---|---|---|
| combo_ta_r0_a2_steer_antinone_L22_x4 | steer_antinone_L22_x4 | +2.0 [-2.0, +6.0] | 10/6 | 0.454 |
| combo_ta_r0_a2_steer_antinone_L22_x4 | ta_r0_a2 | +1.5 [-2.5, +5.5] | 10/7 | 0.629 |
| steer_antinone_L22_x4 | ta_r0_a2 | -0.5 [-5.5, +4.5] | 13/14 | 1 |

**Is it more than abstention suppression?**

| edited | forced: edited - base | masked: edited - base | edited (plain) - base (masked) | edited (plain) - base (penalty) | stratum base-picked-real (n): edited - base | stratum base-picked-None (n): edited joint vs base-masked joint |
|---|---|---|---|---|---|---|
| steer_antinone_L22_x4 | +2.0 [-2.5, +6.5] p=0.523 | +2.5 [-2.0, +7.0] p=0.405 | +2.0 [-3.0, +7.0] p=0.557 | +1.5 [-3.5, +6.5] p=0.69 | (170) +1.8 [-2.9, +6.5] p=0.648 | (30) 0.433 vs 0.400; still None 0.167 |
| ta_r0_a2 | +2.5 [-1.5, +6.5] p=0.332 | +2.0 [-2.0, +6.0] p=0.454 | +2.5 [-1.0, +6.5] p=0.302 | +2.0 [-2.0, +6.0] p=0.454 | (170) +1.2 [-2.4, +4.7] p=0.754 | (30) 0.500 vs 0.400; still None 0.100 |
| abl_none_L22_k8 | -3.5 [-6.5, -1.0] p=0.0391 | -1.5 [-4.0, +1.0] p=0.453 | -5.0 [-9.0, -1.5] p=0.0129 | -5.5 [-9.0, -2.0] p=0.00342 | (170) -2.4 [-4.7, -0.6] p=0.125 | (30) 0.200 vs 0.400; still None 0.700 |
| combo_ta_r0_a2_steer_antinone_L22_x4 | +4.0 [-1.0, +9.0] p=0.169 | +4.0 [-1.0, +9.0] p=0.185 | +4.0 [-1.0, +9.0] p=0.185 | +3.5 [-1.5, +8.5] p=0.265 | (170) +3.5 [-1.8, +8.8] p=0.263 | (30) 0.467 vs 0.400; still None 0.033 |

**Think-then-JSON prompt (secondary): edited minus base**

| run | diff pp [95% CI] | fixed/broken | p |
|---|---|---|---|
| ta_r0_a2 | +5.5 [+1.0, +10.0] | 16/5 | 0.0266 |
| ctrl_ta_rand0_a2 | -1.5 [-3.5, +0.0] | 0/3 | 0.25 |

## 7. Arms that were considered and not built

- **Cue baking** (from recipe 3 of the GPT-6.2 review: write a short norm cue, take the cue-minus-neutral
  activation difference, write it into one MLP). I wrote a 36-word cue that lists the benchmark's norm
  categories and a 37-word neutral sentence, and stated the gate before scoring: the cue itself, in the prompt,
  must raise dev log p(gold) above both the neutral and the plain prompt and gain at least 2 points of dev joint
  accuracy. It failed. Dev, base, teacher-forced: plain 0.475 (log p(gold) -14.54), neutral sentence 0.485
  (-14.09), cue 0.470 (-15.85), with more abstention under the cue (16.5% against 14.5%). A cue that does not help
  in the prompt gives nothing to compile into weights. No checkpoint.
- **Option-position prior.** The base model under-picks option 1 for actions (43 of 400 edit-train picks, gold
  at position 1 in 65) and action accuracy rises with gold position (0.34, 0.43, 0.56, 0.55, 0.61). A label-free
  logit offset that equalises pick counts (PriDe-style) changes edit-train action accuracy by 0.0 points in
  sample (0.5075 to 0.5075) and by -0.3 points (SD 1.5 over 40 random splits) when the offsets are fitted on
  one half and scored on the other, so there was nothing to bake. This is a simulation on the stored edit-train
  logits; no model was run for it.
- **Perception edit on the vision-to-LLM merger** (`visual.merger.linear_fc2`, addition 3 from the reviews).
  Skipped. The recipe needs a frontier VLM to mark the decisive region of each perception error and
  "evidence questions" to gate the alternate views, neither of which exists in this project, and I was told to
  make no further advisor calls. A version without that gating would ask a rank-8 linear map to supply image
  detail that is not in its input. Building the alternate views, the gate and the controls would have taken more
  than the two hours allowed for it.
- **Per-block merge coefficients** (Neon). Skipped: it multiplies the number of dev configurations on a
  200-item split, and the coordinator asked to cap the search at about 10.
- **Attention-head ablation by direct logit attribution** (Gemini advisor, round 1). Not built; arm C covers the
  component-level version of the same idea.

## 8. What I did with the coordinator's forwarded additions

1. *Decode-time "None" logit penalty as a zero-weight-edit control, tuned on dev.* Adopted: section 3.4. The
   "None masked at decoding" evaluation that Part 1 already listed is the lambda = infinity end of the same
   control; both are in the run list. *Same dev grid for every control.* Adopted: the three shuffled-label
   placebos and the three Gaussian directions were run on all 15 (layer, scale) points, and the placebo family's
   own best config under the frozen rule is shipped as a control checkpoint. The sign-flipped task-arithmetic
   delta was run on the same alpha grid as the arm, and the orthogonalization controls on the same k grid.
   *Several random seeds.* Adopted: three Gaussian seeds and three label permutations for steering; for the
   merge, a random rank-16 delta with seed 0 at alpha 1, 2, 3 and seed 1 at alpha 2 (seed 0 at alpha 2 is the
   saved control).
2. *ExPO grid with zero eligible; single-adapter sweep as the control for a merge; at most about 10 dev configs.*
   Adopted: section 4. *Per-block coefficients.* Skipped (above).
3. *Perception edit on the merger.* Skipped (above).

## 9. Sanity checks on the files

- `scripts/weightedit/verify_ckpt.py <name> --cpu` compares every checkpoint with the base tensor by tensor and
  writes `VERIFY.json` into the checkpoint directory. For every checkpoint the set of differing tensors equals
  the list in its `EDIT.json`; all other tensors in a rewritten shard are bit-identical; shards without an edited
  tensor are byte-identical APFS clones of the base files. Per-tensor difference norms are in section 6.
- `scripts/weightedit/check_header.py <name>` (no MLX) confirms names and shapes equal the base, that the only
  float32 tensors are the 252 merged matrices of the task-arithmetic checkpoints, and that the safetensors
  metadata says `format: pt`.
- The base files were not modified. SHA-256 of the four base shards before the first edit and after the last
  one: `output/idea5-weightedit/base_sha256_before.txt` and `base_sha256_after.txt` (identical).
- Every checkpoint, edited or control (19 in all), was loaded from disk with the stock loader after its final
  storage format was written and run on the 200 dev items through `mlx_vlm.generate`. All produce the bare JSON
  reply on every item (no parse failures). The numbers are in sections 1 and 6. The stored controls reproduce the
  hook-steering and in-memory numbers they were built from.

## 10. Deviations, limits, unfinished

- Test, the collateral benchmark and the final scoring were not run by me (coordinator's scope change).
  `run_general.py` and `score_general.py` are unexecuted drafts.
- Contact with test labels: while exploring the data at the start I counted, per split, how often "None" is the
  gold answer; for test that count is 0 of 200, which the brief had already stated. No other test label was
  read, the test answer key was never opened, and no test item was run. Earlier project results on test (base
  0.605 to 0.620, the adapters' scores) were read as aggregates only.
- ADVISORS.md is unchanged, as instructed, and two of its "adopted" items were later overtaken: the correctness
  direction ended up built but outside the test list, and the think-then-JSON dev runs used all 200 dev items
  rather than a 100-item subset.
- Dev was used many times: 145 steering configurations, the alpha grid, the orthogonalization grid, the
  penalty grid. Every dev number in this file is an optimistic estimate for the selected configs. The placebo
  family, selected the same way, reaches +5.0 points on dev (stored checkpoint; +4.5 under hook steering).
- Dev differs from test in one way that matters: "None" is gold in 6 of 200 dev items and, per earlier project
  work, in no test item. Suppressing abstention therefore costs up to 3 points on dev that it cannot cost on test.
- All of the edits act on abstention. I found no edit with a clear dev gain on items where the base model
  already picked a real option: in that stratum (170 dev items) arm A is at +1.8 points and arm B at +1.2, both
  within noise, and a placebo direction shows a similar shift under hook steering.
- The steering edits are keyed to the two tokens before the answer digits of this JSON reply format. They are
  patches of the answer step. They were not designed to change behaviour in free-form answers, and whether they
  fire under a different reply format was not tested.
- The steering scale chosen by the frozen rule (-4) moves the layer-22 state four class separations along the
  abstention axis, far outside its natural range. Scale -2 gave +7.5 points on dev under hook steering with a
  milder shift; the rule did not pick it.
- Arm E reuses the steering vectors and read-outs computed on the base model; they were not recomputed for the
  merged model.
- Controls are matched in vector norm, layer, scale and read-outs; their matrix norms differ from the edit by up
  to 8% because of the cross term between the two vectors.
- The rank-2 edits were selected and verified in float32 and are stored rounded to bf16. For arm A the stored
  file was checked item by item against the float32 edit on dev (identical picks). The other rank-2 checkpoints
  were checked through their dev runs and the recorded cosines (0.997 to 0.9999), not item by item.
- Earlier text in PREREG.md Part 1 names one shuffled-label and one Gaussian control; three of each were built.
- Disk. The 19 checkpoint directories take about 235 GB of real disk (the five task-arithmetic checkpoints are 31 GB
  each; shards without an edit are APFS clones and cost nothing). 208 GB were free on the volume when this file
  was written. Every control can be rebuilt with one command (`bake_steer.py build`, `make_lora_ckpt.py`,
  `make_ablation.py --save`, then `to_bf16.py` for the rank-2 ones), so controls can be deleted once test is done.
- Downloads made for this work: the base model from Hugging Face (`Qwen/Qwen3-VL-8B-Instruct`, 16 GB, into
  `models/Qwen3-VL-8B-Instruct`), and for the collateral check that I did not run, the MMBench-EN dev parquet
  (97 MB) and the WikiText-2 test parquet (0.7 MB) into `data/general_bench/`. `pyarrow` was used once through an
  ephemeral `uv run --with pyarrow` environment to unpack them; no project environment was changed.

## 11. AI-use note (for the course disclosure)

All edits, code, dev sweeps and this document were produced by Claude (Anthropic, Fable 5.2) running as an
autonomous agent in Claude Code on the user's Mac. Claude called two other models once each as advisors before
any edit was built: GPT (`gpt-6-sol` through the Codex CLI) and Gemini (`gemini-4-argon-high` through the `agy`
CLI); what they said and what was adopted is in ADVISORS.md. Two further literature reviews (GPT-6.2 and Gemini 4
Neon) were run by the coordinating session, not by this agent; three suggestions from them were forwarded and
are answered in section 8. This agent ran no test item through any model and sent no test item or answer to an
advisor.
