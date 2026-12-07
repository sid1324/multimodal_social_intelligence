# Pre-registration: weight-editing sprint (Qwen3-VL-8B-Instruct, EgoNormia)

Two parts. Part 1 fixes the design and the selection rules and was written before any dev sweep was run.
Part 2 fixes the exact list of checkpoints and is written after dev selection and **before any test item is
run by any model in this sprint**. Each part carries its own timestamp.

---

## Part 1. Design and selection rules

**Timestamp: 2026-11-25 13:46 EST.** State at this time: the base model has been run on dev and edit-train
(direct and forced prompts); base activations on edit-train have been collected; no direction has been computed,
no steering config has been run, no test item has been touched.

### Data

- Test: the 200 verified items (`output/idea5-midterm/splits.json` key `test`), tasks and option order from
  `output/idea5-midterm/lora_pilot/egonormia_tasks.json`, key `lora_pilot/answer_key.json`.
- Dev (200) and edit-train (400): `output/idea5-weightedit/splits_weightedit.json`, carved from train + train_ext.
  Dev items come only from source videos that the GRPO adapters (seed 0, 40 steps) never saw. Dev, edit-train and
  test are pairwise disjoint in source video.
- Every direction, read-out, covariance and key is computed from edit-train. Layer, scale and merge coefficient
  are chosen on dev. Nothing is chosen on test.

### Primary benchmark

Prompt, option order and parsing of `scripts/lora_pilot/eval_models.py` ("direct": reply with only the JSON),
greedy decoding, 32 new tokens, stock `mlx_vlm.generate`. Primary metric: joint accuracy on the 200 test items.
Also reported: action-only, justification-only, parse failures, share of "None of these" picks.

Secondary evaluations of every test checkpoint:
1. **Forced choice**: the two "None" options removed from the prompt (transform of `scripts/midterm_direct_eval.py`).
2. **"None" masked at decoding**: original prompt, the digit that denotes "None" is excluded from the argmax
   (teacher-forced; the slot is read from the option text, not from the key).
3. **Strata**: accuracy on items where base picked no "None"; conversion of base's "None" answers, compared with
   base's own second choice (= base under masking).
4. Think-then-JSON prompt (`scripts/rl_pilot/rl_common.py`, "social") for base, the task-arithmetic checkpoint and
   its control, because that is the format the LoRA was trained in.

### Claims and how they can fail

- "The edit improves benchmark accuracy": edited minus base on the direct prompt, paired, exact McNemar and
  item-bootstrap 95% CI. It counts only if the edit also beats its matched control(s).
- "The edit improves social reasoning rather than only suppressing abstention": requires a positive paired
  difference on forced choice **or** under "None" masking. If both are <= 0, the conclusion is abstention
  suppression only.

### Arms and frozen selection rules

**A. Abstention steering, baked in (keyed rank-2 edit of one MLP `down_proj`).**
- Candidate directions: `none` (picked-None minus picked-real, slot-balanced) and `pair` (5-option minus forced
  4-option prompt, same item). Separate vectors for the action and justification decision positions.
- Grid: layers {10, 14, 18, 22, 26} x scales {-1, -2, -4} (in units of the raw mean difference), steering applied at
  the two pre-digit positions only. Scale +2 is run as a sanity check and is not eligible.
- Selection: the eligible config with the highest mean dev log-probability of the gold option (action +
  justification, each renormalised over the five digits), teacher-forced, subject to digit mass >= 0.98.
- The winner is baked with `scripts/weightedit/bake_steer.py`. Read-out hyper-parameters are chosen on a held-out
  quarter of edit-train by read-out fidelity only. The baked checkpoint must reproduce the steered dev picks on
  at least 90% of dev items; if not, only the baking may be changed, not the direction, layer or scale.
- Controls, same layer, scale, norms, read-outs and code: `perm` (shuffled-label placebo direction) and `rand`
  (Gaussian direction).

**B. Task arithmetic (ExPO-style scaling of the GRPO norm-reward LoRA delta, 40 steps, seed 0).**
- W + alpha * (lora_alpha / r) * B A merged into all 252 targeted matrices, alpha in {0.5, 1, 2, 3}.
- Selection: highest mean dev log-probability of the gold option on the direct prompt (same criterion as A).
- Control: the sign-flipped delta at the same |alpha|.
- Tested on the direct prompt (primary) and on the think-then-JSON prompt (secondary).

**C. Abstention direction removed from the components that write it (weight orthogonalization).**
- Unit direction = `none` at the layer chosen in A. Writers are ranked on edit-train by how much their output
  along that direction separates picked-None from picked-real items at the decision positions. The direction is
  projected out of the output matrices of the top-k writers, k in {2, 4, 8}.
- Selection: same dev criterion. Control: a Gaussian direction projected out of the same matrices.

**D. Correctness direction (diagnostic).** Runs through the same sweep (scales +2, +4; -4 as sanity). It goes to
test only if its best config beats the best `perm` placebo config on the dev criterion **and** gains at least
2 points of dev joint accuracy. Otherwise it is reported as a dev-only null.

**E. Combination.** If A and B each improve the dev criterion, the A edit applied on top of the B merge is a
fourth checkpoint, provided its dev criterion exceeds both.

At most four edited checkpoints go to test, each with its control(s), plus base.

### Statistics

Paired over the 200 test items. For each edited-minus-base and edited-minus-control contrast: exact McNemar
(two-sided binomial on discordant pairs) and item-bootstrap 95% CI (10,000 resamples, seed 0). Up to four
edited-vs-base contrasts are planned on the primary metric; p-values are reported unadjusted next to the
Bonferroni threshold 0.05 / 4 = 0.0125 (Holm-adjusted values are also given). Every arm that is run on test is
reported.

### Collateral damage

200 MMBench-EN dev questions (fixed hash-ordered subset) and perplexity on the first 2,500 words of WikiText-2
test, base vs every test checkpoint. These are smoke tests for breakage, not evidence of preserved general ability.

---

## Part 2. Frozen checkpoint list for the test run

**Timestamp: 2026-11-25 16:37 EST.** State at this time: every checkpoint below exists on disk and has been compared
with the base tensor by tensor; dev selection is finished. **No test item has been run by any model in this
sprint, and the editing agent will not run any.** After a scope change by the coordinator, the test run, the
collateral benchmark and the final scoring are done by a separate agent; this agent stops here.

### Amendments to Part 1 (all made before any test run)

1. **Who runs test.** A separate agent, with the commands in EDITS.md section 2.
2. **Controls for the steering arm were strengthened.** Part 1 named one shuffled-label placebo and one Gaussian
   direction. There are now three of each, all swept on the full 15-point grid like the arm itself, and the
   placebo family's own best config under the frozen rule is added as a control checkpoint. Reason: the
   shuffled-label directions turned out to have cosines of -0.41 to +0.33 with the abstention direction, so a
   single draw can help or hurt by chance.
3. **A zero-weight-edit control was added** at the coordinator's request: a decode-time penalty on the "None"
   digit of the base model, lambda tuned on dev with the frozen criterion (lambda = 10 nats). The "None masked at
   decoding" baseline of Part 1 is its lambda = infinity limit. An abstention edit counts as more than
   calibration of the "None" option only if it beats this control.
4. **Arm B's grid.** Part 1 said alpha in {0.5, 1, 2, 3}. On the coordinator's request the ExPO grid
   {0, 0.5, 1, 1.25, 1.5} was added with zero eligible, together with the second norm-reward adapter (R2) alone
   and the R0/R2 mean, nine non-zero candidates in all. The frozen criterion picked R0 at alpha = 2. A
   norm-matched random rank-16 delta was added as the null control; the sign-flipped delta of Part 1 is kept but
   it is an anti-treatment (it multiplies abstention), not a null.
5. **Arm D met its condition** (beats the best placebo on the criterion and gains more than 2 points of dev joint
   accuracy) **and arm E met its condition** (exceeds both A and B on the criterion). With A, B and C that makes
   five, and Part 1 allows four. The five were ranked by the frozen dev criterion and the lowest, D, was left
   out. D is close to a weaker copy of A (cosine -0.84 / -0.92 between their vectors). Its checkpoint and
   controls exist and can be run with the same commands, outside the primary family.
6. **Arm C's controls.** Part 1 named a Gaussian subspace; a shuffled-label placebo subspace was added.
7. **Arm E's control** (not specified in Part 1): the same merge with a placebo steering direction. E is also
   compared with A and with B.
8. **Considered after Part 1 and not built:** a cue-baking arm (its gate, stated before scoring, failed on dev),
   an option-position prior correction (zero gain in simulation on train logits), a perception edit on the
   vision merger, per-block merge coefficients. Details in EDITS.md section 7.

### The list

Base: `models/Qwen3-VL-8B-Instruct` (unmodified; SHA-256 of the
shards in `output/idea5-weightedit/base_sha256_before.txt`).

All checkpoints are directories under
`output/idea5-weightedit/checkpoints/`. The machine-readable list
is `manifest.json` in that directory.

| arm | edited checkpoint (primary family, 4 contrasts against base) | matched controls |
|---|---|---|
| A | `steer_antinone_L22_x4` | `ctrl_steer_perm0_L22_x4`, `ctrl_steer_perm1_L22_x4`, `ctrl_steer_perm2_L22_x4`, `ctrl_steer_rand0_L22_x4`, `ctrl_steer_rand1_L22_x4`, `ctrl_steer_rand2_L22_x4`, `ctrl_steer_bestplacebo_perm0_L22_x2` |
| B | `ta_r0_a2` | `ctrl_ta_rand0_a2`, `ctrl_ta_r0_neg2` |
| C | `abl_none_L22_k8` | `ctrl_abl_rand_L22_k8`, `ctrl_abl_perm0_L22_k8` |
| E | `combo_ta_r0_a2_steer_antinone_L22_x4` | `ctrl_combo_ta_r0_a2_steer_perm0_L22_x4`; also A and B |

Decode-time controls on the base model (no weights changed): "None" penalty with lambda = 10, and "None" masked.

Built, verified, **not** in the primary family: `steer_correct_L22_x4` (arm D) with
`ctrl_correct_perm0_L22_x4` and `ctrl_correct_rand0_L22_x4`.

### Runs

- base and the four edited checkpoints: `direct`, `forced`, `masked` (commands in EDITS.md section 2);
- every control: `direct`;
- base: `penalty` with lambda = 10;
- base, `ta_r0_a2`, `ctrl_ta_rand0_a2` and `ctrl_ta_r0_neg2`: `social` (think-then-JSON prompt);
- collateral check for base and the four edited checkpoints (and controls if time allows).

### Decision rules (unchanged from Part 1, restated)

- Primary: edited minus base on `direct`, joint accuracy, 200 paired items, exact McNemar and item-bootstrap 95%
  CI. Four contrasts; report unadjusted p next to the Bonferroni threshold 0.0125 and Holm-adjusted p.
- A gain counts only if the edited checkpoint also beats its matched controls. For arm A that means the three
  placebos and three Gaussian directions at the same layer and scale, and the best-of-grid placebo. For arm B the
  null is the random delta. For arm E the comparisons are its placebo control, A alone and B alone.
- "More than abstention suppression" requires a positive paired difference on `forced` or on `masked`, or over
  the base model with the decode-time penalty. If all are at or below zero, the conclusion is that the edit
  suppressed abstention and nothing else.
- Every run in the list is reported, including nulls.

### What dev says to expect (not a result)

Dev joint accuracy, 200 items, checkpoint files through stock generation: base 0.475; A 0.550; B 0.555; C 0.480;
E 0.570. Against the base model with "None" masked (0.530), penalised (0.535) or under forced choice (0.535), A, B
and E are 2 to 4 points ahead on dev, none of them significantly (exact p from 0.17 to 0.56), and C is behind
(-3.5 points under forced choice, p = 0.04). The random-delta control of B and the random-subspace control of C leave every dev
answer's correctness unchanged (0 fixed, 0 broken); the first placebo control of A is at 0.485. Dev also carries
a cost that test does not: "None" is gold in 6 of 200 dev items and, according to earlier project work, in no
test item.
