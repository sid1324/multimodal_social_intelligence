# VideoNorms Plan, Round 2 Review

## Verdict

**Not yet approvable as written, but close.** The round-1 fixes are mostly sound. Four protocol defects are still blocking:

1. Cross-fold leakage through "train/dev-only" pilots.
2. Test scoring order conflicts with the freeze rule.
3. The media-admission and split-construction steps depend on each other in a circle.
4. The operator is described as evidence exclusion, but it is a weak single-read attenuation.

None of these needs a new arm. All are protocol text and engineering checks. The P1 items are GPU and timing risks that should be decided before approval, not overnight.

---

## P0: Blocking

### 1. "Train/dev-only" pilots leak across folds

In three-fold cross-validation, every admitted row is a test row in some fold. Fold0's train/dev set contains the test rows of folds 1 and 2. So these steps are not test-clean for the three-fold route:

- the prompt pilot ("train/dev only")
- the overlong-input policy
- the processor-argument freeze
- the gate-4 sample ("16 train examples")
- the norm-wording shortcut inspection
- the media-sync sample ("train/dev sample")

**Fix.** Split pre-freeze decisions into two kinds.

- **Label-free checks** may use any admitted row, pool-wide:
  - decodability, token counts, sequence lengths
  - single-token answer checks
  - valid A/B mass on the frozen model
  - gate-4 KL and displacement, which are label-free
- **Label-using comparisons:** none before freeze.
  - The prompt must be chosen by a label-free criterion written now, e.g. "first candidate in a fixed list whose frozen-model median valid A/B mass ≥ X". Fix X in writing.
  - Without such a criterion, use exactly one prompt and no pilot comparison.
  - Norm-wording shortcut inspection that reads labels becomes a post-hoc descriptive analysis, backed by the norm-only evaluation already in core.

Per-fold dev checkpoint selection is unaffected.

### 2. Fold0-first execution conflicts with "freeze before any outer-test scoring"

If fold0 is scored around hour 16–20, any bug found while training folds 1–2 forces a post-exposure amendment. That would turn the primary route exploratory for engineering reasons.

**Fix: seal the scorer.**

- Write test predictions with hashes, including frozen-model predictions.
- Do not join labels or run the scorer until one of two things happens:
  - all chosen-route training and inference finishes, or
  - the route is formally abandoned.
- Add one label-blind re-forecast checkpoint, at the end of fold0 training/inference:
  - If folds 1–2 plus their evaluations no longer fit by hour 32 (with 30% margin and one retry), abandon the three-fold route.
  - Then unseal fold0 as the predeclared exploratory result.
- Replace "consistent in all completed primary folds" with "consistent in all three folds". The current wording reopens the subset-pooling loophole that round 1 closed.

### 3. The media audit, admission and split have a circular order

- Split construction "uses metadata only", but the unions need media hashes.
- Sync verification uses a "train/dev sample", which does not exist before splitting.
- "No row dropping" has no rule for clips with corrupt video, missing audio or wrong duration. The infrastructure-failure bounds only apply after admission.

**Fix.** State this order explicitly:

1. Decode-audit every clip, label-blind: readable video, audio present, duration, overlong status.
2. Apply a written admission rule that excludes failing clips, with counts reported by language and source.
3. Hash media and union the groups.
4. Build the folds.
5. Run the pilot.

The admitted pool, not 542 rows, then becomes the denominator for every condition. If the admission rule drops groups so that "≥3 ZH groups per fold" fails, that triggers the existing data-infeasibility stop.

### 4. Operator semantics are a single-read attenuation, not exclusion

Algebraically, o_mix = W(AV) − η·W(A[:,S]·V[S]). This equals scaling the selected attention columns of one query row by (1−η) without renormalizing.

The visual token states are untouched. Every later layer's final-row attention can re-read the same visual positions. At site 8 there are about 19 downstream layers in which to recover.

Consequences:

- **Claim language.** Describe the method as "single-layer, final-row, partial readout attenuation of selected visual-position values". Do not call it "removing visual evidence". The existing caveat about the port differing from the original implementation is necessary but not sufficient.
- **The gate certifies non-inertness only.** Median KL ≥ 1e-4 on binary probabilities corresponds to roughly a 0.7-point probability shift near p = .5. Say in writing that passing the gate does not imply a useful regularization dose, and that a null result is a plausible outcome of a correct port.
- **Implementation (recommended).** You do not need eager attention anywhere. Capture post-mRoPE q for the final row and K/V at the site layer. Recompute that one row's softmax (same mask and scaling, GQA head mapping), then subtract the selected-column correction.
  - This is O(n) per head, differentiable, and leaves every layer on the native fused backend in all arms.
  - It solves backend parity, the selector cost (same trick at layer 16 on the frozen base), and eager O(n²) activation memory.
  - The gate must compare the reconstructed row against an eager reference row within a stated tolerance.
  - Also verify sliding-window and causal-mask settings in the pinned config, so the reconstructed row covers the same keys.

---

## P1: Decide before approval

### 5. Modality timing assumptions

Fix 8 evenly spaced frames, but derive their per-grid timestamps from the actual frame times (not an assumed fps) and pass them to the processor. Alternatively, sample at a fixed fps chosen in advance, with an even frame count.

Reason: Omni's time-aligned positional ids and audio-in-video interleaving depend on per-grid timestamps. With 8 frames over ~15 s, each temporal grid spans ~3.75 s. Verify against the pinned source what the native interleaver does with audio chunks that have no matching video grid.

Gate 3 must also check:

- the token-count formula for each clip;
- that `use_audio_in_video` is identical in the processor call and the model forward. A mismatch silently produces wrong position ids rather than an error.

For caching, store pixel and audio features per clip and recompose input IDs per condition. Do not cache six full conditions per clip, since the removal conditions change ids and positions but not raw features.

### 6. GPU sizing and forbidden fallbacks

The plan names no minimum hardware, so the hour-10 route decision has no floor.

**Fix.**

- State a minimum spec to request, e.g. one 80 GB-class GPU per concurrent job, pending profiling. Make no runtime claim.
- List the memory components to measure: BF16 Thinker plus encoders, activations at the longest admitted sequence with checkpointing, optimizer state, and the eval peak.
- **Deterministic stop:** if the measured peak plus margin exceeds VRAM under the frozen preprocessing, stop. Explicitly forbid these overnight fallbacks:
  - quantized or QLoRA base
  - reduced frames or resolution after the freeze
  - shorter audio
  - CPU offload that changes numerics
  - encoder changes
- **Multi-GPU:** with three or more GPUs, run the folds concurrently. "Fold0 first" then becomes fold0 scheduling priority, plus the sealed-scorer and abandonment rules above.
- **Define "one retry":** one retry of the longest single job, included once in the forecast. Not one retry per job.

### 7. Deterministic compute savings that keep the estimand

- **Frozen Omni is fold-invariant.** Run it once over all admitted rows and conditions, not once per fold.
- **The selector depends only on the frozen base and the row input.** Compute supports once per row. Expose a fold's training run only to its own train rows, and assert that all fold views are identical subsets. This keeps the accepted train-only usage at one-third of the cost.
- **Evaluation priority** under the three-fold route:
  1. full condition, all arms, all folds
  2. norm-only and no-transcript
  3. the remaining removals

  Define "primary complete" and "modality analysis complete" separately, so a late shortfall is reported, not improvised.

### 8. Unspecified tolerances undermine "deterministic" gates

These are all undefined:

- "documented tolerance" for clean-replay versus one-pass gradients
- save/reload prediction match
- mixed-backend parity
- checkpoint recomputation parity

Write the numbers now: maximum absolute logit difference, relative gradient-norm difference, and maximum binary-probability difference. Otherwise each gate becomes a judgment call made overnight.

Also state that GPU training is not bitwise reproducible. Parity means within tolerance.

### 9. Hour 4–10 is the most likely failure point

The window covers the media download, porting into Omni's attention with its time-aligned positions and grouped-query heads, the tiny-model tests, the real pilot and profiling of three arms. Do not move the gate. Instead:

- run CPU media audit and caching concurrently with the port;
- build the tiny-model tests on a randomly initialized small Omni-Thinker config so they need no downloads;
- state in the approval packet that falling back to the original NormLens study at hour 10 is a realistic outcome.

---

## P2: Statistical and scoring refinements

### 10. Add a language-conditional prior baseline

The model always sees the language. The train adherence prior is about 64% for EN and about 83% for ZH, so a pooled prior understates the trivial baseline. Add a per-language, per-fold smoothed prior as a CPU-only baseline. Report ZH balanced accuracy prominently, since ZH accuracy is prior-dominated.

### 11. Scale of training and selection

Per fold there are about 290 train rows, giving about 18 updates per epoch, about 54 in total, and about 3 warmup steps. Assert the scheduler arithmetic.

The site schedule should be (epoch + ordinal) mod 3, so each item visits each site exactly once over three epochs. Confirm that this is the intended immutable function.

Dev has as few as 5 ZH violations, so epoch selection is EN-dominated. Disclose this. An optional final-epoch sensitivity on the full condition only is cheap, but admit it only through the forecast.

### 12. Answer-token scoring

- **Pin the system prompt.** Omni's default system prompt versus none must be fixed, and it is part of the prompt hash.
- **Assert prefix identity.** The training sequence's token IDs must equal the evaluation prefix's IDs plus exactly one answer token. Check that the chat template inserts nothing different between train and eval.
- **Frozen-row interpretation.** The frozen model's NLL partly measures letter bias toward "A". Label the frozen row descriptive. The primary trained-versus-trained contrast is unaffected.

### 13. Text inconsistencies

- **Adapter count.** "Three matched seed17 adapters" should read: 9 adapters (3 arms × 3 folds) for the three-fold route, or 3 for fold0-only.
- **Undefined fallback triggers.** "Finish original NormLens study" has no compute bound or definition of done. Specify it, and route all three infeasibility triggers to it:
  - data infeasible at about hour 4
  - gate fail at hour 10
  - fold0 does not fit
- **"Approved cap" is undefined.** Until it is recorded at approval, the route rule cannot run mechanically. List it as an approval-blocking field, alongside the GPU model, VRAM and count.

---

## Not raised again (accepted as fixed)

Three folds versus more, bootstrap labelled descriptive, the magnitude-confound boundary, matching clean replay, the LoRA allowlist, keeping the raw CSV out of core, and the norm-only and no-transcript conditions being core.
