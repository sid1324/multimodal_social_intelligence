# Final review (round 3 of 3): VideoNorms plan, revision 3

## Readiness verdict

**Ready for the user's go/no-go decision once the small text fixes below are made.** I found no remaining scientific blocker.

The design is now internally coherent in these areas:
- **Leakage controls:** admission before union before split, count-only balancing, per-fold views, and sealed test scoring.
- **Operator:** single-row partial readout attenuation with native normalization.
- **Controls:** matched SFT replay.
- **Fallback and route selection:** bounded, and decided by runtime only.

The plan correctly treats the following as unverified and gated:
- media completeness, audio streams and timing;
- whether the 4096-token budget fits;
- whether the split minimums are feasible;
- GPU throughput, VRAM and the 24 GPU-hour ceiling.

Nothing in the plan claims GPU or media runtime has been verified, and that framing should be kept.

The remaining issues are clarifications. Each one would otherwise force an operator to improvise a decision at runtime. None changes the scope.

## Residual fixes (plan defects)

1. **Define sealing per fold and role.**
   - **The contradiction:** the plan says test outputs, "including frozen-model outputs", are never joined to labels until unlock. Yet per-fold dev calibration and the epoch dev curves join frozen and trained outputs to labels on dev rows. In three-fold cross-validation, those dev rows are another fold's test rows.
   - **Fix:** state that labels may be joined only inside automated dev jobs, for checkpoint selection and the bias b.
   - Dev metrics, b values and curves are written to sealed files that nobody inspects until the scorer unlock.
   - The post-fold0 reforecast reads only runtime and status logs.
   - Publishing the dev curves happens after unlock.

2. **Make GPU-hour accounting explicit.**
   - The hour-10 and post-fold0 forecasts must fit within: approved cap − GPU-hours already consumed − 2 GPU-h fallback reservation.
   - State whether the fallback may still run after a failure that occurs past the gate. Recommendation: yes, if it starts by hour 32 and its forecast still fits. Otherwise state that the reservation is released once the route is chosen.

3. **Define the "job" unit.** The global retry reserve equals the longest single job, and each job is checked against scheduler wall-time limits. Pin a job as one unit of work, for example one (fold, arm) training run or one (fold, arm, condition-set) inference run. Otherwise the reserve size is ambiguous.

4. **Resolve the conflict between fixed 1 fps and the frame limits.**
   - Clips longer than 32 s cannot be sampled at 1 fps with at most 32 frames. Clips shorter than 2 s cannot meet the 2-frame minimum at 1 fps.
   - Predeclare one rule. Either:
     - (a) accept the native utility's reduced effective fps, record it, and assert it matches the TMRoPE metadata; or
     - (b) exclude such clips at admission.
   - Either way, the rule is applied label-blind before the split.
   - Also name the field that supplies "annotation segment length". If the benchmark has no such field, predeclare the fallback check: container-declared duration versus decoded stream duration.

5. **Pin the native attention backend (SDPA or FlashAttention-2).**
   - FlashAttention-2 does not run in FP32, so the FP32 tiny-model "mixed-backend parity" test cannot use it.
   - State which backend each test uses:
     - FP32 tests: SDPA or eager.
     - The launch backend: checked only by the BF16 tolerance tests.
   - State that all arms train and evaluate on that single pinned backend.

6. **State the effective operator explicitly.**
   - In the correction term, W must be the effective adapted o_proj: base plus LoRA delta, with bias excluded because it cancels in the mix.
   - V and the reconstructed query and keys must include the q/k/v LoRA deltas and M-RoPE.
   - The tiny-model tests should include a nonzero LoRA state. With zero-initialized adapters, an omitted delta would go undetected.

7. **Set the use_audio_in_video rule per condition.**
   - The flag is True only for conditions that contain both video and audio.
   - The "processor/model mismatch is a hard failure" rule applies per condition. Removal conditions intentionally set the flag to False on both sides.

8. **Make the potency and parity checks precisely executable.**
   - **"Selected-row displacement":** define it as a metric, for example the relative L2 of the post-o_proj row change at the intervention site.
   - **"Ten times reconstruction error on the median fixture":** define it, for example: median over the 48 item-site pairs of |Δp_binary| must exceed 10 × the maximum |p_fused − p_eager| over the same pairs.
   - **Real BF16 gradient-parity fixture:** fix its sequence length so the eager reference fits in memory.
   - **Hardware:** gates 2–5 must pass on the actual launch hardware and software image. An A100 substitution therefore reruns the numerical gates, not only profiling.

9. **Fully specify the dev-carve search, mirroring the outer search.**
   - Specify the seed, number of candidates, objective (relative deviation from 20% for each language-by-label cell) and tie-break.
   - Add a rule for a union group that spans both languages. Recommendation: count it toward both languages' group minimums and report it; never split it.

10. **Scope the frozen inference.**
    - On the fold0-only route, frozen inference covers only fold0's test rows (all six conditions) and dev rows (full input), and the forecast should reflect that.
    - State that per-epoch dev passes use full inputs only.

## Factual prerequisites (appropriately left for approval or pilot, not plan defects)

These are already flagged as unknowns:
- **Media:**
  - archive availability, hashes and extraction;
  - audio-stream presence;
  - the decoded clip-length distribution, and therefore the true admitted pool under the 4096-token budget.
- **Split feasibility:** whether the minimums hold after unioning. Chinese violations (46 across 9 sources) are the binding cell; infeasibility correctly triggers the stop.
- **Software:** pinned Transformers/PEFT/processor versions, exact argument names, odd-frame handling, and audio-chunk interleaving.
- **Model internals:** the 28-layer, 28-query-head, 4-KV-head configuration still needs revalidation against the pinned release, and the tiny random-init configuration must be constructible.
- **Hardware and compute:**
  - H100 80GB availability;
  - measured per-microbatch seconds and peak VRAM;
  - whether eager-reference passes fit on the longest inputs.
- **Approval facts:** the GPU-hour cap (24 is proposed only), deadline and timezone, final rubric, and allowed concurrency.
- **Fallback:** whether the existing NormLens seed17 artifacts can be verified, and the fallback's own forecast.
- **Science:** whether targeted perturbation reaches the KL floor. A clean failure here is a legitimate outcome, not a defect.

## Final execution checklist

**Before approval (CPU only, no GPU)**
1. Apply fixes 1–10 as textual amendments. Log them in the disposition file as pre-run clarifications.
2. User records:
   - host and allocation, GPU model, VRAM and count, concurrency;
   - GPU-hour cap and the 2 GPU-h fallback reservation;
   - deadline and timezone, and the rubric.
3. User explicitly approves:
   - the route rule (three folds versus fold0, selected on runtime only);
   - all stop rules;
   - the fallback;
   - the single global retry;
   - unattended execution.

   Without fresh compute authorization, remain at CPU preparation.

**Hours 0–4 (data)**

4. Download into isolated directories. Hash, then extract safely. Map all clip paths.
5. Decode every clip label-blind. Apply the admission rules, including the fix-4 rule. Log exclusions by reason, language, label and source.
6. Compute processor sequence lengths and apply the 4096-token admission. Run hashing and fingerprint matching, and record manual duplicate decisions label-blind. Union the groups.
7. Run the outer and dev searches. Check the minimums and stop if they are infeasible. Save the manifests, counts and hashes. Write the scorer and seal the test labels.

**Hours 4–10 (port and gates)**

8. **Gate 1:** pin versions and inspect the attention source. Assert the trainable-parameter allowlist and that the model is Thinker-only.
9. **Gate 2:** run the tiny-model operator, GQA, LoRA, checkpoint, bypass and replay tests at the fixed tolerances.
10. **Gate 3:** run the real label-blind media pilot:
    - token, timestamp and interleaving assertions;
    - disjoint index sets;
    - A/B single-token check at the pinned assistant prefix;
    - save/reload parity.
11. **Gate 4:** on the 16-example by 3-site potency fixture, check KL and displacement against the fixed thresholds.
12. **Gate 5:** profile with dummy labels and forecast with the ×1.30 margin plus the one-job reserve, against the cap minus consumption minus the fallback reservation and the hour-32 deadline.
13. Proceed only with five recorded PASS results. Otherwise switch to the fallback or stop. Choose the route on runtime only.

**Hours 10–32 (route)**

14. Run frozen inference and support acquisition. Each fold gets an immutable cache view containing only its training IDs.
15. Run fold0 SFT, targeted and random (seed17). Use sealed dev selection and calibration, then all six test conditions, written hashed and unscored.
16. Run the label-blind reforecast from runtimes only. Then continue the remaining folds or formally abandon them before any unsealing.
17. Allow at most one identical retry for transient IO or preemption failures. Numerical, alignment, identity or leakage failures stop the affected branch.

**Hour 32 onward**

18. Stop new jobs. Record route status. Unlock the scorer.
19. Score the primary endpoint (targeted − random, full-input binary NLL), the secondary (targeted − SFT), the baselines, modality penalties and the bootstrap. Apply the prewritten claim rule.
20. Hours 32–42: produce the report, figures, qualitative cases and AI disclosure. Hours 42–50: run the claim, citation and reproducibility audit and submit.
