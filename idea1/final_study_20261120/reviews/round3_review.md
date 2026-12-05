# Review Iteration 3: Prospective Execution Protocol v1

## Verdict

The prior critiques' substantive points are resolved or explicitly disclosed. The H1 matching and schedule definitions are internally consistent, and I checked the arithmetic.

The protocol is **launchable once the small text-level items below are frozen**. None of them requires model outputs. The native runtime and ledger gates are excluded from this review as intended.

## Matching and schedule verification

**Exposure count.** 1,395 + 1,395 + 1,180 = 3,970 examples. Three exposures each gives 11,910 presentations. ✔

**Step count.** Batches are per source and per epoch, with B = 16:

| Source | Batches per epoch | Partial batch |
|---|---|---|
| NormBank | 88 | 3 examples |
| NormLens | 88 | 3 examples |
| VideoNorms | 74 | 12 examples |

That is 250 batches per epoch and 750 steps over three epochs. ✔ No batch straddles sources or epochs.

**Prior B1 (LR × source).** Resolved. Constant LR with no warmup gives every source the same LR scalar. Adam-moment carry-over is correctly disclosed as part of the treatment.

**Prior B2 (estimator and clipping).** Resolved, and more strongly than I proposed. Both arms use identical single-source minibatch contents with a fixed divisor of 16. The per-batch loss function is therefore identical across arms, so clipping differences arise only from parameter state. That is inherent to order, not a composition confound.

**Prior B3 (exposure structure).** Resolved by identical per-source queues.

**Prior B4 (vote aggregation).** Resolved with soft vote fractions and ties retained.

**VideoNorms counts.** 1,180 + 326 + 369 = 1,875, which matches the stated total. ✔

**Clock.** t0 + 50 h = the stated deadline. Hours 30 and 42 fall at Nov 22 09:34 and 21:34 UTC. ✔

**Gold-event cropping.** Correctly rejected as primary input because it adds oracle localization.

## Launch requirements (remaining blockers)

**L1. The mixture interleaving distribution and RNG are unspecified.**
"Randomly interleaves" needs:
- a defined distribution, e.g. uniform over all arrangements of the 264/264/222 batch queues;
- a namespaced seed stream per training seed.

The synthetic schedule check should then assert three things: an identical batch-hash multiset across arms, three exposures per example, and 750 steps. Without this, the mixture arm is not reproducible.

**L2. Single-native-token verification covers only G/H.**
"Each example has one answer-token target" must also be verified for the NormBank and NormLens label strings under the Qwen3.5-9B tokenizer. If any label spans multiple tokens, the per-example-weight claim fails.

**L3. Paired-tier completion rule.**
The hour-30 and hour-42 rules could leave a seed with only one arm. A truncated curriculum run is also asymmetric, because it loses the VideoNorms stage. Freeze two rules:
- launch both arms of a seed together;
- any arm interrupted before step 750 is reported as not run and excluded from the primary contrast. Its stage checkpoints are diagnostic only.

Also define a "full core tier":
- H1 = 2 arms × 3 seeds;
- H2 = the remaining unrun arm-seed cells after reuse.

**L4. "Valid completed H2 artifacts" is undefined.**
Restate the provenance checklist from prior B9 inside the protocol: code hash, manifest hash, config, base and LoRA-init hash, scorer hash, and seal time. Otherwise reuse eligibility is decided after inspection.

**L5. The H2 support criterion is referenced, not stated.**
"Planned three-seed support criterion" should be written out. State also whether H-T vs H-R is conditional on H-T vs B1 (the prior review's H2a-gates-H2b).

**L6. The bootstrap seed value and CI method are not frozen.**
"Separately namespaced seed stream" needs a concrete value and a named method (e.g. percentile).

**L7. The VideoNorms secondary test set is ambiguous.**
Specify:
- whether held-out NLL and balanced accuracy use the 98 benchmark rows (consensus label) or the 369 full-annotation units (soft targets);
- how consensus ties are scored.

**L8. Transcript provenance.**
Verify that the provided transcripts contain no annotator-written or label-bearing text. Prior B6 raised this, and v1 does not mention it.

## Unsupported claims or scope issues

**U1. The H1 claim scope is overstated.**
H1 is framed as testing "the original ordering hypothesis." Two things limit that:
- There is no reverse-order control.
- The curriculum's last stage (transcript-conditioned binary judgment) immediately precedes evaluation.

A positive result supports only "this NB→NL→VN sequence beats random source-minibatch interleaving of identical batches on Qwen3.5-9B." It does not show that progression is the cause. Write this limit into the protocol now; it is a launch item because it is cheap.

The source-minibatch mixture is also narrower than a conventional mixed-batch "unordered mixture." This is disclosed, but the claim wording should carry it.

**U2. The image-use controls are required for an interpretation but not scheduled.**
v1 says same-model norm-only and transcript-only inference controls are needed for that interpretation. Either schedule them with a budget, or state that the VideoNorms image-use interpretation is untested.

**U3. Language strata are effectively all descriptive.**
With 7 test groups across two languages, at most one language can reach 5 groups. Report the per-language group counts now and state the consequence.

**U4. "Constant LR removes source-dependent LR exposure."**
This is true only for the scalar LR. Rephrase it so it is not read as equalizing effective step size; Adam state differs by order, as v1 itself acknowledges.

Not issues: the backbone change, H-T exclusion from the curriculum, the omitted source-alone and reverse-order controls, and the frame-sheet representation. All are disclosed rather than silently dropped.

## Optional publication-strength controls (not launch blockers)

- Reverse-order and source-alone arms. These are needed for a progression or attribution claim.
- A mixed-source-batch mixture arm, to show the result does not depend on the batch estimator.
- An Ego vs VideoNorms sheet-geometry match check, or disclosure of the difference.
- A label-blind, merge-only log of the narrative-overlap review.
- Strength-matched H-R through the separate amendment. Without it, no semantic-targeting claim is possible.
- HWP comparison and a Delta-specific control, if a post-normalization mixing distinction is to be argued.

## Bottom line

Freeze L1–L8 and the U1 claim wording. Then the H1 contrast is a clean, objective-matched test of a narrowly stated sequence effect, and H2 is unchanged from its historical design. Results remain probabilistic evidence on a previously exposed evaluation cohort. Absent controls are reported as incomplete, not as null findings.