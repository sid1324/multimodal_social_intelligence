# Corrected Experimental Plan: Restored Study (Review Iteration)

**Status of evidence.** The only completed result is the seed-17, single-run NormLens NLL comparison: H-T vs B1 −0.024 [−0.043, −0.006], and H-T vs H-R −0.022 [−0.038, −0.006]. That run trained on NormBank+NormLens only. All other items below are future experiments. No curriculum, VideoNorms, or EgoNormia evidence exists under this design.

---

## 0. Silent substitutions to disclose

| # | Original | Current | Required handling |
|---|---|---|---|
| S1 | Qwen3-VL-8B backbone | Qwen3.5-9B | State that H1 tests the ordering claim **on Qwen3.5-9B**. It does not replicate the original backbone result. |
| S2 | H1 primary = Ego joint action+justification accuracy | Midterm primary = NormLens vote NLL | Each hypothesis keeps its own primary. NormLens NLL cannot be evidence for ordering. Ego accuracy cannot replace the regularizer's primary. |
| S3 | Training = NB→NL→VN | Trainer = NB+NL, no video | Regularizer evidence covers NB+NL training only. Do not claim it holds inside the curriculum unless that is tested (T4). |
| S4 | VideoNorms = video+audio | 8-frame sheet + dataset transcript | Name the input "frame-sheet + transcript". Never call it video or audiovisual. Ego eval is frame-sheet only, so this input mismatch must be disclosed. |
| S5 | "Equal budget" | Undefined | Equal budget means identical example multiset, identical optimizer steps, and one global LR schedule. "Equal epochs per source" does not qualify. |
| S6 | "Semantic targeting" | Equal-cardinality random control only | That control supports only "this selector beats equal-cardinality random". Semantic claims require T3. |
| S7 | Zero-shot Ego | Possible prior exposure unknown | Ego is never used for training, checkpoint selection, prompt tuning, or hyperparameters. Any prior Ego evaluation must be disclosed. |

---

## 1. Hypotheses and arm matrix

### H1 — Curriculum ordering (original claim, restated per S1)
On Qwen3.5-9B, clean SFT ordered NormBank → NormLens → VideoNorms-train achieves higher zero-shot EgoNormia joint action-and-justification accuracy than an unordered mixture of the identical examples under identical steps and schedule.

### H2 — Regularizer (implemented method, original setting)
In NB+NL training, targeted source-readout endpoint regularization yields lower NormLens conditional vote NLL than:
- **H2a:** clean SFT (B1).
- **H2b:** matched-cardinality random support (H-R).

The method is fixed: layer 19, mean-over-head, top-25%, value-excluded FA and Delta endpoints, η = 0.5, single site, clean/perturbed CE, live gradients. The test is hierarchical: H2b is tested only if H2a passes.

### H2-sem — Semantic targeting (secondary)
H-T beats a random-support control matched on perturbation strength, not just on cardinality.

### Arm matrix (pre-declared; tiers are run in full or not at all)

| Tier | Arms | Seeds | New runs | Purpose |
|---|---|---|---|---|
| T0 | Base Qwen3.5-9B, inference only | — | 0 train | Zero-shot reference for Ego, VN-test, NL |
| **T1** | B1, H-T, H-R on NB+NL | 29, 43 (17 exists) | 6 | H2 confirmatory replication |
| **T2** | Mixture, Curriculum (clean SFT, NB+NL+VN-train) | 17, 29, 43 | 6 | H1 primary |
| T3 | Strength-matched random H-Rₛ (NB+NL) | 17, 29, 43 | 3 | H2-sem |
| T3 | Reverse curriculum VN→NL→NB | 17, 29, 43 | 3 | Separates "progressive order" from "any sequential order / recency of VN" |
| T4 | Source-alone NB/NL/VN; H-T inside curriculum; FA-only ablation; HWP baseline | 17 first | ≥6 | Original source controls, interaction (S3), technical distinction, closest-prior comparison |

**Minimum sufficient design = T0 + T1 + T2 (12 training runs).**

**Notes on T2:**
- Forgetting needs no extra arms. Evaluate the curriculum's stage-1/2/3 checkpoints on NB-dev, NL-test, and VN-test.
- Source-alone arms (T4) remain the original controls. If they are not run, report "source contribution untested".

**Notes on T3:**
- H-Rₛ samples random visual positions so that excluded attention mass (or logged endpoint-shift norm, ‖e_excl − e_full‖) matches H-T per batch.
- Cardinality, η, and site stay unchanged.
- Log perturbation magnitude in **all** regularized arms, including T1.

### Protocol freeze (before any training; hash the files)

**VideoNorms split.**
- Union-find over canonical source IDs, parent directories, and the two-upload parent. Add visual-overlap edges from the 8-frame caches.
- Assign whole components to train or test, stratified by label rate. Use a fixed seed and a ~25% test share.
- Benchmark rows in train components are excluded from evaluation. Full-CSV rows in test components are excluded from training.
- Report the component count. Expect very few independent groups.

**Labels.**
- Unit = (item, normalized norm text). Pool votes only within identical normalized norm text, using a soft target when there are ≥2 votes.
- Use EN only. ZH rows are not added as extra samples.
- Evidence annotations are never in inputs.
- Check that transcripts contain no annotator-written text.

**Leakage checks.**
- n-gram and embedding near-duplicate scan of NB/NL/VN norm text against Ego action and justification options.
- Pre-declare a sensitivity analysis that excludes flagged Ego items.

**Budget.**
- Fix per-source subsample sizes. The same examples are used in Mixture, Curriculum, and Reverse.
- Stage lengths are proportional to source counts.
- One cosine schedule spans all stages.

**Checkpoint selection.**
- Final checkpoint, or minimum loss on a pre-declared non-Ego dev split. Choose one now.

**Engineering acceptance before launch** (pass/fail on synthetic inputs, not on outcomes):
- VN serializer round-trip.
- No evidence fields in model inputs.
- No Ego files reachable by the trainer.

---

## 2. Priority and compute-feasibility gates

All gates depend only on access, ledger, and time. None depend on results.

**G0 — Access (by hour 6).**
- PSC reachable and allocation ledger read: remaining SU/GPU-h, pending charges, queue limits.
- The historical 200 GPU-h authority is not a balance.
- Alternate compute requires its own ledger check and your explicit authorization.

**G1 — Cost measurement.**
- Per-run cost c_NL comes from seed-17 job logs.
- c_VN comes from a fixed-step timing probe whose loss is not inspected.
- Required budget per tier: R_tier = runs × c × 1.3 (failure margin) + inference.

**G2 — Allocation rule (decided before reading the ledger).**
- If the balance covers T1+T2, launch both and run them in parallel where possible.
- If it covers exactly one of them, complete that one at all three seeds. Do not run both partially.
- **Choosing which one is your call and must be recorded before the ledger is read.** I recommend T2. The original objective has zero evidence, while H2 already has a single-seed result. Choosing T1 would repeat substitution S2 at the level of the whole study.
- T3, then T4, run only with surplus, in the listed order, each in full.

**G3 — Time.**
- A tier launches only if measured runtime × (runs ÷ parallel GPUs) + queue estimate finishes by hour 30.
- Otherwise the tier is recorded as "not run (time)".
- A tier that is partially completed due to failure is reported as **exploratory**, never confirmatory.

**Prohibited:**
- Early stopping on test metrics.
- Dropping seeds or arms after seeing results.
- Adding arms only to the proposed condition.
- Re-running failed seeds selectively. Reruns are allowed for technical failure only, and must be logged.

---

## 3. Primary metrics and uncertainty

### H1
- **Primary:** Ego joint accuracy (action and justification both correct), Curriculum − Mixture.
- **Estimate:** per-item difference averaged over seeds 17/29/43.
- **Inference:** paired cluster bootstrap (2,000 replicates, frozen RNG seed) over Ego source-video groups. The grouping key is frozen before evaluation.
- **Report:** per-seed estimates and the between-seed SD.
- **Pre-declared support criterion:** pooled 95% CI excludes 0 **and** all three seeds have the same sign. With n = 3, seed-level generalization is weak; state this explicitly.

### H2
- **Primary:** NormLens conditional vote NLL, using the frozen scorer (2,000 replicates, seed 20261021, image-group bootstrap).
- **Gatekeeping:** H2a must pass before H2b is tested.
- **Pooled analysis:** three seeds, as originally intended.
- **Mandatory sensitivity analysis:** fresh seeds 29+43 only. Seed 17 was observed before continuation was decided, so it carries selection bias. Support requires the fresh-only analysis to agree in sign.

### Secondary diagnostics (Holm-adjusted within each family; never promoted to primary)
- Ego action accuracy and justification accuracy separately.
- NL hard-label accuracy, Wrong/Okay accuracy, Impossible-prediction rate. These test the seed-17 pattern where Wrong/Okay fell and Impossible rose.
- VN-test balanced accuracy/AUROC with source-component clusters. With so few components, bootstrap CIs are unreliable; report descriptively, and optionally add a wild-cluster bootstrap.
- Forgetting: (score at end of stage) − (final score), per source.
- IoU exactly as defined in the original proposal. If its target annotations are unavailable on the eval set, report "not measurable" rather than redefining it.
- Perturbation magnitude, H-T vs H-R.

### Disclosure
- Prior exposure of NL test and any Ego exposure.
- Leakage-flag sensitivity results.
- Input mismatch (S4).

---

## 4. Novelty: undermined vs still testable

### Undermined by existing evidence
1. **"Training-time perturbation of visual attention to improve grounding is new."** Defeated by HWP (Wang et al., Findings ACL 2026).
2. **"Transfer to a newer backbone or new datasets is a contribution."** Insufficient by your own audit criterion.
3. **"The gain reflects improved contextual norm discrimination or causal grounding."** Undermined by seed-17 diagnostics: Wrong/Okay accuracy fell from 76.47% to 74.87%, and the Impossible rate rose from 11.23% to 14.97%. This is a scope limitation found in your own data, not prior art.
4. **"Semantic targeting."** Not refuted, but unsupported until H2-sem (T3) is run.

### Still testable, with no verdict issued
5. **The narrower mechanism.** Source-selected, value-excluded endpoint mixing that includes the recurrent Delta pathway. This needs:
   - A written mathematical contrast with HWP: positions vs heads, endpoint replacement vs multiplicative noise, no token re-weighting.
   - The remaining literature search.
   - Ideally the FA-only ablation and an HWP baseline (T4).

   Without these, the distinction is descriptive only.
6. **Curriculum ordering on these sources.** This is empirical (H1). Curriculum-learning prior art has **not** been audited, so no novelty statement is permissible for it yet.

---

## 5. If compute never becomes available

**Can be stated:**
- Data integrity: 576 videos decoded; 542/542 benchmark rows mapped; overlap and grouping structure documented.
- The seed-17 NL NLL result reproduces under the frozen manifest and scorer. It is a single seed, NB+NL only, and on a previously exposed test set.
- Its accompanying diagnostics argue against a discrimination or grounding interpretation.
- HWP defeats the broad novelty framing.
- The frozen protocol, split, label mapping, and leakage audit are reusable deliverables.

**Cannot be stated:**
- Seed robustness.
- Any curriculum-ordering effect. H1 would be entirely untested.
- Ego transfer.
- Semantic targeting.
- Benefit within VideoNorms training.
- Superiority over close prior methods.

**Decision:**
- **Utility: publication NO-GO, because the required evidence is absent.** This is explicitly not evidence of zero effect.
- **Novelty:** unresolved. A narrow mechanistic distinction remains a hypothesis pending the written comparison.
- The course report should present H1 and H2 as preregistered, unexecuted designs, with the seed-17 result clearly labeled historical and exploratory.