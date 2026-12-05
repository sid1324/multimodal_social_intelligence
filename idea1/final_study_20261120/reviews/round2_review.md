# Review Iteration 2: Execution Decisions

## Verdict

The decisions are **close to sufficient for a narrowed H1**: on Qwen3.5-9B, does this specific stage order (NB→NL→VN, with VN as frame-sheet plus transcript) beat a mixture of the same examples?

They are **not yet sufficient** to attribute a positive result to ordering itself. Five things are still unspecified, and each one can create or mask an effect:

- learning-rate allocation per source
- the loss denominator
- exposure structure
- VN vote aggregation
- split feasibility

For H2, the design supports H2a (vs B1) and H2b (vs cardinality-matched random). It cannot support semantic targeting while strength matching is blocked.

The blockers below must be resolved before freeze. Resolving them requires no model outputs.

---

## Remaining blockers

### B1. Learning-rate × source confound (most serious)

Under cosine decay with one global schedule:

- The curriculum trains NB at high LR and VN at near-zero LR.
- The mixture gives every source the same average LR.

So the two arms have equal objectives but unequal per-source effective updates. The "ordering" contrast becomes partly a "VN learned weakly at the end" contrast.

**Fix:** use a short linear warmup (≤3% of steps), then **constant LR**. Log per-source LR mass, Σ_t lr_t · w_s · n_s,t, for both arms.

- If cosine is kept anyway, state that ordering is confounded with source-specific LR mass.
- Warmup still falls only on NB in the curriculum. Keep it short and disclose it.

### B2. "Exactly equal objective" needs an explicit estimator

A token-mean over the microbatch makes example weights depend on batch composition. Curriculum batches are single-source; mixture batches are mixed; NB, NL, and VN differ in length and target structure.

**Fix:** freeze the loss as

> L_step = (1/B) Σ_i w_s(i) · ℓ_i

- ℓ_i = mean NLL over **that example's** target tokens.
- B = a constant global batch size.
- w_s = frozen per-source weights, identical across arms.
- Accumulation sums unnormalized microbatch losses, then divides by B.

**Gradient clipping** is also composition-dependent. Either:

- disable it, or
- fix the threshold from a synthetic or NB-only probe and log clip rate per stage and arm.

**Step counts:** make each N_s divisible by B by deterministic hash trimming, so no boundary batch straddles two sources. Otherwise step counts or composition diverge.

Adam moments carrying across stage boundaries are inherent to the treatment. Disclose this rather than fixing it.

### B3. "3 exposures" is ambiguous

- **Curriculum:** NB×3, then NL×3, then VN×3 (stage-blocked).
- **Mixture:** 3 epochs, each a fresh permutation of the union.

Derive per-source permutations from the seed, and build the mixture by **interleaving those same per-source sequences**. Within-source order is then identical across arms, which removes order noise unrelated to the hypothesis.

### B4. VN vote aggregation is undefined

"Native binary target" per (item, exact normalized norm) does not say what happens when duplicate rows disagree. Pre-declare:

- **Training:** vote fraction as a soft target, or majority with ties dropped. Pick one.
- **Test:** ties excluded, with the count reported.

The post-grouping row count, by language and label, determines N_VN and the total budget. Inventory it now.

### B5. A 60/20/20 split may be infeasible

The split must be chosen from the component inventory, not fixed in advance. Building the union-find graph before freeze is allowed because it uses metadata only. Report:

- component count
- size distribution
- language × label-rate per component

Pre-declare:

1. **Giant components:** any component above X% of rows goes to train.
2. **Allocation:** by group count, stratified on language × label rate.
3. **Minimum test groups per language:** below the minimum, that stratum is descriptive only.

With the final checkpoint as primary, VN-dev serves only format and parse checks. Recommend about 70/10/20 by groups, so the scarce groups go to test. Grouped CV within train is an alternative.

**Narrative-overlap review:**

- criteria written first
- performed blind to labels
- every decision logged
- merges only, never splits

Derive separate RNG streams for the split and the bootstrap, even though both use seed 20261120.

### B6. Leakage controls are incomplete

- **Norm-only and transcript-only controls:** specify them as cheap probes (e.g., TF-IDF logistic regression) under grouped CV on train groups. They are not extra LLM runs and never touch test.
- **Ego overlap scan is missing.** Add an n-gram plus embedding near-duplicate scan of NB/NL/VN norms against Ego action and justification options. Pre-declare a sensitivity analysis excluding flagged items.
- **Transcripts:** verify they contain no annotator-written text.

### B7. Representation and recency

**Frame timing.** Check from metadata whether VN norms reference sub-clip timestamps.

- If they do, sample 8 frames uniformly **within the annotated window** instead of clip midpoints. Decide this before freeze.
- If timing is unavailable, disclose it.

**Recency confound.** Ego evaluation has no transcript. The curriculum's final stage is transcript-conditioned binary judgment, immediately before evaluation. Recency of format or modality can therefore move Ego accuracy independently of any "progression" benefit.

Reverse order is not required, but without it, claims must be stated as "this sequence beats mixture," not "progressive ordering helps."

**Sheet geometry.** Confirm the Ego sheet geometry matches the VN sheet, or disclose the difference.

### B8. Ego scoring must neutralize format artifacts

Historical parse rates differed radically, so parse failure can dominate joint accuracy. Pre-declare:

- **Primary:** an unparseable response counts as incorrect.
- **Reporting:** parse rate per arm and seed.
- **Secondary:** a parse-robust score (option log-likelihood or constrained decoding), to separate content from format.

Also:

- Report the number of source-video groups in the 400-item cohort. This is the effective n for the bootstrap.
- Define the 1853-item common cohort from the media inventory before any inference.

Expected 95% CI half-width is roughly ±4–5 pp at n=400. State this as a precision limit.

### B9. Provenance criteria for sealed seed-29/43 artifacts

Write down the validity checklist:

- code hash
- manifest hash
- config
- base and LoRA-init hash
- scorer hash
- seal timestamp predating the continuation

If valid artifacts exist, T1 may cost only scoring. Inventory them before applying the frozen T2-first rule. The rule itself is unchanged.

### B10. Clock definition

Define t0. Also define the rule for runs that cross hour 30: kill and report as "not run (time)", or allow to finish. Technical-failure reruns are logged with cause.

---

## Corrected decision table

| # | Decision | Status | Required change before freeze |
|---|---|---|---|
| 1a | Same multiset; NB 1395 hash-selected; NL 1395; VN train groups; both languages | Keep | Inventory N_VN after B4 aggregation; hash-trim each N_s to a multiple of B |
| 1b | One global LR schedule, no optimizer reset | **Modify** | Short warmup + constant LR; log per-source LR mass; disclose Adam carry-over |
| 1c | "Equal objective" via per-source normalization | **Modify** | Freeze the per-example-mean / constant-B estimator and w_s; define clipping policy; log clip rate |
| 1d | 3 exposures | **Specify** | Stage-blocked epochs vs per-epoch permutation; mixture interleaves identical per-source sequences |
| 1e | Final checkpoint primary | Keep | Stage checkpoints for forgetting diagnostics only |
| 2a | VN group union (IDs, dirs, clips, narrative) | Keep | Pre-written, label-blind, merge-only review; report the component inventory |
| 2b | 60/20/20 split | **Modify** | Split by group count from the inventory; giant-component rule; per-language minimum test groups; prefer ~70/10/20 |
| 2c | Native binary labels, no NL ontology mapping | Keep | Aggregation and tie rule (B4) |
| 2d | Norm-only / transcript-only controls | **Specify** | Grouped-CV probes on train only; add the Ego overlap scan and flagged-item sensitivity |
| 3 | 8-frame sheet + transcript | Keep, name it as such | Timing check; window-based sampling if timestamps exist; disclose transcript absence in Ego and any sheet geometry mismatch |
| 4a | H1 primary: Ego joint accuracy, 400-item cohort, video-group bootstrap, CI>0 and all seeds positive | Keep | Parse failure = wrong; parse-robust secondary; report effective group n; separate RNG streams |
| 4b | 1853 secondary | Keep | Cohort fixed from media inventory before inference |
| 4c | Historical B0/B1 Ego results | Context only | Not evidence for H1 or H2; disclose the parse-rate difference and the 400-item exposure |
| 5a | H2 on NL vote NLL, 3 arms × 3 seeds, 253 image groups | Keep | Provenance checklist (B9); H2a gates H2b |
| 5b | Fresh seed-29/43 sensitivity | Keep | Report as sensitivity, not as a bias correction; seed 17 labeled historical |
| 5c | Strength-matched H-R | **Blocked** | Requires the separate amendment; H2b claims are limited to cardinality-matched random; H2-sem untested |
| 6 | GO / NO-GO | Keep | Add the curriculum-learning literature to the closest-paper audit for H1 |
| 7 | T2 > T1 priority; ledger first; hours 30/42/50 | Keep | Define t0 and the boundary-run rule; inventory sealed T1 artifacts before computing the T1 cost |
| — | Labeling | Keep | "Prospective frozen protocol"; disclose NL, Ego-400, and all-400 exposure |
| — | Source-alone controls | Required for full completion | If omitted: "original proposal incomplete; source contributions untested" |
| — | Reverse order / HWP | Publication controls | If omitted: H1 claim limited to "this sequence vs mixture"; mechanism attribution unsupported |

---

## Supportable claims if everything passes

**H1:** on Qwen3.5-9B, under a constant-LR, objective-matched design, the NB→NL→VN(frame-sheet + transcript) sequence improves zero-shot Ego joint accuracy over a mixture of identical examples.

Not supported by H1:

- that progressive order specifically is the cause
- any claim about audiovisual or native-video learning
- that the source contributions are known

**H2:** the targeted regularizer lowers NL vote NLL versus clean SFT, and versus cardinality-matched random support, on a previously exposed test set.

Not supported by H2:

- that semantic targeting is responsible
- that it works inside the curriculum
- that it outperforms HWP