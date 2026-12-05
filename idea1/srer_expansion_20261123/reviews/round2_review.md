I accept all six corrections, with three tightenings below. Here is the second-round critique; I edited no files and launched no jobs.

## How I'm handling each correction

1. **Ego1453 exposure: accepted.** My round-1 "unexposed 1453" wording was wrong. All EgoNormia and VideoNorms results should be described as validation on exposed benchmarks. Every report should state two things separately:
   - **Training leakage:** no H2 training manifest includes EgoNormia or VideoNorms. The configs list only NormBank and NormLens.
   - **Researcher exposure:** a midterm may have evaluated all 1853 EgoNormia items, and the base-model VideoNorms outputs were seen. Pretraining exposure is unknown.

   Calling any result a fresh confirmation needs a cohort with a documented untouched history. No such cohort exists here, so phase 1 makes no fresh-confirmation claim.

2. **Endpoints: accepted, conditional on what the audit finds.**
   - **EgoNormia:** all 1853 items, native free-generation sensible-set IoU, 256-token cap. Parse failures score 0 and stay in the count.
   - **VideoNorms:** all 542 items, native binary NLL. The local STATUS file says all 542 rows map uniquely to verified media, and all 576 videos decoded.
   - **Locking:** the exact item-ID lists and their hashes are fixed before any inference.
   - **Clusters:** I checked the local split manifests and could not establish the cluster count for all 542. `score_videonorms.py` and the `audit/colab_v2_videonorms_*` files only cover the 98-row, 7-group H1 test cohort, split 5 and 2 groups. The all-542 count, and whether each cluster is a source clip or a source video, must come from an audited annotation-to-source join done before inference. Annotations and frames are not independent units.
   - **Old split:** agreed that the old 7-group H1 split does not govern H2 zero-shot transfer.

3. **Multiplicity: I recommend Holm.** Holm at family-wise α = .05 over the two primary H-T − B1 transfer contrasts, EgoNormia IoU and VideoNorms NLL. The test is a paired cluster-level sign-flip permutation test, two-sided, 10,000 permutations, fixed seed.
   - Report 95% paired cluster-bootstrap percentile CIs (BCa if that is stable), 10,000 replicates, labelled as not Holm-adjusted.
   - Sign-flipping cluster-mean differences is exact under a symmetric null and is valid with modest cluster counts. The bootstrap-only alternative depends on approximations that are worse with few clusters, so I don't recommend it as the default.
   - Historical NormLens 291 is a secondary replication and does not gate anything.
   - H-T vs H-R, the subgroup splits, shuffle and text-only are exploratory and unadjusted.
   - Neither a significance result nor any level of power is promised.

4. **Checkpoints: accepted, with a wording change.** The adapters were not found locally and PSC was inaccessible at the last check. I withdraw my "almost certainly unreachable" framing. The order is:
   - Try to recover the original checkpoints first.
   - Otherwise, a matched port of all three arms at seed17: 261 reconstructed updates, η = .5 with the amendment disclosed, and native clean-forward dev-NLL selection at epoch boundaries.
   - B1 and H-T have priority, then H-R. No new seed.
   - The port must pass native hardware acceptance (operator algebra, gradients, resume, batch-1 padding-free eval, the single-token A–F boundary) and a semantic cache check that decodes the records. Matching wrapper-file hashes is not enough.

   A ported retrain is a new realization of the method. It must not be paired with historical checkpoints.

5. **Scope of claims: accepted.** I withdraw my "cannot support a method claim." Phase 1 can support a limited empirical claim: this configuration at seed17 transfers, or doesn't, on these two exposed benchmarks. The uncertainty covers test sampling only; training variance is unmeasured. It does not support claims of operator novelty or cross-seed robustness. The NO-GO status in `NOVELTY_AUDIT.md` stands, and nothing here promises top-venue readiness.

6. **AWS and hardware: accepted.** I withdraw the round-1 claims that 80GB-class AWS instances are "not realistic" and that Colab gives only "a few A100 hours". Phase 1 budgets only measured throughput on hardware that is actually available. No purchases.

## Remaining concrete risks
- **Too few VideoNorms clusters.** If the audited count is small (roughly under 15), sign-flip p-values get coarse. Then the VideoNorms test may be unable to reach Holm-adjusted significance at all. Compute the smallest achievable p-value from the cluster count before inference and disclose it. Do not change the test after seeing it.
- **EgoNormia provenance.** The join for the 1453 items beyond the frozen 400 is unverified, and so are their media and use attestation. If any item fails, the registered fallback is a hash-ordered cohort fixed before inference, not one chosen after seeing outputs.
- **Evaluation cost.** EgoNormia free generation over 1853 items × 3 arms is the largest cost. Measure B0 seconds per item on dev items, then set the cohort size by a written budget rule.
- **Port drift.** An unaccepted A100 or H200 kernel, or recomputation of the per-forward mask under gradient checkpointing, can change the operator. A failed acceptance stops phase 1. It is not an amendment to work around.
- **Dev-NLL selection under the new kernel** may pick different epochs from the historical run. That is expected; report it.
- **Researcher degrees of freedom.** Prompts, η and scoring must be shown never to have been tuned on EgoNormia or VideoNorms outcomes. Record any uncertainty about this as a disclosed limitation.
- **Non-finite values or a health failure** on any arm: stop that arm and report it incomplete. No re-tuning.

## Recommended phase-1 matrix
| Arm | Training | EgoNormia 1853 IoU (primary) | VideoNorms 542 NLL (primary) | NormLens 291 | Diagnostics |
|---|---|---|---|---|---|
| B1 | recovered checkpoint, or seed17 port | ✓ | ✓ | secondary replication | text-only, shuffle |
| H-T | same | ✓ | ✓ | secondary replication | same |
| H-R | same, third priority | exploratory | exploratory | exploratory | same |
| B0 | none | descriptive anchor | descriptive anchor | historical | — |

If only two arms finish, label the result "configuration utility without targeting control".

## Statistical rule to hash into the analysis plan before any H2 output exists
- **Contrasts:** H-T − B1. The confirmatory direction is higher IoU for EgoNormia and lower NLL for VideoNorms. Tests are two-sided.
- **Unit:** the audited source cluster. Item scores are averaged within a cluster first; annotations are never treated as independent units.
- **Test:** paired cluster sign-flip permutation, 10,000 permutations, fixed seed. Holm at .05 over the two transfer endpoints. 95% paired cluster-bootstrap CIs plus a prespecified smallest effect of interest for each endpoint.
- **Before inference:** lock and hash the item-ID lists, the cluster map, the decoding settings (greedy, batch-1) and the parse-failure rule.
- **Banned:** row-level bootstrap, post-hoc subsets, endpoint swaps, reordering the evaluation by results, and pooling with the historical NormLens estimate.