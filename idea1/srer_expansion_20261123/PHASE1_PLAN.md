# SRER phase 1: single-seed transfer validation

## Authoritative amendment — November24 03:34UTC

The user now requires all three arms B1/H-T/H-R; earlier optional-H-R priorities below are historical. The fixed transfer cohorts are542 VideoNorms and400 EgoNormia, selected before outcomes from verified media availability. The prospective audit/transfer_three_arm_amendment.json supersedes the earlier two-test statistical family: H-T versus B1 and H-T versus H-R on both datasets, four tests with98.75% two-sided source-cluster bootstrap intervals (Bonferroni familyalpha.05). Preserve denominator4 if any cell is incomplete. Other endpoints remain descriptive. See transfer_PROTOCOL.md for exact frozen identities and limitations.

The active deadline is November24 21:40:01UTC, with new inference stopped by18:40:01UTC; the original50-hour phase timing below is superseded. Three-arm mainarray24441732 depends on completed profiles24440571/24441716. AWS fallback instructions supplied to user: oneg6e.2xlarge first, maximum$4/hour displayedprice,12-hour automaticstop; actual L40S native acceptance/profile required before scientific use, no cross-tier training pooling. User has not yet supplied a runninginstance or access; no AWS resources launched by the assistant.

Deadline amendment: user requires completion by November24,2026 at21:40:01UTC (4:40p.m.Eastern), twenty hours from the November24 01:40UTC instruction. The earlier50-hour planning reservations are superseded; see STATUS.md for compressed priorities. Preserve scientific settings and acceptance gates; disclose any unfinished work.

Decision: prioritize independent evaluation data, not additional training seeds. This supersedes the prior curriculum study's experimental priority. No new GPU runs have been launched by this planning review.

## Question and scope
Does the original targeted SRER configuration improve predictions against matched clean training on larger transfer benchmarks? Results concern the fixed trained checkpoints; training-seed variance is deliberately deferred. Significance and publication readiness are outcomes to assess, not promised deliverables.

## Preserve the method
Use seed 17, original eta=0.5 amendment, three epochs / 261 updates, original supervision and epoch-boundary clean-forward development-NLL checkpoint selection. Arms: clean B1, targeted H-T, equal-cardinality random H-R. Do not substitute curriculum checkpoints. Recover original adapters first; if unavailable, retrain all compared arms under one validated hardware/runtime port and keep historical results separate. Prioritize B1 and H-T if resources constrain the third arm, disclosing missing H-R and withholding targeting claims.

Recovered train/dev caches passed original-loader integrity checks (2790 training records and 592 dev records); independent native-input and new-GPU acceptance remain required. Validate operator forward/backward, eta-zero parity, checkpoint restoration and recomputation mask identity before training.

## Evaluation matrix
| Dataset | Target cohort | Endpoint | Role |
|---|---|---|---|
| NormLens | Original 291 examples / 253 image groups | Vote NLL; accuracy and class breakdowns | Already-exposed replication |
| EgoNormia | Full 1853 entries, subject to media and source audit | Original free-generation sensible-set IoU | Primary transfer endpoint |
| VideoNorms | Full 542 benchmark entries, subject to provenance audit | Native binary conditional NLL | Primary transfer endpoint |

Evaluate each available arm on identical inputs, prompts, decoding and hardware. No VideoNorms fine-tuning in this phase. The old curriculum split does not automatically constrain this zero-shot SRER evaluation; audit absence from SRER training and disclose researcher exposure. Neither the Ego remainder nor all of VideoNorms is automatically an untouched test set. Verify grouping; rows, frames and annotator votes are not independent samples. Report English/Chinese and relevant class strata without choosing the winning subset.

## Statistical design to lock before new inference
Primary contrasts are H-T minus B1 on the two transfer endpoints. Use paired resampling of complete source groups, preserving paired predictions and computing the prespecified example-weighted metric. Use 20,000 replicates, analysis RNG seed 20261123, and 97.5% two-sided percentile intervals per endpoint (Bonferroni allocation over two endpoints; approximate family-wise 95% coverage subject to bootstrap validity). Favorable direction: positive IoU difference, negative NLL difference. Publish ordinary 95% intervals alongside adjusted intervals. Small cluster counts or uncertain grouping weaken inference; disclose this and include group-influence sensitivity. No claimed power guarantee from nominal row counts.

NormLens replication, H-T versus H-R, accuracy, class recalls, Wrong/Okay versus Impossible, and language strata are secondary/exploratory. Equal mask counts do not establish equal perturbation strength. Distinguish improved probability scores from improved hard decisions. Report absolute effect sizes and uncertainty, not just significance.

Lock a versioned statistical protocol, exact cohort IDs, source-group map, prompt/tokenization hashes, failure handling and analysis code before inference. Parse failures count as zero IoU under the native contract; technical interruptions resume the same IDs. Invalid probability contracts stop scoring for diagnosis; never silently renormalize or drop failed items. Do not pool partial cohorts or add samples in response to p-values. Fix any smaller fallback cohort using provenance and timing only, before outcome inspection. No new seed runs in phase 1.

## Execution priorities and budget
Another 50-hour window was requested, but its execution start and deadline must be explicitly recorded; the old November 23 deadline is not silently reused. First recover adapters, verify live NCSA access, audit source/media availability and measure throughput on non-test examples. Prefer the two authorized Delta allocations. Existing Colab units may supply useful work; purchase no new units. AWS spending stays within the existing $100 cap; API experiment spending is separate and unauthorized. Do not treat old allocation balances or timing as current guarantees.

Reserve hours 0-8 for recovery, provenance, runtime acceptance and measured budgeting; hours 8-28 for matched training if recovery fails; hours 28-44 for fixed evaluations; hours 44-50 for analysis and reporting. Parallel matched evaluation can overlap training completion if checkpoint-selection identities are fixed. These are planning reservations, not measured completion predictions. Require projected work to fit with a safety margin before committing to the full matrix. If access or acceptance fails, disclose the blocker; never replace SRER with curriculum or change the method to rescue significance.

## Decision at the end
Positive transfer evidence supports further development of this SRER configuration. Mixed effects support only dataset-specific claims. Intervals spanning meaningful benefit and no benefit are inconclusive, not proof of failure. Broad targeting and operator-novelty claims require later strength controls, Delta attenuation ablation and prior-art review. Seed replication is deferred until this inexpensive decision gate justifies it. A significant single-seed result alone is not a publication guarantee.

## Review disposition
Claude Code round 1 supports transfer-first single-seed evaluation and prioritizing H-T versus B1. Corrected its assumptions: checkpoint recovery is unverified, not impossible; remaining Ego1453 are not proven unexposed; cache internal integrity was subsequently verified in existing receipts; new window replaces the old deadline; no unverified AWS pricing claim is adopted. Round 2 accepted these corrections. Detailed reviews are preserved in reviews/. The reviewer proposed cluster sign-flips plus Holm; we do not adopt this as an automatically exact test because training was not randomized across clusters and symmetry/exchangeability is not guaranteed. We retain the explicitly approximate paired cluster-bootstrap intervals and Bonferroni allocation, preserving the example-weighted estimand instead of silently switching to equal cluster weights. The reviewer's rough “under 15 clusters” significance-resolution warning is not a mathematical cutoff; few-cluster uncertainty and exact permutation resolution are distinct issues. Final inferential adequacy depends on the audited cluster structure. No seed-variance runs are included.
