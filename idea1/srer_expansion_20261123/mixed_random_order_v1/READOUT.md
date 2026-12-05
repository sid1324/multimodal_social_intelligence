> **Historical record — updated distribution December 5, 2026.** See the [current results index](../../RESULTS_INDEX.md). The final matched918-item primary evaluation is complete (49.02% baseline,50.44% randomSRER; +1.42pp,95%CI[-0.65,3.42]); its secondary endpoints are incomplete. Earlier pending/running statements and spending limits below describe their dated checkpoints, not live state.

# Evidence available for the paper

The completed studies support an evaluation-confound finding and several bounded empirical observations. They do not yet establish that random SRER improves on the strongest matched mixed-SFT baseline. No scientific training has started for the newly proposed randomized-label comparison.

## Strongest existing evidence

On the same 518 Screen-B EgoNormia items, B1 joint accuracy is 37.45% with native 1,024-token free generation versus 24.52% with sequential option scoring. The difference is +12.93 percentage points, with the registered three-contrast 98.33% interval [6.33,19.31]. This supports a substantial answer-procedure effect; it does not by itself identify its cause.

Random SRER reaches 38.80% with sequential scoring and 41.89% with joint scoring. Relative to B1 free generation, those differences are +1.35 points [-4.47,7.13] and +4.44 points [-1.15,9.98], respectively. Neither interval excludes zero. The earlier 14–17-point advantage against B1's scored mode must not be presented as superiority over its best tested mode.

The existing mixed-SFT checkpoint reaches 39.19% under both sequential and joint scoring on Screen-B. Random SRER's joint-scoring difference is +2.70 points, with the four-contrast 98.75% interval [-2.16,7.62]. That comparison also differs in training recipe and exposure, so it is not a clean regularizer ablation.

In the earlier three-seed curriculum comparison, mixed SFT outperformed ordered curriculum on Ego joint accuracy for each seed: 38.5 vs33.5, 33.0 vs27.25, and39.5 vs35.25 percent. These are the original400-item cohort, not Screen-B. The mean difference was5 points in favor of mixture. This motivates using mixed SFT as the baseline for a new matched experiment, rather than treating B1 as the strongest baseline.

All these evaluation cohorts have been explored. A revised recipe evaluated on them is a replication/screening result, not untouched confirmation. Three seeds would not make all item-seed observations independent, and two seeds give particularly weak information about training variability.

## New training-data audit

B1 used fixed semantic class letters, not EgoNormia numbered action positions. Its recorded261-update seed17 schedule contains4,185 NormBank and4,185 NormLens presentations. Mean soft-vote class masses:

| Data | First class | Second class | Third class |
|---|---:|---:|---:|
| B1 NormBank (D/E/F) |44.77%|36.68%|18.55%|
| B1 NormLens (A/B/C) |23.94%|34.74%|41.32%|

B1 did not train on VideoNorms. The original mixed schedule has different NormBank exposure, and VideoNorms has72.33% adherence vote mass. Thus there is class imbalance, but no universal majority-first-label pattern in B1. These counts do not explain its94% action-option1 preference under Ego option scoring. Do not call the original training wrong on this evidence.

The proposed new protocol randomizes semantic definitions among the existing answer letters, and remaps the entire soft-vote vector. It changes the training serialization in BOTH arms. Existing unshuffled checkpoints are supporting evidence only. CPU checks verified all2/3-class permutations, deterministic presentation keys, exact target restoration, and joint-matrix index restoration across all five evaluation positions including None.

## New technical checks

The successful Modal profile serialized all3,970 selected training inputs and completed disposable clean and eta=.5 random-SRER updates for representative and longest inputs from all three sources. Peak memory was approximately19.04GiB. This was a feasibility probe, not750-update training, and it does not substitute for accumulated-batch, eta-zero gradient, resume, paired initialization, or full-workload admission checks. The profile app was verified stopped.

Four earlier setup failures were preserved: an excluded macOS metadata file in the manifest, a Python stdlib filename collision, missing original provenance in the staged tree, and omission of the required eta=.5 validation capability. The last was fixed using the original artifacts and unchanged validation predicates; the guard was not bypassed.

A separate native candidate-batching probe tested eight prompts from four already-exposed examples. It failed the prospectively fixed0.001 log-score tolerance in all eight prompts and changed the preferred option once. Total timed execution was8.14 seconds batched versus7.03 seconds serial. Reject this optimization. This is not a vLLM benchmark or a general claim that batching cannot work.

## Feasibility and current decision

Caps authorized before the pending question: $180 overall, $90 Modal, inclusive of prior attempts. The earlier completed studies conservatively reserve$119.20 overall/$59.20 Modal. Reservations are not actual invoices.

The verified518-item scoring run took2,862.52 seconds. Extrapolating that measured speed to918items ×5rotations ×4new models gives28.18 GPU-hours and approximately$71.12 for the primary evaluation alone. This is a projection including startup, not a guaranteed invoice. Training and secondary tests add cost. The full new experiment is not admitted under the current paid-compute budget.

The fixed scientific protocol and analysis code are prepared; the analyzer rejects incomplete cohorts. No significance-driven tuning, cohort changes, permutation reductions, or replacement of the matched controls is authorized. A larger primary-only budget/scope revision has been asked asynchronously and is not presumed approved. An isolated NCSA technical fallback is being staged within existing authorized allocations; it must be verified and inspected live before any submission.

## Claim boundary

A defensible present claim is that apparent regularizer gains are sensitive to the answer procedure and baseline choice, with a documented training-class and position-bias audit. Random SRER remains a candidate regularizer. Superiority over randomized-label mixed SFT, a targeting mechanism, seed robustness, and novelty are not established. A null or uncertain result would not prove that the mechanism is absent.


## Final matched primary result — November 28, 2026
All 918 EgoNormia items (711 source groups) completed for each arm with the frozen five-cyclic-permutation joint probability scoring. Seed17 only, 750 updates each, same randomized-label mixed-SFT recipe; treatment adds original random SRER. AWS/Modal L40S shards passed fixed cross-provider score parity before launch; no Colab L4 results pooled. All 1,836 records, adapter/source/cohort identities and backup hashes admitted before gold scoring.

Baseline:450/918 (49.02%). Random SRER:463/918 (50.44%). Difference:+1.42 percentage points; paired source-cluster bootstrap95%CI[-0.65,+3.42] points (20,000 draws). Random wins53 / baseline wins40 discordant items. Positive estimate, not statistically significant; no established additive efficacy, seed robustness, mechanism or novelty. Exposed evaluation cohorts: replication only. Secondary final-pair generation, NormLens and VideoNorms endpoints remain incomplete.

Modal evaluation GPUs stopped; AWS automatic shutdown initiated after final archive verification (console Stopping). Results:final_eval_colab_v1/final_primary_results.json.
