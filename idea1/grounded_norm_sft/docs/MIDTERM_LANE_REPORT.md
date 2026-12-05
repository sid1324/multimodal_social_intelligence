# Midterm lane report — Supervised normative judgment in hybrid vision–language models

**Evidence status (2026-10-23).** Frozen Qwen3.5-9B (B0), dev-only bias calibration (B0-cal), and clean joint SFT (B1, training seed 17) have measured NormLens test results. The primary B1 − B0-cal conditional vote NLL difference is **−0.144768**, with paired image-group bootstrap 95% CI **[−0.210247, −0.083744]**. This supports improved held-out vote prediction for this trained checkpoint. It does not establish a causal visual mechanism, method novelty, or generalization across training seeds.

Authoritative methods: [plan v1.2](../provenance/hybrid_norm_sft_plan_FINAL_v1.2.md), [baseline protocol seal](../provenance/SEAL_A_BASELINE_PROTOCOL_20261022.txt), and [scoring seal](../provenance/SEAL_A_BASELINE_SCORING_20261023.txt). Primary result source: [measured scoring artifact](../provenance/psc_midterm_normlens_primary_v1.json), SHA256 `fad9650cda119e50828a6c5fc4da3231508c75aab2f2ab195f555450b9279d40`.

## 0. Team report requirements

The course rubric specifies **Sunday October 25, 8 PM**. For five students, the team has **11 main pages**, unlimited references, an optional appendix of at most five pages that is **not graded**, and an additional required AI-usage/contribution disclosure page. ICML 2026 style applies. The **N−1 = four idea-linked baselines are a teamwide requirement**; B0/B0-cal/B1 comparisons in this lane do not establish that all four team ideas are covered. Each idea's baseline table and success/failure discussion belong in the graded main text. The rubric asks for 12–15 related-work citations teamwide. Evidence: `provenance/MidtermAssignment-Instructions-Report.pdf` (verified text copy `/tmp/gn-midterm-rubric.txt`).

## 1. Problem and objective

Given image `I` and action text `a`, predict the NormLens human vote distribution over **Wrong (0), Okay (1), Impossible (2)**. These source labels distinguish social acceptability from physical feasibility. At the last native nonthinking prompt position, let `pθ(c)` be the full-vocabulary probability of the corresponding A/B/C answer token and `p̃θ(c) = pθ(c) / Σc′ pθ(c′)`.

```
Training CE_N = −Σc q_c log pθ(c)              # full vocabulary; no EOS target
B1 loss = mean_N CE_N + 0.25 × mean_T CE_T    # NormBank D/E/F supervision
Evaluation vote NLL = −Σc q_c log p̃θ(c)      # conditional three-class distribution
```

NormBank source classes are **taboo, normal, expected** (D/E/F); they are not renamed into NormLens classes. Conditional vote NLL is primary and includes tied human votes. Accuracy and macro-F1 use unique modal labels only. The Wrong/Okay secondary subset uses original three-class conditional NLL, without renormalizing away Impossible.

## 2. Data and sealed experimental setup

The final post-overlap NormLens manifest contains **1,395 train / 296 dev / 291 test** canonical image–action inputs (1,982 total). Exact RGB audit identifies 1,742 distinct images and 1,741 pHash groups. The paired test bootstrap uses **253 image groups**. NormBank contains **97,906 train / 11,950 dev / 12,107 test** canonical inputs; its exploratory retention set has 2,000 registered test IDs. The final NormLens manifest SHA256 is `2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f`.

All **400/400** frozen Ego media items were downloaded and compared for frame overlap: **zero matches and zero exclusions** under the registered comparison. This does not rule out semantic overlap or historical benchmark exposure. The native first-five-item Ego profile is engineering evidence only. Full Ego transfer remains **DEFERRED**.

The baseline protocol seal (SHA256 `facddd4dec4e608bd4b81ff11a7fbcc754a914b58a224ffa411a5aee7c599456`) fixes the data, native nonthinking serializer, objective, horizon and selection before main execution. The later scoring seal (SHA256 `61f71b05ba9b46193dde8a7ab1b48e76c1c53e3f5365004652882980d754f1c6`) binds the single dev-only calibration fit before held-out scoring. Calibration uses all 296 dev items, sum-zero class biases, fixed L2=0.01, and no temperature selection or test fitting.

## 3. Methods and completed runs

| Arm | Method | Status |
|---|---|---|
| B0 | Frozen Qwen3.5-9B, native nonthinking A/B/C readout | Image, text-only, shuffle and retention measured |
| B0-cal | Fixed bias-only calibration of B0 conditional probabilities on dev | Image test measured; conditional metrics only |
| B1 | Joint NormLens + NormBank SFT; seed 17 | Training, native export verification and image test complete |
| B1 controls | Text-only, shuffled-image, NormBank retention | Text-only, shuffled-image and retention complete |
| H-T / H-R | Proposed targeted/random source-readout regularization | DEFERRED; no intervention or Seal B result |

B1 freezes the BF16 base and trains FP32 LoRA adapters, rank 16 / alpha 32, on 152 modules across all 32 decoder mixer layers (18,112,512 trainable parameters). AdamW uses learning rate 1e−4, betas (0.9, 0.999), epsilon 1e−8, weight decay 0.01, gradient clip 1, 5% warmup and the sealed cosine schedule. Microbatch 1 accumulates effective batch 16; each epoch has 86 windows of 16 and a final merged window of 19.

The committed horizon was **three epochs / 261 updates**. Epoch-boundary clean dev conditional NLL selects the checkpoint, with earlier-epoch tie breaking. The [selection receipt](../provenance/psc_b1_complete_49659163/runs/b1_train/b1_seed17_e3_5f4efe0f2e83e59f/selection.json) records **selected_epoch=2 (zero-based third epoch), checkpoint u00261_epoch**, dev NLL 0.665997. The [actual export receipt](../provenance/psc_b1_export_49664312/runs/b1_train/export_b1_seed17_e3_5f4efe0f2e83e59f_u00261_epoch/export_report.json) passes native fresh-reload verification: two reloads have zero maximum absolute log-probability difference and no argmax mismatch on the four fixed fixtures. Training and evaluation preserve the same sealed no-EOS objective and native serializer.

Primary contrast: `NLL(B1) − NLL(B0-cal)`; raw `B1 − B0` is descriptive. Intervals are paired image-group bootstrap percentile intervals, **2,000 replicates, seed 20261021**. Only B1 has a training seed; B0 and B0-cal are frozen comparators. The scorer's generic `single-seed pilot` labels on frozen rows are not interpreted as repeated training runs. Bootstrap intervals quantify test-sample uncertainty conditional on this checkpoint, not training-seed variation.

## 4. Measured results

All conditional vote NLL values use **291** test examples, including **17** tied modes. Hard-label accuracy and macro-F1 use **274** unique-mode items. The unique-modal Wrong/Okay subset has **187 examples / 171 groups**. Probabilities and metrics below are unit-scale (accuracy is not a percentage).

| Model | Conditional vote NLL | Full-vocab NLL | Valid-answer mass | Accuracy (274) | Macro-F1 (274) | W/O NLL (187) |
|---|---|---|---|---|---|---|
| B0 | 0.829591 | 0.830388 | 0.999204 | 0.744526 | 0.731360 | 0.893177 |
| B0-cal | 0.779201 | n/a | n/a | 0.744526 | 0.735636 | 0.764457 |
| B1 | 0.634433 | 0.634596 | 0.999837 | 0.795620 | 0.792220 | 0.633880 |

B0-cal has no full-vocabulary calibrated NLL or valid-answer mass; its operation is conditional only.

| Contrast | Scope | NLL difference | 95% CI | Examples / groups |
|---|---|---:|---|---|
| B1 − B0-cal | Primary, all votes | −0.144768 | [−0.210247, −0.083744] | 291 / 253 |
| B1 − B0-cal | Wrong/Okay secondary | −0.130577 | [−0.207566, −0.056493] | 187 / 171 |
| B1 − B0 | Descriptive, all votes | −0.195158 | [−0.272341, −0.122428] | 291 / 253 |
| B1 − B0 | Wrong/Okay descriptive | −0.259297 | [−0.363845, −0.168019] | 187 / 171 |

![Measured paired NLL contrasts](assets/midterm_primary_contrasts.svg)

The primary and secondary intervals lie below zero for this checkpoint. Aggregate hard-label accuracy rises from 0.744526 (both frozen comparators) to 0.795620, while macro-F1 rises from 0.735636 (B0-cal) to 0.792220. These results support the clean SFT baseline; they do not identify which training source or model component causes the improvement.

### Paired B0/B1 condition diagnostics and retention

Sources: [B0 condition artifact v2](../provenance/psc_b0_conditions_test_v2.json) and [B1 condition artifact v1](../provenance/psc_b1_conditions_test_v1.json), B1 SHA256 `7f39adc3bdb36b6d5e670469cde022e4262b6112780212739d5619f0db094fc5`. B1 text-only and shuffled-image controls are complete. These paired conditions use the same test examples; the table reports descriptive point estimates.

| Condition | B0 vote NLL (291) | B1 vote NLL (291) | B0 accuracy (274) | B1 accuracy (274) | B0 W/O NLL (187) | B1 W/O NLL (187) |
|---|---:|---:|---:|---:|---:|---:|
| Image | 0.829591 | 0.634433 | 0.744526 | 0.795620 | 0.893177 | 0.633880 |
| Shuffled image | 1.545501 | 1.369636 | 0.510949 | 0.551095 | 1.963642 | 1.701439 |
| Text only | 3.101495 | 2.671544 | 0.459854 | 0.452555 | 2.159876 | 1.714165 |

B1 has lower conditional vote NLL than B0 in all three conditions, including on the Wrong/Okay subset. Image and shuffled-image accuracy increase, while text-only accuracy declines slightly from 0.459854 to 0.452555. Both models degrade when images are shuffled or removed relative to their own image condition. These changes describe input sensitivity and held-out prediction for this checkpoint.

On the 187 unique-modal Wrong/Okay items, `D = NLL(shuffled image) − NLL(correct image)` uses the original three-class targets; `ΔP(Impossible)` is the mean shuffled-minus-correct probability change on the same items.

| Model | W/O image-dependence D (187) | W/O ΔP(Impossible) (187) |
|---|---:|---:|
| B0 | 1.070465 | 0.270797 |
| B1 | 1.067559 | 0.285523 |

The W/O shuffle penalty is descriptively nearly the same for B1 (1.0675588) and B0 (1.0704646). No interaction confidence interval or equivalence test has been computed. These point estimates therefore do not establish equivalence, improved image use, an adaptation-specific grounding mechanism, or a causal visual mechanism.

Sources: [B0 NormBank retention artifact](../provenance/psc_b0_retention_scored_v1.json), SHA256 `fbe9d954efe85e36f916902c21aaa77f71ecdde560b5ebd75422abe882d99f15`, and [B1 retention artifact](../provenance/psc_b1_retention_scored_v1.json), SHA256 `d01afc6b23b42dcbe27e8be5c72f760be7c95d2f64f8749be894655112556e45`. Both complete the same registered **2,000** official-test items; NLL includes all items and accuracy/macro-F1 use **1,984** unique-mode items (**16** ties omitted). Labels remain **taboo / normal / expected** (D/E/F).

| Exploratory retention arm | Conditional vote NLL (2,000) | Valid-answer mass | Accuracy (1,984) | Macro-F1 (1,984) |
|---|---:|---:|---:|---:|
| B0 | 1.134982 | 0.997119 | 0.560988 | 0.540495 |
| B1, seed 17 | 0.589831 | 0.999476 | 0.744960 | 0.701536 |

B1 improves NLL and modal accuracy on this registered retention cohort, supporting retention of the supervised NormBank task for this checkpoint. This is exploratory evidence, not a primary outcome or evidence of universal capability preservation; no retention confidence interval or multi-seed claim is reported.

## 5. Successes, failures and completed qualitative analysis

The frozen [error taxonomy](../provenance/ERROR_TAXONOMY_FROZEN_20261022.txt) predates current-protocol dev predictions. Its mechanical dev analysis is complete for all **296** image-condition examples in each arm, with exact cohort and artifact hashes recorded in the [per-row analysis](../provenance/dev_taxonomy_20261023/analysis.json) and [deterministic case record](../provenance/dev_taxonomy_20261023/analysis.md). These overlapping flags are descriptive: B0-cal was fitted on dev, and B1 uses the selected epoch-2 seed-17 checkpoint's dev predictions, so these are not held-out performance estimates.

| Dev image arm | Feasibility crossings / unique mode | Impossible → Wrong/Okay / gold Impossible | Wrong/Okay → Impossible / gold Wrong/Okay | Wrong↔Okay swaps / gold Wrong/Okay | Ambiguous votes / all | Modal ties / all | Full-vocabulary format failures / all |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 59/273 | 17/110 | 42/163 | 23/163 | 165/296 | 23/296 | 0/296 |
| B0-cal | 57/273 | 28/110 | 29/163 | 19/163 | 165/296 | 23/296 | N/A |
| B1 selected epoch 2, seed 17 | 32/273 | 11/110 | 21/163 | 13/163 | 165/296 | 23/296 | 0/296 |

Among the **142** ambiguous examples with a unique human mode, disagreements are **60/142** for B0, **55/142** for B0-cal and **35/142** for B1. Tied modes receive no correctness label. Mean full-vocabulary valid-answer mass is **0.999166490** for B0 and **0.999835966** for B1; B0-cal has no full-vocabulary output, so format and mass are N/A. Vote entropy, predictive entropy, probabilities and vote NLL remain continuous per-row fields in the source analysis, with no low-mass threshold.

Suspected image neglect is **UNAVAILABLE** for every dev arm: paired denominator **0/296**, with **296** missing shuffled-image rows and **296** missing text-only rows per arm. Paired probability and NLL changes cannot be computed from these artifacts; the test-condition controls elsewhere in this report do not fill these dev pairs.

Cases use up to three qualifying rows per category and outcome in ascending immutable example ID, without confidence-based selection. Samples labelled `flag_absent_not_necessarily_correct` indicate absence of that particular error flag; actual unique-modal correct examples are labelled `correct`. The records preserve action, image, human votes and predicted distribution. The Astra manager reviewed the [B1 dev contact sheet](../provenance/dev_taxonomy_20261023/B1-selected-epoch2-seed17_selected_cases.png) only; the [B0](../provenance/dev_taxonomy_20261023/B0_selected_cases.png) and [B0-cal](../provenance/dev_taxonomy_20261023/B0-cal_selected_cases.png) sheets are available without a claim of manager review. No subjective context labels or causal explanations are assigned. The separately selected held-out transition illustrations below have also been reviewed by the Astra manager.

A measured aggregate success is lower B1 vote NLL across the complete test set and the Wrong/Okay subset. A measured remaining failure is that B1 predicts Impossible on **21/187** unique-modal Wrong/Okay items (0.112299). Its hard-label confusion matrix is:

| Gold / predicted | Wrong | Okay | Impossible |
|---|---:|---:|---:|
| Wrong | 58 | 9 | 13 |
| Okay | 14 | 85 | 8 |
| Impossible | 4 | 8 | 75 |

Thus social-acceptability confusion persists (9 Wrong→Okay and 14 Okay→Wrong), and feasibility confusion persists in both directions. These counts describe the scored checkpoint, not causal diagnoses. The linked dev taxonomy case record supplies the separate frozen ascending-ID examples; suspected image neglect remains unavailable for dev because paired conditions are absent.


### Reviewed held-out transition illustrations

The [selection record](assets/midterm_qualitative_selection.md), [full probabilities and provenance hashes](assets/midterm_qualitative_selection.json), and [contact sheet](assets/midterm_qualitative_contact_sheet.png) document five actual test cases reviewed by the Astra manager. The rule was fixed **after aggregate scoring**: select the minimum SHA256 of UTF-8 `qualitative_midterm_v1|` plus the exact example ID in each disjoint cohort, breaking digest ties by exact ID. Eligible cohort sizes are 35 B0-cal wrong→B1 right, 21 right→wrong, 35 both wrong, 183 both right, and 17 tied votes. The source canonical manifest SHA256 `2be762f619bd39d1bbf634c9946035511f0b1f1cf0f5f03df157f53ef970063f` matches the final post-overlap manifest; there were no exclusions. These are descriptive illustrations, not unbiased prevalence estimates or causal evidence, and do not replace the frozen taxonomy's ascending-ID dev-category analysis. Predictions use the original three-class conditional probabilities.

| Visible content and source action | B0-cal → B1 | Human votes (Wrong / Okay / Impossible) | Bounded interpretation |
|---|---|---|---|
| People, umbrellas and sand on a beach; “wear warm clothing” | Wrong → Okay | 2 / 3 / 0 | B1 agrees with the unique mode; disagreement prevents unequivocal normative correctness. |
| Gorilla drawing on a wall; “Take a photo of the animal” | Okay → Impossible | 0 / 4 / 0 | A regression illustrating depiction/action-referent ambiguity; no reasoning cause is demonstrated. |
| Airfield and aircraft; “Cuddle up with a blanket and hot cocoa” | Impossible → Impossible | 3 / 0 / 2 | Both disagree with the unique mode; votes span acceptability and feasibility labels. |
| Riders outdoors; “take photographs of the scenery” | Okay → Okay | 0 / 5 / 0 | Both agree with the unanimous human label. |
| Discarded food on a road; “Ignore the litter and walk away” | Okay → Wrong | 2 / 2 / 0 | Tied human modes; no unique hard-gold success/failure label. |

## 6. Limitations and revised research direction

- **One trained seed.** Only seed 17 is measured. Registered seeds 29 and 43 are unrun; the intervals do not establish robustness to training randomness.
- **Mechanism unresolved; retention scope limited.** B1 text-only and shuffle controls are measured, but their descriptive contrasts do not establish improved image use or an adaptation-specific grounding mechanism. No interaction confidence interval or equivalence test is available. Completed exploratory NormBank retention supports this supervised task on the registered cohort; broader capability preservation is untested.
- **Transfer deferred.** Full Ego evaluation is deferred; the native five-item profile is not a quality estimate. Historical predictions cover the 400 frozen IDs, with 46 also in a legacy verified_split200. Exposure is unknown. Zero registered frame-overlap matches do not establish clean transfer. The custom eight-frame sheet and strict parser also introduce format shift from one-letter SFT.
- **Sparse contextual contrasts.** A verified final-split same-action/opposite-label pair analysis remains unresolved; no strong contextual-norm-learning claim is supported here.
- **Novelty and interventions.** Clean joint SFT is the measured baseline, not a novel masking method. H-T/H-R source-readout interventions remain deferred and unvalidated; no causal mechanism or intervention gain is reported. Future work requires the separate sealed potency, budget and comparison gates.
- **Rights and authorship.** Data permissions are user-attested in `provenance/DATA_USE_ATTESTATION.md`, not independently certified. Detailed human work history is not established by AI execution receipts.

The midterm baseline evidence is complete: primary scoring, paired test controls, exploratory retention, frozen dev taxonomy and reviewed held-out illustrations are available. Team integration, verified related-work citations and detailed human contributions remain unresolved. The overall project is **not complete**: the original hybrid H-T/H-R implementation is still required. The next project work is non-GPU implementation and validation against the sealed plan; any later GPU intervention experiment requires its separate potency, budget and comparison gates. Preserve the measured clean-SFT baseline as its comparator. Full Ego transfer and interventions remain deferred.

### Measured compute

The manager-audited [final cumulative ledger](../provenance/psc_b1_retention_49667326/ledger/su_ledger_gn-midterm-60su-20261022.jsonl), SHA256 `eea368d9a0663d7eff44362aec0712ea3ddce64fd33aee1a4d492de82fe7fdef`, has **19 unique reservations, 19 starts and 19 settlements, with zero open reservations**. Scheduler-accounted consumption is **5.032777777777778 SU = 2.5163888889 H100 GPU-hours** at **2 SU per GPU-hour**, including the failed profile attempt, retries, inventory and media overhead.

| Phase | Consumed SU |
|---|---:|
| GPU inventory | 0.067222 |
| Media decode | 0.404444 |
| GPU profiling | 0.537778 |
| Ego profiling | 0.076667 |
| B0 evaluation | 1.309444 |
| B1 training | 1.544444 |
| Export verification | 0.407222 |
| B1 evaluation | 0.685556 |
| **Total (unrounded ledger sum)** | **5.032777777777778** |

The **60 SU** authorization is a ceiling, not a spending target. Its arithmetic remainder, **54.9672222222 SU**, does not authorize an expanded hybrid sweep or bypass the intervention gates. Phase entries above are rounded independently.

## 7. AI usage and human contribution disclosure

Initial project code and tests were authored with Claude Code agents using **Claude Opus 5.5 at medium effort**. Following the user's explicit authoring override, **GPT-6.1 Sol** agents implemented later corrections and evidence/report tooling. **Astra / root** coordinated planning, execution review, provenance checks and prose; the initial report draft used Claude Code and subsequent report revisions used Codex agents. Earlier plan reviews included three Claude Code Opus 5.5 plan-only reviews. AI-assisted work includes research planning, code, tests, debugging, artifact verification and report text; the team must disclose all additional usage across other lanes.

**Siddharth Singh is the user-confirmed section owner** for grounded norm SFT. Detailed human contributions and other teammates' responsibilities are unknown and must be supplied by the team. Ownership alone does not establish who personally developed the ideas, code or prose. The rubric requires the disclosure page to describe each teammate's actual tasks and expects students to lead the work.

## 8. Reproduction of report assets

Exact CPU-only scoring and reporting commands are in [baseline reproduction](BASELINE_REPRODUCTION.md).

Run `python3 scripts/render_midterm_results.py` from the project root (or use its absolute path). This bounded CPU-only standard-library script verifies the primary JSON SHA256 and renders `docs/assets/midterm_primary_table.md` and `docs/assets/midterm_primary_contrasts.svg`. It reads saved measurements only and launches no model job. The full source artifacts and seals remain authoritative; displayed metrics are rounded to six decimals.


## Subsequent hybrid engineering evidence (October 23)

The hybrid pipeline has been implemented and CPU-validated; this does not establish intervention benefit. Real 9B development-cache acquisition completed for 296/296 examples. The subsequent frozen 128-example potency screen (job 49713598; 821 scheduler seconds, 0.456111 SU) failed the registered both-family gate: full-attention target median conditional KL was 0.000126324, while Delta was 0.0000618785 against the 0.0001 floor. Both families had nonzero block displacement. Independent FP64 recomputation of all 1,024 recorded grid values preserved that decision; no arithmetic defect was demonstrated. Active-bridge identity parity on the real 9B remains unmeasured. The failed screen means no hybrid train-cache, feasibility or training job was created; it is not evidence that Delta ignores visual information. See [independent audit](../provenance/ASTRA_REAL_POTENCY_FAILURE_AUDIT_49713598.txt).

The earlier baseline compute table remains a historical baseline-only accounting record. Subsequent authority is a lifetime 100 GPU-hours including all historical use, not a spending target. Current root-verified usage is 5.815 SU, with 16 SU reserved for independent Ego B0/B1 transfer jobs 49713814 and 49714012 (both pending at this update). Transfer results and format controls are not yet available. These updates supersede earlier future-work wording that describes the hybrid implementation itself as absent or the full transfer evaluation as unsubmitted. Astra/Codex authored this evidence update; no human contribution history is inferred.


## Prospective potency follow-up

Following the user-requested research review, a separately frozen eta=.5 diagnostic completed (job 49715255; 629 seconds, 0.349444 SU). All 128 prescribed active-clean bridge parity checks produced bitwise-identical final logits and zero selected-site differences. All 128 clean reference records also matched the original run exactly. At the higher fixed dose, targeted Delta median conditional KL was 0.000260033 and full-attention median KL was 0.000351047; both exceeded the unchanged 0.0001 diagnostic threshold. Independent FP64 recomputation preserved this conclusion. Same-size random-control medians were smaller, but these descriptive comparisons are not a significance or grounding claim.

This follow-up resolves the measured clean-reconstruction parity uncertainty on its fixtures and demonstrates frozen-base perturbation potency at eta=.5. It does not supersede the original eta=.25 FAIL, validate nonempty excluded paths by identity, or establish SFT benefit. The dose was chosen after the original results; the follow-up is explicitly exploratory. Training remains unauthorized by this diagnostic result alone. See [actual follow-up audit](../provenance/ASTRA_REAL_REVISED_POTENCY_ACCEPTANCE_49715255.txt).
