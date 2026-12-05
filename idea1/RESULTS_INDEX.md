# Idea 1: complete experiment index

Updated 2026-12-05; verified scientific evidence through 2026-11-28. This index supersedes old progress statements in archived status documents. No new experiment was run for this repository update.

## Current conclusion

Mixed SFT outperformed the tested ordered curriculum. SRER had favorable historical and short-generation-budget results, but stronger baseline and scoring controls narrowed its advantage. The final matched comparison was **450/918 (49.02%) for mixed SFT versus 463/918 (50.44%) for mixed SFT + random SRER**: **+1.42 percentage points, source-cluster bootstrap 95% CI [-0.65, +3.42]**. This is inconclusive, not evidence of equivalence or a demonstrated novel method.

The final pair uses Qwen3.5-9B, one seed (17), 750 updates, eta=0.5, matched training exposure and randomized semantic labels in both arms. Evaluation uses five cyclic option permutations and joint action/conditional-justification scoring on 918 previously explored EgoNormia items (711 source groups). Neither the item count nor the bootstrap supplies missing training-seed replication. The baseline is already SFT, not the untouched base model.

[Final primary result](srer_expansion_20261123/mixed_random_order_v1/final_eval_colab_v1/final_primary_results.json) · [Statistical audit](srer_expansion_20261123/mixed_random_order_v1/final_eval_colab_v1/statistical_audit.json) · [Historical preregistration and amendments](srer_expansion_20261123/mixed_random_order_v1/PREREGISTRATION.md)

## How to read the results

- B1 = matched clean SFT for the original SRER recipe; H-T = targeted SRER; H-R = random SRER.
- Joint accuracy requires correct action and justification. Sensible-set IoU measures set overlap. Both are higher-is-better but are not interchangeable.
- Conditional vote NLL is lower-is-better and is not accuracy.
- Different cohorts, hardware tiers, training recipes, decoding caps and scoring modes are reported separately.
- Confidence levels differ because the prospectively registered test families differed. Exploratory diagnostics are not promoted to confirmatory endpoints.
- Published JSON files retain aggregate evidence; some per-example sections are omitted from this distribution. The [manifest](research_sync/source_manifest.json) records original and published hashes and omitted fields.

## Completed experiments

| Experiment | Cohort / metric | Result | Interpretation and evidence |
|---|---|---|---|
| Released-model options/description/frame-grid analysis | Model-specific matched EgoNormia intersections: 1,851 Flash; 1,156 Pro; 1,194 GPT-4o | Grid-minus-description joint accuracy +27.1 / +16.2 / +19.0 pp | Released predictions, different models/cohorts; historical description-prompt caveat. [Midterm section](sections/analysis1_section.tex) |
| Human exercise | One participant, 20 items, three stages | Gold agreement 8/20 options; 8/20 description; 9/20 description+frames | Fixed order, feedback and one participant; exploratory. [Human exercise](latex/human_exercise.pdf) |
| Ordered curriculum vs mixed SFT | 400 EgoNormia; seeds 17,29,43 | Curriculum 33.50/27.25/35.25%; mixed 38.50/33.00/39.50%. Means 32.00 vs 37.00%; mixed gain +5.00 pp, 95% CI [2.13,7.94] | All three seeds favor mixing. [Report](final_study_20261120/FINAL_REPORT.md) |
| Curriculum secondary transfer | 98 VideoNorms items, seven source groups; complete A100 tier | Curriculum-minus-mixed mean NLL +0.047306; descriptive 95% CI [0.009730,0.088755] | Lower NLL favors mixed on average; seed29 reverses; small source count and secondary inference. [Evidence](final_study_20261120/audit/colab_v2_videonorms_all7.json) |
| Curriculum retention | NormBank 2,000 + NormLens 291, all seven models | Curriculum-minus-mixed mean accuracy -5.73 pp NormBank / -8.27 pp NormLens | Descriptive retention disadvantage. [Evidence](final_study_20261120/audit/colab_v2_retention_all7.json) |
| Curriculum stage diagnostic | Seed43 reconstructed update528 vs update750 | NLL worsened +0.088012 NormBank / +0.194117 NormLens; accuracy -1.86 / -6.57 pp | Consistent with forgetting; post-hoc one-seed diagnostic, not causal explanation. [Evidence](final_study_20261120/audit/seed43_stage_retention_analysis.json) |
| Historical original SRER | NormLens291, seed17 | NLL B1 .634433 / H-T .610443 / H-R .632882. H-T minus B1 -.023989, 95% CI [-.042919,-.005879] | Favorable within-seed NLL; accuracy gain not established. About80% of summed NLL gain from Impossible examples; Wrong/Okay accuracy fell. [Report](final_study_20261120/FINAL_REPORT.md#verified-historical-regularizer-results) |
| Fresh original SRER replication | NormLens291,253 groups;261 updates,eta.5,seed17 | NLL B1 .626003 / H-T .634821 / H-R .629897 | Historical directional gain did not reproduce; adjusted intervals include zero. [Results](srer_expansion_20261123/replication_normlens_v1/results.json) |
| Original SRER VideoNorms transfer | 542 items,32 groups | NLL B1 .592260 / H-T .596864 / H-R .591074 | No established targeted advantage. [Summary](srer_expansion_20261123/results/descriptive_summary.json) |
| Original SRER Ego transfer | 400 items; sensible-set IoU | B1 .454042 / H-T .480792 / H-R .478292 | Positive point estimates, four-test-adjusted targeted contrasts include zero. [Summary](srer_expansion_20261123/results/descriptive_summary.json) |
| Development replay / calibration | Development296; exposed test291 | A100 dev NLL B1 .666782 / H-T .654864 / H-R .657164; calibrated test .611794/.616408/.614742 | Development benefit persists; calibration does not restore targeted test superiority. Metadata discrepancy resolved; no demonstrated implementation bug. [Analysis](srer_expansion_20261123/development_replay_v1/analysis.json) |
| Additional Ego short-budget evaluation | 1,026 items,727 groups outside original400 groups;256-token outputs | IoU B1 .493746 / H-T .533788 / H-R .538905. H-T gain4.00points; conservative99.375% CI [2.06,6.08]points | Positive pipeline result; targeted not better than random. Prior annotation exposure and source-group provenance limits disclosed. [Results](srer_expansion_20261123/ego_source_disjoint_v1/analysis_v1/results.json) |
| Output-validity audit | Same1,026 short-budget outputs | Valid B1 970 / H-T1016 / H-R1019 | Invalid outputs hit generation cap without terminal answer. Validity changes contribute materially to IoU gain; not causal mediation proof. [Audit](srer_expansion_20261123/validity_audit_v1/results.json) |
| Matched completion control | Separate Modal tier,1,026items;256 vs1,024tokens | B1 IoU .492040→.526966; H-T .535331→.540530; H-R .533869→.545240 | H-T long-budget advantage1.36points has adjusted CI crossingzero. B1 invalid60→5. [Analysis](srer_expansion_20261123/completion_control_v1/analysis.json) |
| Attention spread diagnostic | 32 exposed Ego examples | Normalized entropy B1 .70530 / H-T .70542 / H-R .71266; effective patches99.05/99.87/103.65 | Random has broader measured visual attention but less total visual attention mass; no causal grounding claim. [Analysis](srer_expansion_20261123/modal_attention_v1/analysis/analysis.json) |
| Preserve important evidence, initial | VideoNorms development32,7groups | NLL clean .572482 / preserve .568800 / random .574138 / perturb-important .574399 | Preserve-minus-random interval crosseszero; initial dose matching insufficient. [Analysis](srer_expansion_20261123/preserve_attention_dev_v1/analysis.json) |
| Corrected strength-matched preservation | Same small development scope, separate FP32 diagnostic | Preserve NLL .573529623 / random .573534922; difference -.000005299 | Essentially no gain at fixed tested strength; CI includeszero. Supersedes unmatched inference contrast. [Analysis](srer_expansion_20261123/strength_matched_dev_v2/analysis.json) |
| Image-dependence control | VideoNorms development32 | B1 correct-image NLL .572482; mismatched .606715 | Model uses visual input; not proof of relevant social grounding. [Analysis](srer_expansion_20261123/image_dependence_dev_v1/analysis.json) |
| Temporal event-window diagnostic | 32 cases,uniform/event/random,three checkpoints | B1 NLL .742749/.709344/.709298; H-T .703589/.666460/.676214; H-R .711431/.695735/.666952 | Six adjusted CIs includezero; privileged timing, no consistent event-window advantage. [Analysis](srer_expansion_20261123/videonorms_temporal_v1/analysis.json) |
| Four-arm VideoNorms training pilot | Development64,7groups,one seed,eta.25 | Initial NLL .628798; SFT .778464; random .836682; targeted .759405; preserve .755568 | All trained arms worse than starting checkpoint. Targeted/preserve beat random, not established better than SFT. [Analysis](srer_expansion_20261123/videonorms_training_pilot_v1/analysis.json) |
| Small option-selection screen | Screen-B64 | B1 sequential/joint31.25/37.50%; random43.75/48.44% | Exploratory lead, followed by fullfixed518. |
| Full option-selection factorial | Screen-B518,363groups | B1 sequential24.52/joint27.61%; random38.80/41.89% | Combined gain17.37pp, adjusted99% CI [12.16,22.77], but answer-mode confounded. [Results](srer_expansion_20261123/rapid_screen_v1/screen_b_full_v1/results.json) |
| Targeted checkpoint scoring | Same518 | Targeted sequential29.54/joint32.05% | Random joint exceeds targeted by9.85pp; does not establish strongest-baseline superiority. [Results](srer_expansion_20261123/rapid_screen_v1/targeted_full_b_v1/results.json) |
| Strong mixed-SFT scoring baseline | Same518 | Mixed sequential/joint39.19%; random joint41.89% | Difference2.70pp, adjusted98.75% CI [-2.16,7.62]; recipes not matched. [Results](srer_expansion_20261123/rapid_screen_v1/mixed_full_b_v1_attempt2/results.json) |
| B1 generation control | Same518,1,024-token generation | B1 joint37.45%; random scored joint41.89% | Difference4.44pp, adjusted98.33% CI [-1.15,9.98]; large scored-baseline gap shrinks. [Results](srer_expansion_20261123/rapid_screen_v1/generation_parallel_recovery_v1/results.json) |
| Scoring calibration/length audit | Same518 cachedscores | B1 action-position1 94.2%; random66.6%; all candidate completions2tokens | Not unequal candidate length. Sum-vs-mean affects joint calibration; no rescue of general efficacyclaim. [Audit](srer_expansion_20261123/rapid_screen_v1/scoring_audit_v1/results.json) |
| Option-order diagnostic | 32cases,4rotations,Nonefixed | Strong B1 position sensitivity | Supports full five-position protocol; not a completed518-item permutation audit of alloldmodels. [Results](srer_expansion_20261123/rapid_screen_v1/permutation_v1/results.json) |
| Describe then decide / retrieval | Screen-A32 | Clean7/32; describe sequential6/32,joint7/32; BM25retrieval10/32 | Description negative; retrieval too uncertain. [Results](srer_expansion_20261123/rapid_screen_v1/prompt_tests_v2/results.json) |
| Frame count/offset/ensemble | Screen-A16 | Uniform8joint1/16; uniform16joint1/16; uniform32joint0/16; ensemble1/16 | No robust benefit; tiny scope and fixedpixelbudget. [Results](srer_expansion_20261123/rapid_screen_v1/frame_tests_v1/results.json) |
| Training-label audit | OriginalB1 and mixed schedules | No universal first-label majority; B1 did not train on Ego numbered choices | Class imbalance is not evidence that94% positionbias was directly taught. [Readout](srer_expansion_20261123/mixed_random_order_v1/READOUT.md) |
| Final matched mixed + random SRER | 918items,711groups,one seed,750updates | Baseline49.02%; random50.44%; +1.42pp,95% CI[-.65,3.42]; exactcluster-swap two-sidedp≈.213 | Primary complete; no significant benefit; secondaries incomplete. [Result](srer_expansion_20261123/mixed_random_order_v1/final_eval_colab_v1/final_primary_results.json) |

## Technical attempts and uncompleted hypotheses

Native operator, gradients, runtime identities and resume checks gated execution. A budget-only continuation failure was repaired with an isolated remaining-work accounting change; scientific runner/source stayed unchanged. Interrupted750-update baseline training was exactly resumed from639. Hardware tiers were kept separate; partial H100 and ColabL4 runs were not pooled into the final L40S comparison.

The vLLM probe failed a BF16-input/FP32-LoRA kernel compatibility check. Native candidate batching failed the fixed .001 log-score tolerance in8/8prompts and changedonepreferredoption (8.14sbatched vs7.03sserial). Prefix-cache shortcuts also failed parity. These optimizations were rejected, not silently used in reported scoring. This is not a general negative finding about vLLM or batching.

Earlier source-only/reverse-order full training controls, complete seed17mixture candidate diagnostic, final-pair secondary generation/NormLens/VideoNorms endpoints, final-pair multiseed replication and an untouched external confirmation remain incomplete or absent. Region-annotation-dependent methods and JEPA-inspired ideas were proposals, not validated trained methods. Missing tests are not null results. The original unadapted400baseline was incompletely verified at the report cutoff; no untouched-base918score is established here.

No live resource or billing state is asserted by this historical snapshot. Launch scripts retain historical paths/deadlines/quotas and are not current authorization to spend or relaunch jobs.

## Reproduction and distribution

See [snapshot/reproduction notes](research_sync/README.md), [original study reproduction guide](final_study_20261120/REPRODUCTION_GUIDE.md), and [source manifest](research_sync/source_manifest.json). Raw datasets, video/images, per-example text/predictions, weights, environments, private operational logs and credentials are not redistributed. Acquire licensed data separately and restore pinned private artifacts before end-to-end reproduction. Earlier reports and status histories are dated evidence, not current live-job instructions.
