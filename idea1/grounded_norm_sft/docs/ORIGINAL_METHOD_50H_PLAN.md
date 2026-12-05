# Original method evaluation within the remaining 50 hours

Correction after checking the earlier project proposal: this document restores the LATER hybrid-regularization protocol, not the earliest project design. The original Idea 1 explicitly included NormBank → NormLens → VideoNorms supervised curriculum training, with an equal-data/equal-budget unordered-mixture control and EgoNormia transfer (primary joint action–justification accuracy). VideoNorms was access-pending in the early analysis. Its newly available media should not be dismissed as an unrelated extension. Omni is a separate architecture proposal. The VideoNorms deferral below is withdrawn pending reconciliation of the curriculum question with the implemented regularization method; this document is not an approved execution queue.

This scope replaces the proposed VideoNorms and Omni extension as the main final-report work. It restores the original Qwen3.5-9B study. The three Claude reviews concerned the separate Omni plan; they must not be represented as reviews of this scope reset. No new experiment is launched by this document.

## Question to answer

Does targeted visual-source readout regularization improve normative judgment beyond clean supervised fine-tuning, and do those gains transfer from image-based training to egocentric video decisions without sacrificing useful text-norm capability?

The original hypothesis is that partially weakening dominant visual-source readouts during training can reduce brittle reliance while the clean branch preserves task learning. It is a hypothesis, not a guarantee that selected visual positions are shortcuts. The method operates in both full-attention and Gated DeltaNet layers of Qwen3.5-9B. Preserve the original operator, native inference, training sources, objectives, prompts, split, checkpoint rule and later documented eta=.5 amendment. Do not revive the failed eta=.25 run as an equivalent experiment or change the dose based on new test results.

## Original data roles

| Dataset | Role | Evaluation |
|---|---|---|
| NormLens | Main multimodal training; dev selects checkpoints; in-domain test | Final split 1395 train/296 dev/291 test. Conditional human-vote NLL on 291; accuracy/F1 on 274 unique-mode rows. Key secondary: 187 Wrong/Okay rows, retaining Impossible as an error. |
| NormBank | Auxiliary text-norm training; retention check | Existing fixed 2000-item test cohort, with original taboo/normal/expected labels. |
| EgoNormia | Final out-of-domain transfer; no training or model selection | Existing frozen 400-item cohort. Primary sensible-action-set IoU; action, justification and joint accuracy, set size, parsing and generation diagnostics. |
| VideoNorms | Deferred extension | No new training or benchmark integration in the core 50-hour scope. |

The locked protocol calls NormLens the in-domain evaluation and EgoNormia the final transfer target. The formal intervention-stage primary contrast is NormLens NLL(H-T)−NLL(B1); H-T versus H-R is necessary context, but selector-specific interpretation remains exploratory without effective-strength matching.

## Required comparisons

First audit actual artifacts, not dated status paragraphs. Verify which checkpoints, exports and predictions already exist; reuse valid completed work. Preserve measured failures and do not substitute an old precision-invalid export.

1. Complete the matched clean-SFT B1, targeted H-T and random H-R comparisons for original seeds 17/29/43. Same base initialization per seed, original three-epoch horizon, training schedules and dev-only checkpoint selection. Keep frozen B0 and existing B0-cal as context; do not refit calibration on test data.
2. Evaluate the three core arms on NormLens with correct images, the existing fixed shuffled-image mapping and the existing text-only prompt. Separate Wrong/Okay from Impossible, and report valid-answer mass and paired interaction diagnostics. Preserve fixed denominators and image groups.
3. Evaluate core adapters on the fixed NormBank retention cohort. Report actual per-seed coverage and uncertainty. Retention is a supervised-task check, not universal capability preservation.
4. Complete native EgoNormia transfer for the existing frozen/B1 baselines and H-T/H-R, prioritizing matched seed 17. Keep the original 400 IDs, native task prompts, 256-token cap and scoring. Include text-only and all-nonempty-actions controls and each compared arm's registered 32-item candidate/option-position diagnostics. Do not replace the primary with a favorable prompt or cap condition. Report known benchmark exposure and custom frame/evaluator limitations. Additional transfer seeds require measured budget; seed 17-only transfer is explicitly a checkpoint-specific result.

Full-attention-only F-T and Delta-only D-T answer the secondary architecture-allocation question. Include already valid results; finish their evaluations only after the core utility and transfer coverage is secured. Do not spend the remaining deadline on inventing H-Rmatch: its original specification explicitly requires an additional feasibility/eligibility amendment. Without it, avoid a claim that semantic targeting rather than stronger perturbation caused the gain.

## What counts as an answer

Freeze the endpoint/claim table before any additional scoring. Preserve the original three-seed NormLens rule: favorable seed-averaged paired image-group 95% interval AND favorable H-T−B1 contrast in all three seeds support an in-domain utility result. Publish every seed and the H-R contrasts. A one-seed win is a pilot, not a repeated result.

Report four separate conclusions:

- In-domain utility: supported, harmful, or unresolved under this configuration.
- Targeted versus random: observed advantage or no demonstrated advantage, with the perturbation-strength confound explicit.
- EgoNormia transfer: improvement, regression or unresolved; distinguish task behavior from parsing, output length, option position and predicted set size. Do not claim robust transfer from one seed or from format-driven gains.
- Retention and visual-input sensitivity: improved, worsened or uncertain, without equating greater image sensitivity with better grounding.

If a contrast interval includes zero, that does not establish equivalence or prove the method fails. Do not invent a practical-effect threshold after seeing results. The practical deliverable is a clear continue/stop recommendation for this configuration, even when the scientific conclusion is insufficient evidence. A stop recommendation must distinguish observed harm from uncertainty and from technical non-completion. If the method is numerically inert, report an ineffective manipulation rather than an effective regularizer with null benefit.

The core need not prove the entire proposed causal mechanism. The existing dataset lacks enough verified same-action/opposite-social-label context pairs to substantiate a strong contextual-grounding claim. No new causal benchmark construction is required for this deadline.

## Allocation of remaining time

| Window | Work |
|---|---|
| First 2–4 hours | Audit actual checkpoints/predictions, resolve precision and lineage, count missing runs, profile remaining jobs and freeze a feasible queue. |
| Through roughly hour 20 | Complete missing matched core training/exports; start independent fixed transfer jobs as soon as verified adapters are available. |
| Through roughly hour 32 | Finish NormLens/NormBank controls, Ego transfer and registered format diagnostics; compute paired statistics. |
| Remaining 18 hours | Write the evidence-based verdict, figures, error analysis, report integration and submission checks. |

These are scheduling targets, not observed runtimes. The actual deadline overrides the 50-hour template; planning time counts. Reserve writing time before approving jobs. Do not silently drop H-R, seeds or diagnostics to make a favorable claim. If complete coverage cannot fit, state which conclusion will remain limited before launching the queue.

Compute host, available GPUs, current allocation/remaining balance, exact deadline and final rubric still need confirmation before an execution queue is approved. Historical budget ceilings are not a new spending instruction. This scope change itself authorizes no new GPU jobs.

## Sources

- [Original locked plan](../provenance/hybrid_norm_sft_plan_FINAL_v1.2.md), particularly Locked dataflow, sections 2/7/10 and Appendices A4/A5.
- [Matched-seed extension](../provenance/SEAL_A_MATCHED_SEEDS_EXTENSION_20261024.txt).
- [Hybrid Ego transfer protocol](../provenance/SEAL_A_HYBRID_EGO_TRANSFER_EXTENSION_20261025.txt).
- [Baseline report](MIDTERM_LANE_REPORT.md) for final split/denominator definitions; its historical execution-status paragraphs are not a live job inventory.
