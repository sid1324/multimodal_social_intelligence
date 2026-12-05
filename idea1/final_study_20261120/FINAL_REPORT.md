# Multimodal Social Norm Learning Final Course Report

Final scientific report, November 23, 2026. The fixed evaluation cutoff was 00:34 UTC; this report uses only verified completed results available before finalization. All six primary and fourteen matched A100 secondary cells are complete. The unadapted Ego baseline is unverified beyond 351/400 items because NCSA access expired; the seed17 mixture diagnostic failed its fixed consistency check. Neither incomplete result enters a complete-cohort comparison. Final publication decision: NO-GO.

## Evidence summary

The completed primary experiment does not support the proposed curriculum as an improvement over matched mixture training. Across three seeds and 400 fixed EgoNormia items, curriculum achieves 32.00% joint action-and-justification accuracy versus 37.00% for mixture, a difference of -5.00 percentage points (paired source-group bootstrap 95% CI [-7.94, -2.13]); all three seeds favor mixture. The separate historical source-readout regularizer has a favorable single-seed conditional-NLL result, but neither a demonstrated overall accuracy improvement nor the replication and mechanism controls needed for a general utility claim. Broad modality curricula and attention suppression both have substantive prior art. The present publication recommendation is therefore **NO-GO**: this study supplies a controlled negative curriculum result and a narrow regularizer signal, not an established useful and novel method. The complete A100 secondary comparisons also favor mixture on average, while seed-specific variation remains; they do not replace the frozen primary endpoint.

## Research question

Does learning social norms progressively from text (NormBank), images (NormLens), and video-derived inputs (VideoNorms) improve transfer to EgoNormia compared with training on the same examples in an interleaved order? This restores the original proposal. The current backbone is Qwen3.5-9B, a disclosed change from the originally proposed Qwen3-VL-8B.

A separate implemented method, source-readout endpoint regularization, mixes clean and selected-source-excluded readouts during supervised training. Targeted supports are compared with random supports and clean training. This regularizer and the curriculum are distinct hypotheses: evidence for one does not establish the other.

## Comparison with the midterm baseline

The midterm Analysis 1 rescored released EgoNormia predictions to test whether visual inputs help relative to options alone or generated descriptions. It did not train or compare curriculum schedules. Its joint action-and-justification results were:

| Released model | Matched items | Options only | Description | Frame grid | Grid minus description, percentage points [95% CI] |
|---|---:|---:|---:|---:|---:|
| Gemini-1.5-Flash | 1851 | 11.9% | 14.6% | 41.7% | 27.1 [24.2, 29.8] |
| Gemini-1.5-Pro | 1156 | 21.0% | 30.4% | 46.5% | 16.2 [13.2, 19.0] |
| GPT-4o | 1194 | 17.8% | 20.4% | 39.4% | 19.0 [15.8, 22.4] |

These are historical within-model comparisons on each model's three-condition intersection, using 5,000 source-ID-cluster bootstrap draws. The released description-justification code contains an apparently unexpanded placeholder; the exact prompts used for historical outputs remain unverified. The results motivate studying visual grounding but do not isolate description information loss, establish curriculum benefit, or provide a directly matched baseline for the new Qwen3.5-9B runs.

The final study advances that original question by training the fixed-exposure curriculum and mixture with newly available VideoNorms supervision. Their primary comparison uses the same Qwen backbone, prompts, 400-item cohort, decoded sheets and scoring within this study. Differences from the released-model percentages above cannot be attributed to our method because the models, item populations and input pipelines differ. The fresh unadapted Qwen evaluation is the corresponding baseline for the new transfer runs. The separately reproduced regularizer results below address a different training intervention and retain their historical controls.

Historical evidence: `multimodal_social_intelligence/idea1/outputs/tables/ladder.csv`, `paired.csv`, and `sections/analysis1_section.tex`. Counts and percentage-point differences were rechecked for this report; no new closed-model calls were made.

## Related work and contribution scope

Situational norm reasoning predates this project. [NormBank](https://aclanthology.org/2023.acl-long.429/) represents norms under combinations of social and physical constraints; its central premise is that changing context can change the appropriate judgment. [NormLens](https://aclanthology.org/2023.emnlp-main.57/) studies this dependence when context is supplied visually, including judgments and explanations. [EgoNormia](https://aclanthology.org/2025.findings-acl.985/) evaluates physical-social norms in egocentric videos using multiple-choice questions. These resources motivate our transfer experiment, but neither their task definitions nor their data are our contributions. Our fixed 400 cohort is a study-specific subset, not the paper's separate 200-item verified benchmark.

Training order is also an established research question. Beyond UnIVAL's progressive modality training discussed below, [Saha et al.](https://aclanthology.org/2024.conll-babylm.6/) compare curriculum learning and text-only pretraining in limited-data vision-language learning. Their reported multimodal benefits motivate testing rather than assuming a benefit for social norms. We use [LoRA](https://arxiv.org/abs/2106.09685) as an existing adaptation technique that freezes base weights and learns low-rank updates. Our contribution must therefore come from a well-controlled finding about the tested social-norm sequence or a validated regularization distinction, not from using curricula or low-rank adaptation themselves.

Attention regularization provides close alternatives to the separate endpoint method. [DropAttention](https://arxiv.org/pdf/1907.11065) suppresses attention entries or value contributions and renormalizes retained attention; [DropKey](https://arxiv.org/pdf/2208.02646) applies masking before softmax. Those normalization rules differ from fixed-coefficient attenuation, but establish prior use of attention suppression. [Dropout Decoding](https://papers.nips.cc/paper_files/paper/2025/hash/db48d94a42706019262ed8304fa658c5-Abstract-Conference.html) instead masks visual input tokens during inference. Together with HWP, these comparisons require us to distinguish intervention location, normalization, support selection and training versus inference use, rather than treating a new name as a new mechanism.

## Formal method and estimand

For source task \(d\), an example consists of allowed input \(x\), a distribution of annotation votes \(q\), and task-specific answer tokens \(a_{d,c}\). The frozen base model has trainable LoRA parameters \(\phi\). Training minimizes next-token cross-entropy

\[
\ell_d(x,q;\phi)=-\sum_c q_c\log p_\phi(a_{d,c}\mid x),
\qquad L_t=\frac{1}{16}\sum_{(x,q)\in B_t}\ell_{d_t}(x,q;\phi).
\]

Here \(p_\phi\) is normalized over the full vocabulary, not just the valid answer tokens. A final partial minibatch keeps the denominator 16. No rationale or end-of-sequence target is trained. Within each seed, the two arms share the initialized adapter and source-minibatch contents. The pinned Qwen3.5-9B uses BF16 base weights and FP32 rank-16 LoRA, with no optimizer reset between stages. Native A100 checks covered the longest training input and exact optimizer/checkpoint reload. The curriculum and mixture differ only in the order of their matched source minibatches. They optimize the same aggregate training objective; the experiment tests the effect of the optimization path, not a new loss function.

For EgoNormia item \(i\), seed \(s\), and arm \(a\), let \(Y_{a,s,i}\) equal one only when both the action and justification are correct. The primary estimate is

\[
\widehat\Delta=\frac{1}{400}\sum_{i=1}^{400}
\left[\frac{1}{3}\sum_{s\in\{17,29,43\}}
(Y_{\mathrm{curriculum},s,i}-Y_{\mathrm{mixture},s,i})\right].
\]

Bootstrap resampling carries every item from a sampled source group together and preserves both arm and seed pairing. This estimates source-sampling uncertainty conditional on the three trained seeds. It does not turn three optimization seeds into 1,200 independent experimental replications.

Conditional label NLL at evaluation uses \(\widetilde p_c=p(a_{d,c}\mid x)/\sum_k p(a_{d,k}\mid x)\). It differs from the training loss by removing the valid-answer probability-mass penalty. Retention reporting includes both full-vocabulary and conditional NLL to keep that distinction visible.

For the separate regularizer, a selected support \(S\) defines clean and source-excluded readout endpoints \(z\) and \(z_{-S}\); the intervention uses \(z_\eta=(1-\eta)z+\eta z_{-S}\). Targeted and random support selection are different intervention policies. This construction attenuates selected readout contributions while retaining contextual information elsewhere in the model; it is not complete causal removal of a modality.

The historical regularizer uses a different, frozen training recipe: 261 updates over three NormLens epochs, with 4,185 NormLens and 4,185 NormBank presentations. NormBank examples are drawn without replacement from the original 97,906-example training pool, rather than repeating H1's 1,395-example subset. The last accumulation window in each epoch contains 19 paired examples instead of 16; its loss is normalized by the actual window size. NormBank loss has weight 0.25, and the intervention averages clean and perturbed NormLens losses with equal weights. It retains the historical warmup/cosine schedule. Reconstructed seed 29 targeted/random schedule hashes match the original receipt. Consequently, H1's clean mixture is not a matched clean control for H2; H2 requires its own matched B1 runs.

## Verified unadapted retention baseline

The new base model completed all 2,000 frozen NormBank test examples and 291 NormLens examples. Independent local rescoring reproduced every aggregate metric exactly; 32 per-item floating-point differences were at most 2.22e-16. The raw predictions and audit/retention_base_reproduction.json preserve the evidence.

| Dataset | Conditional vote NLL | Full-vocabulary vote NLL | Valid-answer mass | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| NormBank | 1.136214 | 1.139145 | 0.997075 | 55.95% | 0.540005 |
| NormLens | 0.836135 | 0.836931 | 0.999205 | 73.72% | 0.721834 |

NLL includes all soft-label examples. Accuracy and macro-F1 use 1,984 NormBank and 274 NormLens examples with a unique modal label; the fixed rule omits 16 and 17 ties respectively from hard-label metrics. These are unadapted baselines, not evidence that curriculum training preserves earlier tasks. The complete trained-model retention comparison appears below; final-model retention alone does not measure stage-by-stage forgetting.

## Verified historical regularizer results

The frozen NormLens test manifest contains 291 examples in 253 image groups. The original scorer was rerun against hash-verified inputs and corrected predictions. NLL uses all vote distributions; hard-label accuracy uses the 274 untied examples, and Wrong/Okay accuracy uses 187 examples.

| Seed 17 arm | Conditional vote NLL ↓ | Hard-label accuracy | Wrong/Okay accuracy |
|---|---:|---:|---:|
| Clean SFT | 0.634433 | 79.56% | 76.47% |
| Targeted regularizer | 0.610443 | 80.66% | 74.87% |
| Random regularizer | 0.632882 | 79.93% | 75.94% |

Targeted minus clean NLL is −0.023989, with image-group bootstrap 95% CI [−0.042919, −0.005879]. Targeted minus random is −0.022439, CI [−0.037578, −0.006146]. These intervals use the original 2,000-replicate procedure and establish a favorable within-seed NLL comparison. They do not measure uncertainty across optimization seeds.

The targeted method decreases Wrong/Okay accuracy and increases Impossible predictions on that subset from 11.23% to 14.97%. Thus the NLL result does not justify a general claim of better contextual norm discrimination. Equal-cardinality random supports also do not guarantee equal perturbation strength. Multi-seed replication, a strength-matched control, and mechanism-specific ablations remain absent from the locally verified evidence.

Reproduction and provenance: `scripts/rescore_historical.py`, `audit/historical_rescore.json`, and `audit/INITIAL_FINDINGS.md`.

Post-hoc image-group sensitivity checks further narrow the interpretation. Overall hard-label accuracy changes by +1.09 percentage points, with 95% bootstrap CI [−1.87, +4.14]; this does not establish an accuracy improvement. Wrong/Okay NLL changes by −0.002018, CI [−0.024477, +0.019144], while Impossible NLL changes by −0.064290, CI [−0.107024, −0.028904]. These unadjusted exploratory intervals are not new confirmatory endpoints. The Impossible subset accounts for approximately 80% of the total summed NLL reduction versus clean training. Removing any one of the 253 image groups leaves the aggregate NLL point difference favorable (range−0.026005 to−0.020307). This rules out a single group's removal reversing the point estimate, but does not establish seed robustness. Source: `audit/historical_sensitivity.json`; reproduction: `scripts/historical_sensitivity.py`.


![Historical single-seed effect estimates and image-group uncertainty](figures/historical_effects.png)

## VideoNorms preparation and limits

All 576 supplied video files passed decoding and all 542 benchmark rows map uniquely to media. The full CSV has 3,035 annotation rows, but it overlaps every benchmark clip. Training on the full CSV and testing on the entire benchmark would therefore contaminate evaluation.

Source grouping gives 32 connected components. The prepared split has 18 training, seven development and seven test components. Pooling only identical normalized norms within an item yields 1,180/326/369 full-annotation units; the consensus benchmark contributes 345/99/98 rows in those splits. Both language cohorts are retained. The test partition has five English and two Chinese source groups, making Chinese-specific uncertainty particularly limited. More annotation rows do not create more independent videos.

Inputs currently use eight chronological frames and the supplied dialogue transcript. This representation does not model raw acoustic cues. Timestamp and alignment audits identified incomplete visual coverage and an outro case; a ten-clip ASR diagnostic found transcript disagreements and repetition. A mechanical repetition screen flagged 12 of 511 unique prepared clips; none contained the screened explicit annotation-field markers. These flags do not establish transcript error or absence of other leakage. Supplied transcripts were not automatically replaced. These issues must accompany any performance claim.

Training-only grouped text probes achieved 54.95% balanced accuracy using norm text alone, compared with 50% for the prior baseline. This is a shortcut diagnostic on training folds, not a held-out method result.

### Completed base model modality controls

The unadapted model completed all 98 test rows under all four conditions on the accepted NCSA A100 runtime. Scores were recomputed locally from all 392 saved predictions and matched the remote scorer exactly.

| Base model input | Conditional binary NLL ↓ | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Frames, transcript and norm | 0.616877 | 79.59% | 79.01% |
| Transcript and norm | 0.837507 | 69.39% | 71.55% |
| Norm only | 0.455759 | 74.49% | 65.74% |
| Frames and norm | 0.789938 | 62.24% | 69.79% |

Adding frames to transcript-and-norm input changes NLL by -0.220631, with descriptive seven-source bootstrap interval [-0.501158, 0.031651]. This does not establish a reliable NLL benefit from frames. Adding the transcript to frames-and-norm input changes NLL by -0.173062, interval [-0.327568, -0.035601]. The full input has better balanced accuracy but worse NLL than norm-only input, illustrating that discrimination and probability quality need not rank conditions identically. These are fixed secondary baseline comparisons, not evidence for the trained curriculum or the regularizer. All planned trained-model conditions remain required regardless of these results.

Evidence: `runs/delta_videonorms_base_v1/`, `audit/videonorms_base_reproduction.json`.

![Base VideoNorms modality controls: conditional NLL with descriptive source-group intervals and balanced-accuracy point estimates](figures/videonorms_base_controls.png)

A separate H200 secondary tier completed nine of fourteen planned cells: base, curriculum17, mixture17 and curriculum29 on both VideoNorms and retention, plus mixture29 VideoNorms. Its profile differs from the A100 profile. Those complete cells were independently rescored, preserved with their logs, and recorded in the per-cell `audit/h200_*_reproduction.json` receipts; the remaining five were held during the complete A100 handoff. The partial H200 tier is not pooled with A100 results or treated as a complete three-seed comparison. Its operational amendment followed A100 baseline and seed43 primary results but preceded trained secondary inference (`audit/h200_secondary_policy.json`).

A complete seven-model A100 secondary tier was activated after H200 cells 0–7 and all primary outcomes, while H200 cell 8 was still running, following explicit upload approval and exact restoration of the original A100 environment. This operational amendment addresses uncertain remaining NCSA admission; it does not select models or endpoints by outcome. The remaining five H200 cells are held, all existing outputs are retained, and hardware tiers are never pooled. The A100 baseline retention rerun is complete and independently verified; it reproduces the earlier A100 baseline metrics. All fourteen A100 secondary cells are complete and independently verified; the complete seven-model VideoNorms and retention tables follow (`audit/colab_secondary_tier_activation.json`, `audit/colab_v2_retention_base_reproduction.json`, `audit/colab_v2_retention_mixture29_reproduction.json`).

### Complete matched A100 VideoNorms comparison

All seven models completed all 98 frozen examples under four input conditions (392 predictions each). Independent rescoring reproduced every saved score, and prompt, frame, cohort, code, runtime-profile and final-checkpoint identities passed verification. The tables use only the complete Colab A100 tier. Earlier NCSA A100 and partial H200 outputs remain separate.

| Model | Full-input NLL | Transcript + norm NLL | Norm-only NLL | Frames + norm NLL |
|---|---:|---:|---:|---:|
| Base | 0.616877 | 0.837507 | 0.455759 | 0.789938 |
| Curriculum, seed 17 | 0.442222 | 0.651246 | 0.668869 | 0.386278 |
| Mixture, seed 17 | 0.363614 | 0.506839 | 0.530408 | 0.339607 |
| Curriculum, seed 29 | 0.364953 | 0.413050 | 0.393665 | 0.359359 |
| Mixture, seed 29 | 0.406911 | 0.456413 | 0.470051 | 0.403220 |
| Curriculum, seed 43 | 0.429956 | 0.508780 | 0.599325 | 0.388333 |
| Mixture, seed 43 | 0.324689 | 0.369778 | 0.414576 | 0.322145 |

| Model, full input | Accuracy | Balanced accuracy | Adherence recall | Violation recall |
|---|---:|---:|---:|---:|
| Base | 79.59% | 79.01% | 80.60% | 77.42% |
| Curriculum, seed 17 | 81.63% | 73.57% | 95.52% | 51.61% |
| Mixture, seed 17 | 86.73% | 81.63% | 95.52% | 67.74% |
| Curriculum, seed 29 | 85.71% | 80.89% | 94.03% | 67.74% |
| Mixture, seed 29 | 81.63% | 72.70% | 97.01% | 48.39% |
| Curriculum, seed 43 | 82.65% | 73.45% | 98.51% | 48.39% |
| Mixture, seed 43 | 84.69% | 77.54% | 97.01% | 58.06% |

| Input condition | Mean curriculum minus mixture NLL | Descriptive source-group 95% interval |
|---|---:|---:|
| Frames + transcript + norm | +0.047306 | [+0.009730, +0.088755] |
| Transcript + norm | +0.080015 | [-0.087071, +0.243002] |
| Norm only | +0.082275 | [+0.028341, +0.131918] |
| Frames + norm | +0.022999 | [-0.023197, +0.119819] |

Positive NLL differences favor mixture. Full-input NLL favors mixture on average (+0.047306), with a descriptive 95% interval [+0.009730, +0.088755]. The seed differences are +0.078608, -0.041958 and +0.105268: seed29 favors curriculum, so the effect is not uniform across seeds. Norm-only NLL also favors mixture on average; transcript-and-norm and frames-and-norm intervals include zero. These secondary, unadjusted intervals use the fixed 2,000 source-group bootstrap draws over only seven test groups and condition on the three trained seeds. They are not additional confirmatory tests and do not establish a grounding mechanism. The two Chinese groups support only descriptive subgroup reporting. Complete condition-specific accuracy, balanced accuracy, class recalls and language strata are retained in `audit/colab_v2_videonorms_all7.json`. The primary EgoNormia result and decision criterion remain unchanged.

### Complete matched A100 final-model retention

All seven models completed the same 2,291 frozen inputs under the original A100 profile. Independent rescoring and exact input, code, profile and final-checkpoint checks passed for every cell. Conditional NLL measures probability quality among valid answers; full-vocabulary NLL also includes valid-answer mass. Accuracy excludes annotation-vote ties under the fixed rule.

| Model | NormBank conditional NLL | NormBank full NLL | NormBank accuracy | NormLens conditional NLL | NormLens full NLL | NormLens accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1.136214 | 1.139145 | 55.95% | 0.836135 | 0.836931 | 73.72% |
| Curriculum, seed 17 | 0.894682 | 0.895252 | 70.77% | 1.654231 | 1.654396 | 62.41% |
| Mixture, seed 17 | 0.831814 | 0.832394 | 71.77% | 0.662948 | 0.663117 | 83.58% |
| Curriculum, seed 29 | 1.011411 | 1.011802 | 64.87% | 0.709599 | 0.709789 | 77.74% |
| Mixture, seed 29 | 0.737074 | 0.737483 | 72.73% | 0.685550 | 0.685736 | 75.91% |
| Curriculum, seed 43 | 1.038001 | 1.038446 | 65.52% | 0.875057 | 0.875255 | 72.99% |
| Mixture, seed 43 | 0.839466 | 0.840062 | 73.84% | 0.671169 | 0.671385 | 78.47% |

Across seeds, curriculum minus mixture conditional NLL is +0.178580 on NormBank and +0.406407 on NormLens (higher is worse); mean accuracy differences are -5.73 and -8.27 percentage points. Conditional NLL favors mixture in every seed on both tasks, while NormLens accuracy favors curriculum at seed29. These are descriptive final-model retention comparisons, without a new confirmatory significance claim. They do not locate when forgetting occurred or establish its cause. Full per-seed metrics, dispersion and baseline contrasts are in `audit/colab_v2_retention_all7.json`.

### Reconstructed stage retention diagnostic

For curriculum seed 43, a preserved update-520 checkpoint was replayed through eight updates to reconstruct the boundary before VideoNorms training. All eight original logged loss, gradient-norm and learning-rate values matched exactly, and the adapter and optimizer passed integrity checks. The original unsaved update-528 tensors cannot be proven identical. Both reconstructed update 528 and original final update 750 were evaluated on the same 2,291 retention inputs with matching prompts and the accepted A100 software and hardware profile; all predictions were independently rescored.

| Task | Update 528 NLL | Update 750 NLL | NLL change | Accuracy change |
|---|---:|---:|---:|---:|
| NormBank | 0.949989 | 1.038001 | +0.088012 | −1.86 pp |
| NormLens | 0.680940 | 0.875057 | +0.194117 | −6.57 pp |

Higher NLL and lower accuracy indicate worse retention after the video block in this reconstructed single-seed comparison. This diagnostic was activated after primary outcomes were available and has no new confirmatory significance test. Reconstruction, one seed, and the absence of a matched alternate-order stage control limit causal interpretation. It does not establish that forgetting explains the Ego transfer deficit. The first final-stage attempt was interrupted when Colab ended the runtime; a recovery attempt failed before inference because a public model configuration file was absent. The completed rerun restored the pinned environment and inputs, preserving both failures (`audit/seed43_stage_retention_analysis.json`).

## Post hoc baseline failure analysis

Compared with transcript-and-norm input, adding frames corrects 12 predictions and changes two correct predictions to errors. The net gain of ten items comes entirely from the two Chinese source groups (four and six corrections, respectively). In the five English groups, two corrections and two new errors cancel. Thus the pooled accuracy difference is not evidence of a consistent effect across source groups or cultures. Three items are wrong under every input condition, and 12 are correct with norm-only input but wrong with full input; these categories can overlap.

For qualitative inspection, we selected the lexicographically first ID in each of those four categories, without changing labels or the evaluated cohort. In `en_132`, all four conditions predict adherence despite the violation annotation. The transcript contains a teasing remark and an explicit expression of hurt, while the stated norm describes friendly teasing. This illustrates a possible distinction between a general norm and its applicability in context; the predictions alone do not reveal why the model failed. The eight frames show a conversation, with credits over some frames, and do not establish tone or consent. In `en_129`, frames correct the transcript-only prediction; in `en_120`, they introduce an error. In `en_107`, norm-only prediction is correct while all context-bearing conditions are wrong. These examples caution against treating either more modalities or a correct norm-only answer as proof of grounded reasoning. Selection rules, all category counts, per-source changes and visual-review notes are preserved in `audit/base_failure_cases.json`.

## Fixed experiment and analysis

The prepared curriculum and mixture schedules use exactly the same selected examples, source minibatches, soft-label losses, 11,910 presentations, 750 optimizer steps and constant learning rate for seeds 17, 29 and 43. The fixed partial-batch denominator is 16. Checkpoint selection uses the final checkpoint, preventing favorable checkpoint selection on the test result.

Training diagnostics for all six completed runs show that pre-clipping gradient norms exceed the fixed threshold of 1 on 95.8–100% of updates within each source/arm cell. NormBank, NormLens and VideoNorms contribute 264, 264 and 222 updates respectively. All inspected norms are finite. This frequent clipping is part of the fixed optimization protocol: equal exposure and constant learning rate do not imply identical effective Adam updates across orders. These descriptive diagnostics do not establish a transfer benefit and did not trigger optimizer changes (`audit/training_clipping_six_complete.json`).

The primary endpoint is EgoNormia joint action-and-justification accuracy on the frozen 400-item cohort. Invalid model outputs score zero. The primary contrast averages paired item differences across three seeds and bootstraps verified source groups. Support requires a positive lower 95% confidence bound and a positive difference in each seed. The three-seed scorer refuses missing or duplicate cells. The unresolved original-metadata join limits the source-group interpretation and remains a publication evidence gap. Author generation code supports the UUID-prefix source-video convention, but the full dataset has 1,075 UUID groups versus the paper's 1,077 sources; exact final-row joins remain unresolved. No outcomes were used to select groups. All 400 pre-action videos have now been recovered with exact source hashes. Local decoded pixels differ from the historical Linux outputs, so a prospective H1 amendment freezes new common sheets for all arms and requires fresh baseline inference. A visual similarity screen against 1,236 NormLens training images and 319 VideoNorms training clips found no candidates under its fixed thresholds; this does not prove absence of overlap.

This comparison can test whether this particular order beats interleaving. Reverse-order and source-alone controls are needed for stronger claims about progressive learning and the contribution of each stage. Image-versus-text controls are needed before attributing gains to visual information. The exposed-benchmark status of the historical EgoNormia cohort must be disclosed.

## Completed trained transfer cells

All six training runs completed their fixed 750 updates, and all final checkpoints passed CPU parameter/optimizer validation and verified NCSA backup checks. The seed 17 mixture is the first completed trained EgoNormia evaluation: all 400 predictions, cohort order, sidecar hashes and checkpoint/runtime identities passed verification. Independent local rescoring reproduced the saved summary and per-item scores exactly. All six cells, including the final seed 17 curriculum cell, passed complete 400-item integrity checks and exact independent rescoring. Seed 29 curriculum has 109/400 joint-correct answers versus 132/400 for mixture, a matched difference of -5.75 percentage points (`audit/ego_seed29_complete_pair.json`).

| Completed cell | Examples | Joint action–justification accuracy | Best-action accuracy | Sensible-set IoU |
|---|---:|---:|---:|---:|
| Curriculum, seed 17 | 400 | 33.50% | 42.00% | 0.44417 |
| Mixture, seed 17 | 400 | 38.50% | 43.50% | 0.48425 |
| Curriculum, seed 29 | 400 | 27.25% | 37.25% | 0.46325 |
| Mixture, seed 29 | 400 | 33.00% | 42.75% | 0.47696 |
| Curriculum, seed 43 | 400 | 35.25% | 42.00% | 0.47346 |
| Mixture, seed 43 | 400 | 39.50% | 47.25% | 0.47304 |

All three completed seed pairs favor mixture: curriculum-minus-mixture joint accuracy is -5.00, -5.75 and -4.25 percentage points for seeds 17, 29 and 43. The mean effect is -5.00 points, with the fixed 2,000-replicate source-group bootstrap 95% interval [-7.94, -2.13] points across 400 items and 348 groups. Mean joint accuracy is 32.00% for curriculum and 37.00% for mixture. The interval excludes zero in the unfavorable direction, and all three seeds violate the prespecified positive-effect criterion. This inference is conditional on the fixed seed/runtime pairs and author-code group convention; the exact original-metadata join remains unresolved. Evidence: `audit/h1_full400_analysis.json` and `audit/ego_curriculum17_score_reproduction.json`. The seed 43 curriculum model has a 90.5% action parse rate and a 10% best-action generation-cap hit rate; unparseable answers remain incorrect under the frozen scoring rule. The seed 43 mixture model has a 96.75% action parse rate and a 3.5% best-action cap-hit rate. This descriptive formatting difference does not isolate the cause of the joint-accuracy gap. No decoding settings were changed after inspecting these outcomes. Evidence: `audit/ego_mixture17_complete_integrity.json`, `audit/ego_mixture17_score_reproduction.json`, `audit/ego_curriculum43_complete_integrity.json` `audit/ego_curriculum43_score_reproduction.json`, `audit/ego_mixture43_complete_integrity.json` and `audit/ego_mixture43_score_reproduction.json`.

![Complete primary comparison: individual seed point estimates and the fixed three-seed source-group bootstrap confidence interval](figures/h1_primary_effect.png)

The existing text-only sensible-set control is scored for all six complete runs. Visual-minus-text sensible-set IoU is 0.09833, 0.09850 and 0.10463 for curriculum seeds 17/29/43, and 0.09929, 0.10779 and 0.11221 for mixture. These descriptive differences suggest useful visual input for this output task in both arms; they do not supply a text-only joint action/justification comparison or explain the curriculum effect (`audit/h1_ego_text_controls.json`).

The fixed 32 seed 43 diagnostics are complete for both arms and independently rescored. Across four answer-order rotations, exact agreement with the original sensible set ranges from 9.38% to 43.75% for curriculum and is 28.13% for mixture; all rotated responses parse. On these same 32 items, candidate-scored sensible-set IoU is 0.53646 versus 0.50781 (curriculum versus mixture), while native-generation IoU is 0.48438 versus 0.51823. This descriptive ranking reversal shows sensitivity to the answer procedure; it does not identify the cause of the full 400 joint-accuracy gap, establish visual grounding, or replace the frozen primary endpoint. Seed 29 diagnostics are also complete. Seed 17 curriculum diagnostics are complete; the paired mixture diagnostic is incomplete after a numerical consistency failure. All reported rotation and candidate-selection metrics reproduce exactly; auxiliary log-mass totals differ by at most 2.22e-16 (`audit/ego_diag_seed43_pair.json`).

Seed 29 also shows answer-procedure sensitivity on the fixed 32 items. Candidate-scored sensible-set IoU is 0.45052 for curriculum and 0.44531 for mixture, whereas native-generation IoU is 0.49740 and 0.52865. Both complete diagnostic cells passed independent rescoring; only auxiliary floating-point differences below 1e-14 remain. These are descriptive results and do not replace the primary endpoint (`audit/ego_diag_seed29_pair.json`). The completed seed 17 curriculum diagnostic has candidate-scored IoU 0.47135 versus native-generation IoU 0.43750 on the fixed 32 items. Across the four rotations, exact agreement with the original set ranges from 9.38% to 28.13%; each rotation has one invalid original/rotated pair despite all rotated responses parsing. Independent rescoring matches exactly. The paired mixture run stopped after 24 of 32 saved items: canonical candidate probability mass was 1.006634, above the fixed 1 + 1e-6 tolerance. The cause is unresolved; no tolerance change, renormalization or row exclusion was applied. Its partial artifacts and terminal failure are preserved, and no complete seed 17 diagnostic contrast is reported (`audit/ego_diag_curriculum17_reproduction.json`; `audit/ego_diag_mixture17_failure.json`). This diagnostic failure does not change the separately completed generation-based primary endpoint.

## Novelty assessment

A broad claim that training-time visual-attention perturbation is new is contradicted by HWP, which perturbs attention-head outputs during training. The narrower source-excluded endpoint construction differs in implementation, but the full-attention branch reduces algebraically to selected-value attenuation at fixed attention and gate. The Delta branch's post-normalization mixture remains a candidate distinction requiring empirical ablation. [HWP](https://aclanthology.org/2026.findings-acl.1016/).

CoCoT also includes supervised fine-tuning on structured social-reasoning traces; describing it as only a prompting approach would be inaccurate. Its reasoning stages differ from the proposed across-dataset training order. Limited searches have not identified an exact match to the full sequence, but absence of a search match does not establish novelty. [CoCoT](https://arxiv.org/html/2507.20409v3).

VideoNorms and its annotations are prior work supplied by their authors. Access to the clips is an evaluation opportunity, not a new dataset contribution. [VideoNorms](https://arxiv.org/abs/2510.08543).

## Curriculum-specific novelty boundary

The broad text-to-image-to-video progression is prior art: UnIVAL describes progressive modality training in section 3.5 and appendix F. Our fixed-exposure comparison of disjoint social-norm source blocks differs from its training recipe, but that distinction must be supported empirically. A significant curriculum-versus-mixture result would not establish novelty of the general progression principle. [UnIVAL, TMLR 2023](https://openreview.net/pdf/f314a33cd75a8f4aa196c53e507a47549b052793.pdf).

## Final decision and study limitations

**Final publication decision: NO-GO for the claimed useful and novel method.** The curriculum-minus-mixture effect is -5.00 percentage points (95% source-group interval [-7.94, -2.13]); all three seeds favor mixture. Both prespecified support requirements fail. This establishes an ordering disadvantage in the fixed experiment, conditional on the matched seed/runtime pairs: NCSA for17 and Colab for29/43.

The separate regularizer has a favorable historical single-seed NLL signal, but no demonstrated overall accuracy advantage or validated novel mechanism. Broad modality progression and attention/source suppression have substantive prior art; the narrower Delta construction lacks empirical ablation and strength-matched targeting evidence. The negative curriculum result does not test the regularizer and is not proof that either method has zero effect.

Source-alone and reverse-order full training, regularizer seed replication, strength matching, and mechanism ablation were not completed before the training cutoff. Exact Ego4D metadata matching remains unresolved. The fresh baseline is unverified beyond351/400 after NCSA access expired; no partial-cohort score substitutes for a complete baseline. Thus neither trained arm's improvement over the unadapted model is established. The failed seed17 diagnostic is retained without relaxing its contract. Missing evidence is not a null result.

Completed results, six final checkpoints and diagnostic failures have verified NCSA backups. Colab is stopped; no extra units, AWS instances or paid model API experiments were purchased. NCSA cancellation could not authenticate, so remote resource closure is unverified; the final continuation and held study-only tasks require checking when access returns. The deadline is not extended. The course contribution is a reproducible negative ordering result and a constrained regularizer analysis, rather than a successful new method.


\newpage

## Authorship and AI assistance disclosure

Codex assisted extensively with recovering the original experimental plan, auditing data and historical results, implementing and testing study scripts, operating authorized compute, reviewing prior literature, and drafting this report. Claude Code was used for three plan-review iterations. Automated checks and model-generated reviews are not independent experimental replications. The empirical results must be traceable to the recorded model runs and scoring inputs, and the student authors remain responsible for reviewing the scientific claims and submitted text.

Historical project records identify Team Socials and record Siddharth Singh as the grounded-norm study section owner. The final author list, individual contributions, and final-course formatting rubric were not confirmed during this bounded study; the report therefore does not invent authorship or claim submission-format compliance. The student team must confirm those administrative details before submission.

The user specified the original-method focus, the 50-hour decision deadline, the available data and compute allocations, and the spending constraints. Individual teammate contributions and any additional AI use outside this recorded study have not been verified; those statements must be supplied by the authors before submission. This paragraph does not assert equal participation or a small percentage of AI involvement.
