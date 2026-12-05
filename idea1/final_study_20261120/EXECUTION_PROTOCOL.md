# Restored study: prospective execution protocol v1

Prepared November 21, 2026. This is not a retrospective preregistration. Historical NormLens and Ego-400 results have already been inspected. Launch remains gated on model/runtime acceptance, current compute inventory, and a measured budget. Existing sealed experiments are never overwritten.

Three terminal Claude Code review rounds are complete; their raw results and dispositions are retained under reviews/. The review does not replace execution or native acceptance evidence.

## Questions and priorities

H1 tests the original ordering hypothesis on the implemented Qwen3.5-9B backbone: does NormBank → NormLens → VideoNorms clean supervised training improve EgoNormia joint action-and-justification accuracy versus an unordered mixture of exactly the same supervision? This is a disclosed backbone change from the proposal's Qwen3-VL-8B.

H2 tests the implemented source-readout endpoint regularizer in its original NormBank+NormLens setting. Its primary contrast remains H-T minus clean B1 conditional vote NLL; H-T minus equal-cardinality H-R is the targeted-versus-random comparison. Historical seeds and settings are preserved. H1 results cannot establish H2 or vice versa. Applying H-T inside the curriculum is a separate interaction experiment, not an implicit part of either result.

A positive H1 result directly supports this sequence versus random source-minibatch interleaving under the specified representation. Without reverse-order controls it does not isolate increasing perceptual grounding from task recency. Full original-proposal completion still requires the listed source-alone controls; disclosure of their absence is not completion of them.

If only one full core tier fits, H1 takes priority. This rule was recorded before reading the current compute ledger. First reuse any valid completed H2 artifacts; do not retrain merely because their files are not yet local. Source-alone and reverse-order controls remain on the original-study checklist. An omitted required control is reported as incomplete work, not declared unnecessary after seeing outcomes.

## Data and representation

VideoNorms source components union canonical upload IDs and parent directories, plus reviewed narrative overlap. The fixed metadata-only hash split is stratified by language, with approximately 20% of components each for test and development and the remainder for training. It has 18/7/7 groups. There are 345/99/98 benchmark rows and 1180/326/369 full-annotation units respectively. Both languages remain included. No split was selected using model outputs. Few test groups limit VideoNorms inference; language-specific results are descriptive when fewer than five independent test groups are present.

Training units combine only the same item and exactly matching norm text after Unicode NFC and whitespace normalization. Targets are soft fractions of valid adherence/violation votes. Ties are retained. Ninety-five raw annotation rows with missing/invalid norm or label were excluded by a model-independent rule and logged; 1,875 units remain across splits. Benchmark evaluation uses its native consensus label. Full-set examples in dev/test components cannot enter training, and benchmark training-component rows are never counted as test.

VideoNorms inputs consist of culture, original-language specific norm, provided transcript, and eight uniformly spaced midpoint frames of the supplied clip, letterboxed into a 1024×512 sheet. This is frame-based video plus transcript, not raw-audio or native continuous-video learning. Gold verbal/nonverbal evidence, adherence labels, and gold event timestamps are not model input. Annotation timestamps are used only for quality audit; cropping to a gold event would add oracle localization and is not silently introduced into the primary task. Frame coverage and media-alignment flags are reported; en_56 is a known visual-alignment concern. No post-prediction quality exclusions are allowed.

NormLens and NormBank retain their native prompts and labels. VideoNorms uses separate G/H adherence/violation answer tokens, verified as single native tokens, with no mapping into Wrong/Okay/Impossible. EgoNormia remains entirely excluded from training and selection. Its original eight-frame input protocol, prompts, and scoring are retained. Cross-dataset text/visual overlap audit and sensitivity definitions must be completed before launch.

## H1 matching contract

Seeds 17, 29, and 43 each initialize the same base and the same LoRA adapter within the paired arms. Use 1,395 frozen NormLens training examples, 1,395 hash-selected NormBank training IDs, and the 1,180 VideoNorms training units. Every example receives exactly three exposures. The schedule has 750 optimizer steps and 11,910 example presentations per arm.

Per-source epoch permutations are identical across paired arms. Curriculum concatenates all three NormBank epochs, then all three NormLens epochs, then all three VideoNorms epochs. Mixture randomly interleaves the identical source minibatch queues, preserving each queue's internal order. It is a source-minibatch mixture, not a mixed-source batch estimator. Both schedules use identical minibatch contents and boundaries, including partial batches.

Each step sums full-vocabulary soft-label cross-entropies and divides by 16, including partial batches. All source weights are 1. Each example has one answer-token target; there is no EOS/rationale loss. This fixes per-example weight across schedules. Use constant learning rate 1e-4 from the first step, no warmup, AdamW with the existing betas/epsilon/weight decay, clip norm 1.0, and no optimizer reset at source boundaries. Constant LR removes source-dependent LR exposure. Log gradient norms and clipping rates; optimizer-state and gradient-composition effects are inherent to the order treatment. H2 retains its historical cosine schedule and original source weights unchanged.

Final checkpoints are primary. Stage checkpoints diagnose forgetting only and cannot select a winner. New H1 settings are not representations of the historical H2 training recipe. Synthetic objective/schedule checks and a technical runtime probe must pass before training; no task test performance controls those gates.

The interleaving distribution selects a remaining source queue with probability proportional to its remaining minibatch count, then pops its next batch. This is uniform over arrangements preserving within-source order. Its Python RNG seed is the big-endian integer represented by the first eight bytes of SHA256("h1_v1|mixture_interleave|<training seed>"). The exact schedules and input hashes are saved. Constant LR equalizes the scalar learning-rate exposure, not Adam's state-dependent effective updates. Native single-token and answer-ID checks apply to A/B/C, D/E/F and G/H. No multi-token fallback is allowed without a recorded design change.

## Evaluation and decisions

H1 primary: curriculum minus mixture joint action-and-justification accuracy on the fixed Ego-400 cohort, averaged over the three seeds. An unparseable response is incorrect. Paired bootstrap resamples source-video groups, preserving all paired arm/seed predictions within each group, for 2,000 replicates using a separately namespaced seed stream. The UUID-prefix inventory contains 348 candidate source groups; confirm that grouping against source provenance before final freeze. Report per-seed differences and their SD separately. Support requires a positive 95% interval and a positive difference in all three seeds. This is not a guarantee of generalization over training seeds.

Report action accuracy, justification accuracy, sensible-set IoU, parse rates, text-only performance, and option-scoring/rotation diagnostics. A gain driven only by output formatting cannot support a grounding claim. Full 1,853-item evaluation is secondary only if its common media cohort and budget are fixed before inference; the source inventory has 1,075 UUID groups. Do not substitute historical B0/B1 IoU for a missing curriculum contrast.

H2 retains the frozen NormLens vote-NLL scorer, 253 image groups, 2,000 bootstrap draws, seed 20261021, and planned three-seed support criterion. Also show seeds 29/43 alone as sensitivity, not a claimed correction for proven bias. Both historical corrected contrasts are reported regardless of new results. Wrong/Okay accuracy and Impossible-prediction rates are mandatory diagnostics. Strength-matched H-R remains unavailable until a separate prospective amendment and acceptance checks exist; equal-cardinality H-R does not prove semantic targeting.

VideoNorms held-out binary NLL, balanced accuracy, class-wise recall, and language strata are secondary. Report source-cluster uncertainty and its small-group limitations. Training-group-only text probes assess whether norm wording or transcripts predict labels; they cannot establish that a VLM uses images. Same-model norm-only and transcript-only inference controls are needed for that interpretation.

These VideoNorms secondary metrics use the 98 consensus benchmark test rows, not the 369 full-set test units. There are five EN test groups and two ZH test groups; Chinese-stratum intervals will not be treated as reliable confirmatory evidence. Benchmark labels are binary with no ties; prediction ties select adherence, declared in advance. Full-set soft-label metrics are separately labeled exploratory if computed. Same-model VideoNorms input controls must be included in the inference reservation; if unavailable, image-use interpretation remains untested.

For H1 bootstrap use NumPy default_rng with integer seed from the first eight SHA256 bytes of "h1_ego_bootstrap_v1|20261120", big-endian; use percentile 2.5/97.5 intervals. H2's original support condition is favorable image-cluster NLL interval and favorable differences for all three seeds. Report both historical planned contrasts, without retroactively imposing a gate that suppresses unfavorable secondary results. Any new semantic-targeting publication claim additionally needs evidence beyond cardinality matching.

H2 reuse requires matching code snapshot, source and split manifests, configuration, base checkpoint and LoRA initialization, sealed selection rule, scorer, seed, seal timestamp, and verified FP32 loaded adapter identity. A file's existence or completed scheduler status is insufficient. Preserve and report technically invalid historical runs separately.

Transcript audit confirms all full-set annotations sharing a clip have identical transcript strings and no transcript is empty. The repository describes these as spoken-dialogue transcripts. That does not prove every word is audio-faithful or free of annotation influence. Automated field-contamination screening and a fixed audio/transcript spot-check remain launch tasks; never claim full provenance verification from string consistency alone.

Pre-inference input-budget amendment: native CPU serialization found eleven visual-text prompts exceeding the inherited 1,024-token limit. Preserve every example and increase only the new VideoNorms prompt cap to 1,280 tokens, with exactly 512 visual tokens per sheet. No transcript truncation or row removal is permitted. The original 1,024-token failure receipt is retained. NormLens, NormBank and historical Ego settings remain unchanged. The GPU technical profile must cover the longest accepted VideoNorms input before resource estimates are frozen.

Publication recommendation separates utility from novelty. A favorable primary contrast alone is not enough for a mechanism paper. The prior-art audit must identify a substantive distinction and the corresponding controls must support it. HWP already defeats a broad claim of new training-time visual-attention perturbation. FA endpoint mixing is real-arithmetic selected-value attenuation; Delta post-normalization mixing is a narrower candidate distinction, not proof of novelty. The final memo gives a firm GO/NO-GO on the evidence available, while distinguishing absent evidence from evidence of no effect.

## Runtime and deadline gates

t0 = 2026-11-21 03:34 UTC; deadline = 2026-11-23 05:34 UTC. Check current allocation balance, cumulative project ledger, queued reservations, checkpoint provenance, runtime pins and GPU availability before submission. Historical 200 GPU-hour authorization is not a fresh balance. Jobs retain existing per-job time limits; no new paid cloud resource is assumed.

Profile a fixed small technical batch per task and include evaluation, retries and 30% runtime margin in reservations. Launch only complete planned seed/arm tiers that fit the measured resource and time budget. No new training launches after hour 30. Already running jobs may finish within their pre-reserved caps only if evaluation still fits before hour 42; otherwise checkpoint at a safe boundary and report incomplete execution. The rule depends on measured time, not result quality. Report assembly and review finish by hour 50. Technical failures and unsuccessful retries remain in the ledger. No failed or unfavorable arm is silently removed.

H1 core tier is two arms × three seeds, reserved and submitted as matched pairs. H2 core tier is all missing cells in the original three-arm × three-seed matrix after valid reuse. An interrupted H1 run before update 750 is incomplete, not a final checkpoint. Report every failed/incomplete cell and diagnostic checkpoint; never pool only favorable or completed seeds as the preregistered primary. A partial tier cannot satisfy the full three-seed support criterion. All inference reservations must include parsing and input controls before deciding whether a tier fits.

## Prospective local Ego decode amendment (November21, before H1 training)

PSC storage is unavailable during its published migration outage. Recovering the fixed Ego400 from pinned public source videos revealed a pixel mismatch on the first clip relative to the historical Linux decode, despite identical source SHA256, frame count, selected indices, dimensions, PyAV/Pillow/FFmpeg versions and single-thread decode. Exact historical image recovery is therefore not claimed. The cause has not been isolated; a platform-dependent conversion difference is a possibility, not a verified diagnosis.

For new H1 experiments, use a separately named `ego_h1_local_decode_v1` manifest generated on this Mac. It preserves the fixed400 IDs, source hashes, eight-frame selection rule, geometry and prompts. Every new H1 arm and every new H1 baseline/control must use these exact same frozen sheets. Rerun the base-model baseline; historical predictions must not substitute. The historical H2 NormLens results and old Ego results retain their original inputs and provenance. No exclusions or label changes follow from the pixel mismatch. Check all clip frame counts/indices/dimensions against the historical receipt and record PNG/RGB identity comparisons. Complete visual-overlap auditing on this actual new input set before launch. This amendment is prospective for H1 and does not claim byte-for-byte historical replication.


## Prospective H1 hardware acceptance amendment

Before new H1 training, permit a single A100/H100/H200 with at least39GB VRAM for technical acceptance. This changes hardware availability, not the model revision, native attention implementation, BF16 base, FP32 adapters, source schedule or endpoints. Record actual driver, CUDA and full package environment for every run. `profile_h1_gpu.py` verifies pinned model/source/packages and longest train inputs with forward/backward. Its success alone does not authorize scientific claims or establish full optimizer/checkpoint acceptance. Use matched hardware/runtime within each seed pair; do not silently pool mismatched conditions. Historical H2 runtime restrictions remain unchanged.


## Operational scheduling amendment (November21, before full-cohort inference)

The fixed five-item timing probe projects4.54 GPU-hours per original full400 evaluation; it was used only for runtime/length diagnostics, not outcome selection. NCSA queue estimates put parallel capacity later than planned, and Colab lost one incomplete technical training attempt. Preserve every scientific endpoint, seed, source split, prompt, generation limit and support criterion. Retain the hour30 new-training cutoff and absolute50-hour report deadline, but allow evaluation until hour45 (2026-11-23 00:34UTC; Sunday19:34Eastern), reserving the final5hours for report/review. This supersedes the operational hour42 evaluation target only. NCSA evaluations are gated on a passed native model profile and complete750-update checkpoint backups; missing assets cause immediate exit. Every queue delay, interruption, incomplete cell and budget exception remains reported.

## Secondary VideoNorms scoring implementation (before held-out inference)

Use the existing serializer's four conditions: visual_text (frames, norm and transcript), text_only (norm and transcript), norm_only, and frames_norm (frames and norm). All retain culture and the same G/H task instructions. The term transcript control here means transcript plus the stated norm, since adherence is defined relative to that norm. Compute binary probabilities by log-softmax over the native G/H next-token logits; this is conditional binary NLL, not full-vocabulary NLL. Score exactly all98 frozen consensus-test rows for each condition, preserving duplicates present in that benchmark; no row removal. Exact prediction ties select adherence. Reject missing, duplicate, unexpected or nonfinite prediction records.

For descriptive secondary NLL intervals, use2000 source-group bootstrap draws across the seven test groups, percentile2.5/97.5, seed from the first eight SHA256 bytes of "videonorms_secondary_bootstrap_v1|20261120" (big-endian). Reuse identical draws across conditions for paired visual_text-minus-control differences. Report accuracy, balanced accuracy and class recalls as point estimates, plus EN/ZH strata without stratum confidence intervals. These secondary intervals do not replace the H1 primary criterion or establish independent mechanism claims. Scorer tests use synthetic probabilities only; actual held-out inference remains pending.

## Reverse-order control implementation and launch gates

The originally listed reverse-order control is now specified as VideoNorms → NormLens → NormBank for seeds17,29,43. Reverse the source blocks only, preserving every within-source minibatch, epoch order, partial-batch denominator, target, optimizer setting and750-update final-checkpoint rule from the corresponding curriculum schedule. The separate control schedules record their original curriculum hashes. This specification was recorded after base-model VideoNorms results became available but before any trained-model held-out result; it implements the existing order-control question and does not change the primary curriculum-versus-mixture test.

Use isolated control files so the running core queue's code identities remain unchanged. The control optimizer must reproduce the original optimizer for identical inputs, and its own native full-update/checkpoint acceptance is required before scientific training. Run the complete three-seed control tier only after the six core cells complete, with matching Colab runtime, hardware and initial adapter for each seed. Recheck existing compute-unit balance and measured time; no new Colab purchases. Reserve evaluation and diagnostics within the existing cutoff, and do not start new training after2026-11-22 09:34UTC. Preparation alone does not authorize a launch that fails these gates.

Report curriculum-minus-reverse as a separate secondary contrast with the same fixed Ego400, source-group resampling and per-seed differences. It cannot replace or rescue a failed primary comparison, and does not by itself distinguish all recency effects. Source-alone controls and the separate H2 replication remain outstanding requirements.


## Operational resumable evaluation reservations

The existing base Ego400 evaluation may run in one-hour A100 interactive reservations while long queues are pending. The dispatcher now respects the scheduler end time minus180seconds, in addition to the unchanged absolute evaluation cutoff. The unchanged evaluator preserves write-once per-ID predictions and requires identical model, hardware/runtime profile, media, prompts and evaluator identity on resume. Existing resume/identity-rejection testing passed. No partial cohort is scored as full400; failures and every scheduler attempt must be retained. Only existing base task24298063_0 was moved initially; trained evaluations keep their six-hour caps. Before a subsequent attempt, confirm the prior process is terminal, preserve its log/accounting, and resume the same output directory without duplicating an active job. This changes scheduling only, not the scientific comparison or endpoint.


## Source-only control schedule preparation

The original source-only controls are prepared for seeds17,29,43 by extracting each source queue verbatim from its frozen curriculum schedule. NormBank-only and NormLens-only each contain264updates/4185presentations; VideoNorms-only contains222updates/3540presentations. Every selected training example appears exactly three times. Initialization, optimizer and within-source batch order must match the corresponding core seed; no new data or held-out selection is permitted. These are exposure-matched within each source, not equal-total-budget comparisons to the750-update combined arms, and cannot alone isolate an ordering effect. Their final checkpoint is the end of the specified source schedule.

These files are preparation only, recorded after base-model outcomes but before any trained held-out result. No source-only GPU run is authorized by preparation alone: isolated native acceptance, matched runtime and measured training plus full evaluation reservations must pass the existing deadline and spending gates. Core six-cell training remains first priority. If only seed17source controls fit as contemplated in the original review, all three source arms must run together and their conclusions remain explicitly single-seed exploratory. Additional seed tiers must likewise include all three sources; never select a source or seed tier based on evaluation outcomes.


## Pending trained-evaluation reservation adjustment

On November21 at17:40UTC, existing pending seed17 curriculum task24298063_1 was shortened from six hours to two hours to improve backfill opportunities after prolonged Priority waiting. This uses the unchanged resumable evaluator and scheduler-end-minus180seconds dispatcher. It does not reduce the fixed400 cohort or change any scientific setting. A continuation may start only after the prior attempt is terminal, must retain exact evaluation identity and existing write-once items, and must preserve all logs/failures. No partial cohort is a completed endpoint. Extra startup overhead is a disclosed scheduling cost; faster scheduling is not guaranteed. Other trained reservations are unchanged.


## Import-time reservation correction

On November21 at17:48UTC, an operational timing bug was identified: evaluator imports occurred before its elapsed-time start, while the dispatcher computed a relative remaining budget before launching it. Slow imports could therefore extend the soft budget beyond the intended reservation. Future primary and secondary attempts now load the unchanged evaluator through a separate stdlib entrypoint, then subtract import time and recompute the minimum of the requested budget, absolute evaluation cutoff, and scheduler end minus180seconds before calling its original main function. Less than600seconds remaining refuses inference. The evaluator file, prompts, generation, identities, scoring and saved items are unchanged. Three timing/identity tests passed; the native next attempt is still pending. Active base attempt24310064 keeps its old launcher; scheduler termination may interrupt an unfinished item, while completed write-once artifacts remain resumable. Preserve its terminal state and logs.


## Conditional fixed-pair Ego runtime fallback

Declared prospectively on November21 before any trained Ego score was inspected: if NCSA primary seed43 jobs remain unstarted when the six core training cells complete, permit both seed43 full400 Ego arms together on the existing Colab A100. Seeds17/29 remain on NCSA. This follows the existing within-seed hardware/runtime matching rule; all six training runs remain on the original Colab runtime. Accepted Colab/NCSA profiles have identical A100-SXM4-40GB hardware, memory, software environment and model/source pins, differing only in driver580.82.07 versus595.71.05. No within-pair profile mismatch is permitted.

Activation requires the exact recorded profiles, fixed profile5 native acceptance/timing, complete validated final43 checkpoints, and a reservation for both full400 arms plus startup/probe and30%margin using existing Colab units before the evaluation cutoff. Neither NCSA primary43 job may have started; cancel only still-pending primary43 tasks before activation. Secondary NCSA43 tasks and the baseline remain unchanged. If these gates fail, retain the original all-NCSA route. Record allocation and activation before full400 inference; never choose a platform or result based on scores, and never splice or replace a single arm across profiles. See audit/ego_seed43_colab_policy.json. Preparation is not activation.

The default collector still requires a single profile acrossall6. Its explicit --seed43-colab option requires exactly NCSA profiles for17/29 andColab for43, full400 for every cell, common evaluator/media/cohort, and final-checkpoint provenance. It uses colab_ego_*_43_v1 paths only for43. The original paired source-group bootstrap, all-three-seeds-positive requirement and95%criterion are unchanged. The estimand and interval are conditional on these three specified seed/runtime pairs; driver effects cannot be separated fromseed43 and no driver-invariance claim is justified. NCSA baseline comparisons are exactly runtime-matched for17/29, not43. All source/reverse/H2/diagnostic requirements remain; this operational fallback does not establish publication readiness.


## Remaining eligible trained evaluation reservations

On November21 at19:01UTC, pending primary tasks24298063_2, _3 and _4 were also shortened from six to two hours, matching task1, to allow shorter backfill windows after prolonged Priority waiting. No start time is guaranteed. The full400 cohort, scorer, accepted runtime, adapter identity and import-aware launcher remain unchanged. Preserve each attempt; submit continuation only after terminal status and integrity verification, never duplicate active work or score an incomplete cohort. This scheduling change incurs repeated startup overhead. Seed43 tasks remain gated on validated final checkpoints and the declared conditional pair policy.


At November21 19:20UTC, seed43 curriculum passed final checkpoint/optimizer validation. Existing primary24298063_5 and secondary24302959_5 were made eligible on the same accepted A100 partitions with two-hour resumable reservations. Full400 and secondary cohorts remain required. The conditional Colab pair policy remains unchanged: if primary43 ever starts on NCSA, retain that route for both43 arms. No duplicate task was submitted.


At November21 19:30UTC, while both jobs were pending, the study A100x8-interactive option was transferred from baseline continuation24321158_0 to primary seed17 curriculum24298063_1. The primary task now has a one-hour resumable limit; the baseline continuation retains its normal/preemptible queues and all156 saved items. This prioritizes the core comparison without creating a new job, changing the evaluator or reducing either full400 cohort. Faster start is not guaranteed; preserve every attempt and submit any continuation only after terminal status and integrity verification. Unrelated jobs were not changed.


## Adapter timing probes before the conditional seed43 handoff

Before activation, use the same frozen five profiling IDs for each final seed43 adapter, sequentially, through the unchanged evaluator. The earlier base-only probe command is retained as preparation history. Each trained probe must complete all five outputs with zero failures and the exact expected adapter, runtime, media and evaluator identities. Inspect runtime and acceptance records only; do not score profile outputs or select a model using their answers. Include both measured startup costs and per-arm timings in the full-pair reserve with the existing 30% margin. All original checkpoint, budget, NCSA-history and deadline gates still apply; neither probe nor the pair has been launched.


## Seed17 resumable backfill minimum

2026-11-21T21:21:26.837097+00:00: Pending seed17 primary mixture24298063_2 and curriculum continuation24328509_1 now allow Slurm TimeMin45minutes while retaining TimeLimit60minutes. Both were confirmed pending before update and values verified afterward. This permits shorter backfill slots without guaranteeing earlier starts. The unchanged import-aware evaluator reserves180seconds before actual scheduler end, preserves write-once items, and still requires all400 per arm. Continue only after terminal/integrity checks; no duplicate submissions or outcome selection. Receipt: audit/seed17_backfill_timemin_2123.json.


2026-11-21T21:50:46.999346+00:00: Pendingprimaryseed29tasks3/4nowTimeMin60minutes,max120verified; samefull400/resumecontracts. Existingstudyjobsonly. Receipt audit/seed29_backfill_minimum.json.


## Evaluation artifact backup transport

After all six final checkpoints were validated and backed up in COMPLETE snapshot213444Z, the full400 Colab queue occupied the single permitted SSH connection. On November21 at22:01UTC, switch periodic new-prediction backups to the independent notebook exec/download transport. Copy only verified write-once colab_ego JSON/JSONL files and sidecars; incomplete sidecars wait for the next snapshot. Verify archive SHA locally and remotely and read all compressed members before writing a remote COMPLETE marker. The first native backup passed before the old idle checkpoint-stream worker was stopped. Existing final checkpoints remain preserved. New worker3777/session75680 runs every30minutes and retries failed backups; no GPU evaluation was interrupted. See audit/prediction_backup_worker.json.

2026-11-21T22:09:59.949625+00:00: Allsixexistingpendingsecondarytasks24302959_1through_6 now permit TimeMin60minutes while retaining120minute maximum. Verifiedpendingbeforeeachupdate andverifiedvaluesafterward. Import-aware scheduler-end budget and write-once resume remain unchanged; fullVideoNorms/retention cohorts still required. No fasterstart guarantee, newjob, scientificchange or unrelatedjobchange. Receipt audit/secondary_backfill_minimum.json.

## Conditional seed29 matched-pair Colab fallback (prepared 2026-11-22T01:55:45.388150+00:00)

NCSA seed29 primary tasks remain unstarted and Priority pending, while existing Colab capacity is available after the fixed seed43 diagnostics. Prepare a complete-pair fallback for seed29, retaining seed17 entirely on NCSA and the completed seed43 pair entirely on Colab. This operational amendment is recorded after the negative seed43 result and before any seed29 held-out result; it changes neither the primary criterion nor scientific settings. Activation requires native fixed-five probes of both seed29 adapters, a complete-pair plus diagnostics/startup reservation with30percent margin, exact checkpoint/profile checks, explicit collector-policy rejection tests, and confirmation/cancellation of only the two never-started NCSA seed29 primary tasks. Until all gates pass the existing NCSA jobs remain queued. Both arms of each seed must use the same runtime. Results remain conditional on the three seed/runtime pairs; driver invariance is not established. See audit/ego_seed29_colab_policy.json.


## Conditional complete H200 secondary evaluation (November22)

After the passed H200 native profile and fixed training-input-only forward timing, permit a complete seven-model secondary tier on that one H200 profile: base plus curriculum/mixture seeds17,29,43, each with all392 VideoNorms conditions and2291 retention predictions. This operational amendment is recorded after seed43 primary results and A100 base secondary outcomes, before trained secondary inference. It changes neither scientific settings nor endpoints. Use unchanged evaluators/scorers and final750 adapters, a fresh isolated runs/h200_secondary_v1 root, and require identical profile/input/code across all seven models. Rerun the base under that profile; never mix A100 and H200 outputs or alter primary Ego assignments. Activation requires all six original A100 trained-secondary tasks to remain never-started and be cancelled, exact code/profile/checkpoint identity, and the complete measured reservation with30percent margin before the original evaluation cutoff. Current reservation is14one-hour tasks plus30percent=18.2GPU-hours, not a scheduling guarantee. Failed or partial cells remain incomplete; a partial tier cannot replace the full comparison. H200 source-control training is not activated by this amendment.


### Operational reservation correction — November22 05:00UTC
Observed Slurm environment end time represented30minutes while the same running allocation had47minutes. Future primary and H200 secondary dispatches now query their own running allocation through scontrol with UTC timestamps and propagate its verified end to the unchanged import-budget wrapper. Both shorter and longer verified reservations are honored; query failure preserves the original conservative limit. Three-minute shutdown margin, fixed evaluation cutoff, cohorts, checkpoints, prompts, scorer and model settings remain unchanged. Eleven tests passed. Only pending H200 tasks2–13 were briefly held during hash-verified deployment and released; active task1 was untouched. See audit/scheduler_reservation_deployment.json. This changes available execution time, not scientific outcomes or selection.


### Seed17 diagnostic reservation wrapper — November22 06:43UTC
The pending seed17 diagnostic pair uses the existing tested scheduler-end refresh and import-budget wrapper, with180-second shutdown margin and unchanged cutoff. Evaluator, prompts,32IDs,checkpoint and profile remain unchanged. Wrapper routing and short-reservation rejection checks passed. Two initial submissions created no job (wrong batch location, then interactive queue limit); normal queues accepted24356496 indices1,2only. Preserve prior dispatcher in audit/delta_ego_diag_dispatch_before_reservation.py.


### Reconstructed seed43 stage diagnostic — November22
After all primary outcomes were available, activate the previously prepared520to528 replay solely for a single-seed stage-retention diagnostic. Native one-update acceptance and all eight replayed scalar logs match exactly; this does not establish identity with the unsaved original528tensor. The reconstructed checkpoint is CPU-integrity verified and backed up with COMPLETE onNCSA. Compare its full2291fixed retention cohort to original750 using one isolated evaluator and the same acceptedColabruntime. Preserve original final750secondary evaluator and outputs. No stage1checkpoint or all-seed forgetting claim follows. Reservation1800sreplay+3600sperretentioncell with30%margin fits existing units; no purchase. Report post-outcome timing and reconstruction limitation.


## Complete secondary Colab A100 handoff (November22,09:37UTC)

Following explicit approval of study-only uploads, the original A100 environment, pinned base model, six final checkpoints, frozen cohorts/media and unchanged secondary evaluators were restored and verified. Existing balance38.65units covers a4.9-hour remaining tier reservation (32.977units at6.73/hour), including20% margin; setup is already complete. No new Colab purchases. Run all seven models (base and both arms at17/29/43) on both retention2291 and VideoNorms98×4 under the same original A100 profile. Retention runs first, followed by VideoNorms. This is a separate complete secondary tier, never pooled with H200 cells or substituted for the completed H1 primary.

This operational amendment follows inspection of all primary and H200 cells0–7 results. Its reason is available Colab capacity and uncertain NCSA admission, not favorable outcome selection. Preserve all H200 outputs. Hold only pending H200 tasks9–13; active task8 finishes unchanged. Require its terminal verification marker before the Colab mixture29VideoNorms cell can start, preventing overlap. The queue stops on a failed/incomplete cell, enforces fixed per-cell budgets and a whole-tier budget, and retains every output/log. Recovery requires the original identity and terminal-process confirmation. Scoped secondary JSON backups run every30minutes with checksum/archive verification before an NCSA COMPLETE marker. Final evaluation cutoff and report deadline remain unchanged. See audit/colab_secondary_tier_activation.json.


## Baseline evaluation backfill restoration

2026-11-22T10:23:08.328466+00:00: Existing pending baseline24321158_0 again permits the A100x8-interactive partition alongside its original normal/preemptible A100 queues, with TimeMin45minutes and TimeLimit60minutes. No user job occupied the interactive partition at inspection. The full400 cohort, saved156 outputs, model/profile/scorer and resumable identity remain unchanged. This is a scheduling-only update after the main comparison completed; no new job or training was launched and unrelated jobs remain untouched. Start time is not guaranteed. Receipt: audit/ego_base_interactive_backfill_1023.json.
