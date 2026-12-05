# Prospective matched randomized-label mixed-SFT comparison

Frozen scientific specification before any new scientific training or evaluation.
Budget ceilings: $180 overall, $90 Modal, inclusive of all prior attempts. No spending beyond either ceiling. Deadline and compute cutoff: audit/execution_window.json.

## Question and arms
Does original random SRER improve a matched mixed-SFT baseline after both receive randomized semantic-label mappings? Baseline and random SRER both start from the same seed-specific fresh LoRA initialization on the pinned Qwen3.5-9B base. Do not continue old 750-update checkpoints for another 750 updates. Old runs are supporting evidence only.

Use the original mixture schedules (750 updates, source exposures, batch denominator16 including partial batches, learning rate1e-4, optimizer, clipping1, no warmup and final750 checkpoint). Randomize the class-to-letter mapping at each example presentation with a deterministic key including seed/task/id/update/within-batch ordinal, independent of arm and labels. NormBank retains D/E/F, NormLens A/B/C, VideoNorms G/H as answer symbols; their displayed definitions and soft vote targets move together. This is a new training protocol, not evidence of an original implementation bug. Original training contains no Ego action-justification option pairs.

Only treatment difference: on visual examples, loss .5 clean CE + .5 native random-SRER CE, eta=.5, original deterministic25% visual support and original hybrid full-attention/Delta site schedule. Text-only NormBank has unchanged clean CE. No attention renormalization or inference intervention. Both arms receive identical source and label orders. Native operator and gradient acceptance, eta0 equivalence, longest-input full update, checkpoint/reload acceptance required before scientific launch. No shared accepted source edits.

## Seed admission before results
Preference seeds17,29,43 paired across arms. Reduce prospectively to17,29 in BOTH arms if measured bounded training/evaluation costs or finish times cannot fit. No choice based on model results; no one-sided missing-seed inclusion. Exact seed count and runtime tier must be sealed in launch admission before any training. Currently launch is NOT admitted. Never substitute old unshuffled models for primary controls.

## Primary evaluation
Fixed Screen-B518 plus original400 EgoNormia items, with item/group overlap checked before admission. Exposed cohorts: replication, not untouched confirmation. Joint action-and-justification accuracy with five cyclic permutations, including None in every position. Action and justification lists move as paired entries. For each rotation compute full conditional joint probability matrix, restore both axes to canonical identities, average joint probabilities, then select the maximum. Do not average accuracies or select the best rotation. Cyclic averaging balances positions; it does not prove invariance to every possible ordering interaction. Freeze tie breaking to canonical lowest action then justification index.

Primary contrast: random SRER minus matched baseline, equally weighted over completed preregistered seed pairs. Paired source-group bootstrap across the same groups/arms, with seed resampling and explicit per-seed differences; report instability from only2–3seeds. Report source clustering limitations and avoid treating918×seeds as independent samples. Two-sided95% interval. No optional stopping or sample addition based on efficacy.

Secondary Holm family: native1024 free-generation joint accuracy, NormLens test NLL, VideoNorms test NLL, option-position bias. NormLens/VideoNorms scoring must restore randomized labels consistently for all arms. All failures/invalid generations remain in denominators. No post-hoc replacement of primary mode by a better mode. Historical permutation checks are diagnostic only and do not change this frozen primary.

## Reporting
Reserve final2hours. Do not launch work whose hard bound crosses compute cutoff. Preserve partial checkpoints and failed attempts; incomplete primary comparison is reported as incomplete. A positive estimate or non-significant result does not establish efficacy, equivalence, novelty, or a publishable method. No efficacy-driven tuning. Resource hard timeouts and scale-to-zero are mandatory, with verified artifact backups before explicit app stop. Unrelated apps/jobs remain untouched.
