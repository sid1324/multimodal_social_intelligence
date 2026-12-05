# Frozen C2 callable checkpoint slice

`interventions.manipulation.run` accepts a supplied native 32-layer model and already
serialized, cache-validated dev inputs. It never loads a checkpoint or accepts vote
labels. The caller must use `identity(...)` when retaining native clean predictions
at the checkpoint: `clean_predictions = {identity, rows: [{example_id,
answer_token_ids, answer}]}`. `answer` is the detached `_answer` representation.
Use `record_clean(identity, records)` on actual final-row logits and answer IDs
already produced by each existing clean dev forward; this helper makes no model
call. Existing baseline prediction files omit raw answer logits and are insufficient
for this full format. Do not reconstruct raw logits from stored log probabilities.
Retain rows in the exact first32 frozen potency assignment order. The identity binds
checkpoint bytes, seed, operator bytes, input fingerprints, cache bytes and sites.
Checkpoint hashing and operator locking remain caller responsibilities; a string
claim alone cannot attest model state. The original complete64..128-record frozen potency cohort
must equal the current eligible-cache assignment, preventing subset/site replacement.

Each call performs 64 perturbed forwards (both FA/D sites for each of32 records)
and exactly80 untouched/disabled repeat forwards (first4, 10 each). It does not
recompute the32 clean predictions. Native output displacement uses the first
untouched repeat as reference within this80 budget. Disabled sites alternate FA/D
by repeat. H-R uses random masks; H-T, F-T and D-T use targeted masks at both sites.
F-T/D-T's second-family probe is a support diagnostic, distinct from training arm
exposure. H-Rmatch is refused. Model modes and native scopes are restored.

`checkpoint_summary` is a separate post-lock vote-q join. Its CE and CE floors use
retained full-vocabulary native answer log probabilities and actual votes, including
signed cancellation. They never substitute the classwise CE upper bound. It requires
exact32 rows,64 probes and80 repeat fixtures, finite values and matching identities.

`observational_report` consumes consecutive actual optimizer updates and ordered
checkpoint summaries with an independently supplied expected `{update, identity}` list.
Update logs are zero-based; checkpoint positions are completed-update counts.
Expected entries bind both positions and identities; only checkpoint SHA may vary
across their seed/operator/input/cache lineage. Every
row is retained in the update denominator (`window_size`, including merged tails);
unsupported rows contribute zero and a window is supported if any row is supported.
All-unsupported runs, missing initial/final brackets, missing checkpoints, changed
identities and nonfinite evidence produce UNAVAILABLE, never an inert claim.
Segment thresholds use the maximum preceding/following checkpoint numerical floor.
The 80% condition uses exact integer arithmetic. Exposure, block4 rows, counts and
trajectories remain descriptive. This API does not authorize training, select a
checkpoint, change any knob, create a loss, or establish identical gradients or power.

No production CLI, launcher, training callback or native export is implemented by
this slice. CPU tiny-model tests are implementation evidence, not pretrained9B or
GPU potency measurements.

The checkpoint reduction is deliberately **unfrozen** by default. Omitting
`checkpoint_reduction` returns UNAVAILABLE. The confirmed operational interpretation of the ambiguous C2 checkpoint sentence is an
explicit `checkpoint_reduction='per_family_mean32'`: each family's mean KL and
mean absolute CE over its32 fixed inputs must pass at every checkpoint. Pooled64
means and individual distributions remain descriptive. This interpretation must bind SealB and the run identity before any H run in later
integration. It is an explicit operational interpretation, not a user-authored new
experiment or an empirical retuning decision. These callable tests do not authorize
any run. Prediction KL/CE floors use the common maximum over all80 repeats; both
family means compare to these checkpoint-native numerical floors.
Each checkpoint summary retains raw-evidence and vote-q digests. Expected checkpoint
entries additionally require `summary_sha256=digest(summary)` so the future immutable
artifact binds the exact joined summary and completed-update cursor.
