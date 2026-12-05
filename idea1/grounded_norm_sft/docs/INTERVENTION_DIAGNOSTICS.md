# Detached endpoint diagnostics

`interventions.forward.NativeForward(..., diagnostic=callback)` optionally emits a
plain detached record for each active perturbation context. It includes mixer
site, family, monotonically assigned forward ordinal, and exact boolean source
and output-row masks. `native_site` also accepts `diagnostic` and an explicit
nonnegative `ordinal`. The context must span forward and backward; checkpoint
replays emit no additional record. Use one context per actual perturbed forward.

Records contain per-output-row/head excluded-readout norm ratios and RMS,
postgate endpoint/mixture RMS, projected endpoint/actual-mixture norms, and
Frobenius displacement over the registered output rows. Delta also records
pre-gate native normalized endpoint/mixture RMS and the native epsilon. The
ratio denominator is max(clean norm, 1e-8), low-ratio is strictly <1e-3,
low-RMS is <=sqrt(native epsilon), and joint-low-signal is their conjunction (an extra derived flag).
These flags never modify outputs: no clipping, head dropping or replacement.
Any nonfinite supplied or derived metric raises; no finite-status success is
inferred from absent evidence. Callback computation uses detached tensors under
no-grad and never adds a loss or a third recurrence call.

This bounded slice does **not** implement or claim a completed engineering
potency screen. Full/conditional logit comparisons, shuffle/eta=1 anchors,
repeated numerical-floor fixtures and cohort aggregation remain unrun. The
frozen rule remains per-family median displacement >max(1e-5,100*r_floor) and
median conditional KL >=max(1e-4,100*KL_floor), with all required finite evidence;
at least 64 eligible frozen dev inputs are required. Missing evidence is unrun,
never a pass. H-Rmatch remains prohibited for training. CPU synthetic endpoint
fixtures establish arithmetic and callback parity, not pretrained potency,
H100 precision behavior, label preservation or scientific efficacy.

### Frozen potency runner and report (9.C.10–12)

`interventions.potency.run` accepts a supplied frozen base (CPU fixtures or its native device), input-only native
serializations, validated source-cache paths, immutable pins, and the frozen dev
shuffle mapping plus its digest. It downloads nothing and runs no optimizer.
The hash-ordered cohort and shared block/Delta-offset assignments are returned
with every report. Fewer than 64 eligible inputs yields `DEFER` without forwards.
A complete run uses eight ordinary forwards per input (clean, shuffle, targeted
and random .25 for both families, and separate diagnostic eta=1 endpoints), plus
80 repeated clean forwards on the first four inputs. The eta=1 anchor uses a dedicated eval/frozen/no-grad native endpoint scope;
it cannot enter the training operator.
Training eta guards remain unchanged.

Detached evidence retains the three native answer probabilities, conditional
A/B/C probabilities and KL, answer-logit changes, argmax flips, valid-answer
mass, native endpoint diagnostics including Delta low-signal flags, cache and
model identities, site/block assignments and all repeated floor fixtures. Native
output hooks measure the actual maximum repeated displacement over selected
rows separately for both families. The label-free maximum absolute native class log
probability difference is recorded as an upper bound on the absolute vote-CE
difference for any later vote target; labels are never supplied to the runner.
Repeat native answer log probabilities are retained so a later locked manipulation
check can join actual vote targets and compute its exact CE floor; the descriptive
bound is never a replacement for that exact floor. Disabled floor repeats alternate
FA and Delta (five each per input), preserving 80 total repeated forwards.

`aggregate` requires exact cohort/grid/floor coverage, finite evidence and the
locked per-family median displacement and KL thresholds. Missing fixtures are
`INCOMPLETE`; absent evidence is `UNRUN`; low cohort size is `DEFER`; measured
threshold failure is `FAIL`. Failure of either family prohibits intervention
training for both, preserving only the independently gated B0/B1 branch. Random,
eta=1 and shuffle effects are descriptive and cannot change thresholds or select
sites. Synthetic complete evidence in unit tests is explicitly marked synthetic
and does not represent measured production potency. A synthetic arithmetic PASS
never authorizes intervention training; Seal B remains a separate required gate.
The report records `engineering_gate_passed` separately and always leaves
`intervention_training_allowed=False` and `seal_b_authorization=False`: this
callable does not issue a launch authorization. Passing is only an
engineering reach result, with no evidence-preservation or power guarantee.
