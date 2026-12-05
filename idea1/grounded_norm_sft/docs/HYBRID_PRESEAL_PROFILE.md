# Bounded pre-Seal-B hybrid profiling

This isolated phase resolves the runtime-evidence prerequisite without authorizing a scientific training run. It requires an approval envelope and reservation **explicitly naming `hybrid_profile_preseal`**. Existing baseline 60-SU authority does not authorize it. No approval, reservation, GPU job, installation, or download is created by these commands.

Use the existing hybrid launch schema and source/model/processor/rights/data/Seal-A/operator-plan pins, `phase: hybrid_profile_preseal`, `split: train`, frozen `seed: 17` (pilot; paper seeds 17/29/43), and `horizon: {epochs: 3}` matching the completed B1 horizon. Add exact sidecar-verified artifact paths and SHA256 fields:

```json
{
  "profile": {
    "selected_core_arms": ["H-T", "H-R"],
    "complete_updates_per_arm": 2,
    "measure_overheads": false
  },
  "train_cache_index": "/absolute/train-index.json",
  "train_cache_index_sha256": "<sha256>",
  "dev_cache_index": "/absolute/dev-index.json",
  "dev_cache_index_sha256": "<sha256>",
  "potency": "/absolute/frozen-base-potency.json",
  "potency_sha256": "<sha256>"
}
```

These fields augment a complete launch; the snippet is not authority or a launch template. All arms start with a fresh reload of identical base weights and identical seed-specific LoRA initialization. The profiler verifies those initial identities, disposes optimizer/model allocations between arms, and runs the actual HybridTrainer clean/perturbed/NormBank backward, clipping, optimizer and scheduler updates. It writes timing evidence only, retaining no adapter checkpoint, selection, export, or scientific model. Complete-update means the actual scheduled window, including a short epoch-tail window where prescribed; the evidence records window sizes, ordinals, sites and schedule hash. Choose a requested count covering representative full windows; no extrapolation is labeled a measurement.

```sh
PYTHONPATH=src python -m grounded_norm_sft.interventions check-launch --launch /absolute/profile-launch.json
PYTHONPATH=src python -m grounded_norm_sft.interventions profile-preseal --launch /absolute/profile-launch.json
```

The second command requires the explicitly authorized runtime environment. Both-family actual frozen-base no-label potency PASS is required before these disposable learning updates, conservatively applying §9C's no-intervention-training failure branch. No Seal B or `hybrid_train` phase is required or granted. A walltime stop records `INCOMPLETE`, requested/completed counts, and only completed windows. The first optimizer update, subsequent update times, maximum/mean times, walltime, backend dispatch, actual window/site metadata and CUDA allocated/reserved peaks are recorded. CPU peaks are explicitly unavailable. Budget covers setup and per-forward execution as well as updates; partial gradients are discarded.

With `measure_overheads: true`, each fresh model first measures the full clean dev input pass (including prescribed native gate-health hooks), reuses its raw logits for the fixed32 cohort, then measures the existing prescribed C2 64 perturbed plus80 numerical-floor forwards. This does no vote join, dev NLL, accuracy selection, or test access. It observes the frozen base with initial LoRA, not a later trained checkpoint. After completed updates it also measures one actual adapter/optimizer/scheduler/RNG checkpoint serialization and verification in a disposable directory under output_root; only that temporary directory is removed. This is a checkpoint-unit cost, not the total planned IO cost. Optional overheads consume the same fixed launch walltime; they never extend it.

The evidence is **not complete Seal B feasibility**: cache generation cost and total planned checkpoint/other IO remain explicit blocking fields. Without optional overhead mode, native-dev and C2 are also unavailable. Bind actual cache-job timing receipts and an explicit planned IO count/cost accounting in the later separately reviewed feasibility artifact; account for every selected arm, common schedule, four native-dev/C2 checkpoints and25% contingency. A measured update-only profile cannot authorize a pilot or claim its remaining total fits an allocation.

CPU-only random-native smoke (no pretrained weights or production authority):

```sh
PYTHONPATH=src .venv-runtime/bin/python -m grounded_norm_sft.interventions tiny-profile-fixture --fixture-mode --output /tmp/hybrid-preseal-fixture
PYTHONPATH=src .venv-runtime/bin/python -m pytest -q tests/test_interventions_profiling.py
```
