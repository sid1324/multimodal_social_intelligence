> **Historical record — updated distribution December 5, 2026.** See the [current results index](../RESULTS_INDEX.md). The final matched918-item primary evaluation is complete (49.02% baseline,50.44% randomSRER; +1.42pp,95%CI[-0.65,3.42]); its secondary endpoints are incomplete. Earlier pending/running statements and spending limits below describe their dated checkpoints, not live state.

# grounded_norm_sft

Implementation of `provenance/hybrid_norm_sft_plan_FINAL_v1.2.md` (the locked research contract)
for Qwen/Qwen3.5-9B: NormLens + NormBank SFT, B0/B0-cal/B1 baselines, SRER intervention arms,
and EgoNormia transfer evaluation.

**Current milestone: CPU data + metrics only.** No model loading, training, intervention
operator, Ego generation or job tooling exists yet (see `STATUS.md`). No result in this
repository is a model result.

## Environment (isolated project venv; do not modify the legacy system Python)

Validated setup (manager, 2026-10-22): fully isolated `.venv` (no system site-packages) with
scoped installs of `requirements-cpu-torch.txt` (Pillow 13.0.0, ImageHash 4.3.2, numpy 1.26.4,
scipy 1.14.1, pytest 8.3.2, torch 2.1.2):

```bash
cd grounded_norm_sft
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu-torch.txt -c provenance/cpu_environment.freeze.txt
.venv/bin/python -m pip install -e . --no-deps
```

The inventory and its caveats are in `provenance/cpu_environment.md`. The GPU/model runtime
environment belongs to the runtime session (`requirements-runtime.in`, `configs/runtime_pins.json`).

## Tests (CPU, synthetic; no downloads, no GPU)

```bash
.venv/bin/python -m pytest
```

Tests needing optional packages skip cleanly: `scipy` (B0-cal), `PIL` / `imagehash`
(end-to-end preparation), `torch` (objective/gradient/resume toy checks). Read-only checks against
the real input schemas run only when these variables are set:

```bash
DATA=/Users/siddharthsingh/Documents/Codex/2026-10-17/task
GNSFT_NORMLENS_DIR=$DATA/dataset_acquisition_2026-10-21/normlens/release/dataset \
GNSFT_NORMBANK_CSV=$DATA/dataset_acquisition_2026-10-21/normbank/NormBank.csv \
GNSFT_LEGACY_MANIFEST=$DATA/plan_audit_2026-10-21/outputs/canonical_examples_EXACT_RGB_ONLY_PROVISIONAL.jsonl \
.venv/bin/python -m pytest tests/test_normlens_canon.py tests/test_normbank.py tests/test_legacy.py
```

## Commands

All outputs are write-once (SHA256 sidecars) into a new, empty directory. Use `private/`
(git-ignored) for anything derived from data.

```bash
gnsft verify-templates                       # Appendix B hashes (fails closed on mismatch)

# 1. Re-audit exact RGB identities with the pinned Pillow against the provisional manifest.
#    Exit 3 = blocked (decoder output or identities changed); nothing is auto-blessed.
gnsft compare-legacy --dataset-dir $DATA/dataset_acquisition_2026-10-21/normlens/release/dataset \
  --legacy-manifest $DATA/plan_audit_2026-10-21/outputs/canonical_examples_EXACT_RGB_ONLY_PROVISIONAL.jsonl \
  --out private/legacy_audit

# 2. Canonical NormLens manifest with ImageHash pHash components + locked grouped split
#    (re-runs the blocking legacy comparison first).
gnsft prepare-normlens --dataset-dir $DATA/dataset_acquisition_2026-10-21/normlens/release/dataset \
  --legacy-manifest $DATA/plan_audit_2026-10-21/outputs/canonical_examples_EXACT_RGB_ONLY_PROVISIONAL.jsonl \
  --out private/prepare_normlens_v2     # v2 also writes contact_sheets/

# 2b. pHash audit contact sheets for the existing immutable v1 output (writes a NEW directory)
gnsft contact-sheets --dataset-dir $DATA/dataset_acquisition_2026-10-21/normlens/release/dataset \
  --prepared-dir private/prepare_normlens_v1 --out private/prepare_normlens_v1_contact_sheets

# 2c. Plan A2.7 post-Ego-overlap manifest (reads the prepared dir + the media session's chain;
#     writes a NEW dir; exit 3 on any chain/identity/hash violation)
gnsft ego-overlap --prepared-dir private/prepare_normlens_v1 \
  --frozen provenance/egonormia_eval_ids_v1.json --plan <plan.json> --receipt <download receipt> \
  --decode-report <decode-*.json> --out private/normlens_post_ego_overlap_v1

# 3. Canonical NormBank inputs (split priority test>dev>train, empirical label distributions)
gnsft prepare-normbank --csv $DATA/dataset_acquisition_2026-10-21/normbank/NormBank.csv --out private/prepare_normbank_v1

# 4. Shared data/intervention schedule (H-Rmatch is refused)
gnsft build-schedule --normlens-manifest private/prepare_normlens_v1/normlens_examples.jsonl \
  --normbank-manifest private/prepare_normbank_v1/normbank_examples.jsonl --arm B1 --seed 17 --epochs 1 \
  --out private/schedules/B1_seed17_e1.json

# 5. Scoring of immutable prediction files (prediction files come from the next slice's evaluator)
gnsft calibrate-b0 --manifest M.jsonl --predictions b0_dev.jsonl --out private/b0cal.json
gnsft score-normlens --manifest M.jsonl --split dev --model B0=b0_dev.jsonl --model B1=b1_dev.jsonl \
  --calibration private/b0cal.json --calibration-dev-predictions b0_dev.jsonl \
  --contrast B1:B0-cal --contrast B1:B0 --out private/dev_scores.json
# test split: the actual frozen final-scoring seal file, verified by hash
gnsft score-normlens --manifest M.jsonl --split test --model B0=b0_test.jsonl --model B1=b1_test.jsonl \
  --calibration private/b0cal.json --calibration-dev-predictions b0_dev.jsonl \
  --seal-a <final_scoring_seal.json> --seal-a-sha256 <sha256> --contrast B1:B0-cal --out private/test_scores.json
```

`python -m grounded_norm_sft ...` is equivalent to `gnsft ...`.

- **B0-cal binding.** `calibrate-b0` records the SHA256 of the dev prediction bytes, the manifest bytes, and the dev ID list. `--calibration` must be used together with `--calibration-dev-predictions`: that file is re-hashed and checked against the fit, and the manifest must match. Fits that record only paths are refused. Nothing is fit on test.
- **Test-split scoring** requires `--seal-a PATH --seal-a-sha256 HEX`; the old `--seal-a-confirmed` boolean flag was removed. The seal file's SHA256 must match. It must record the manifest SHA256 and, when B0-cal is reported, the calibration fit's SHA256.
- **Seal sequence:**
  1. The protocol/data Seal A authorizes B0 dev evaluation and the dev-only B0-cal fit. Runtime launches bind it by path and hash.
  2. A separate, immutable final-scoring seal then records the dev fit (and the manifest) before any test scoring and before B1 results are reported. The earlier Seal A file is preserved unchanged; it is never edited to add the fit.
- **Contrasts.** In `--contrast A:B`, a seed-less B run is broadcast across A's seeds only when B is the frozen `B0`/`B0-cal` comparator. Learned-arm contrasts require identical seed IDs.
- **Native evaluation** (`python -m grounded_norm_sft.runtime evaluate --launch L`, GPU, gated):
  - Results are persisted per example and resumable. A wall-time cap returns `paused` and keeps finished examples; a rerun with a new reservation resumes the same directory, keyed by the stable scientific identity (pins, data, Seal A, arm, seed, task, split, condition, shuffle map, adapter export). Nothing is recomputed.
  - Finalization is deterministic and never replaces a differing artifact.
  - The launch needs `eval.first_forward_reserve_minutes`.
  - Not yet covered: the in-training per-epoch dev evaluation is still written all at once at the end of the dev pass. A crash in the middle of writing its artifacts needs manual review.

## Evaluation contracts implemented

- NormLens Stage 1 primary `NLL(B1) − NLL(B0-cal)`, Stage 2 `NLL(H-T) − NLL(B1)`; negative favorable.
  Conditional vote NLL over all examples including ties; full-vocab NLL + valid mass for native
  models; Wrong/Okay subset keeps Impossible votes/predictions without renormalization; fixed-label
  macro-F1; Brier; per-seed metrics averaged afterward; nonfinite or incomplete predictions stop scoring.
- Ego primary: mean per-item sensible-set IoU (strict terminal parsing, invalid = 0, never empty);
  B1 − B0 positive favorable; separate claims, no composite rule.
- Paired cluster bootstrap: 2000 reps, PCG64 seed 20261021, sorted cluster IDs, whole groups,
  example-weighted mean, linear 2.5/97.5 percentiles.
