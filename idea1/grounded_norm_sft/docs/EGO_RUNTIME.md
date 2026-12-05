# EgoNormia native transfer runtime — `python -m grounded_norm_sft.runtime ego --launch L`

Status: **code plus CPU tests only.** No real weights, no GPU job, no Ego outcome has been produced.
This slice does not claim that Seal A or any model is verified. No user GPU budget is approved.

## Phases (gates in `runtime/gates.py`)

Both phases load the model, so every model gate still applies:
- all runtime/model pins closed;
- the approval envelope and a single-use ledger reservation;
- the exact allocation `cis260338p`, `GPU-shared`, `gpu:h100-80:1`;
- the time cap;
- the Slurm environment;
- a rights attestation covering `egonormia`.

| Phase | Arm | Cohort | Extra gates | Purpose |
|---|---|---|---|---|
| `ego_profile_preseal` | B0, seed null | `profile5` (manifest `profiling_ids`) | no Seal A; no adapter | EOS/length/cap/runtime profile only; never accuracy-scored |
| `ego_eval` | B0 (seed null) or B1 (seed 17) | `full400` (`ids`) or `diag32` (`diagnostic_ids`) | Seal A must record the pins and the Ego source/ID/sheet manifest SHA256s; B1 additionally needs a verified native export (`export_report.json`) | sealed primary transfer / A5.1 diagnostics |

Launch section `ego`:

| Field | Notes |
|---|---|
| `cohort` | — |
| `source_path`, `source_sha256` | the hash must equal the pinned `0f19bc41…e225` |
| `ids_manifest_path` + sha256 | the frozen-400 manifest |
| `sheet_manifest_path` + sha256 | the media adapter's frame-sheet cache JSONL, records `{id, status ok\|decode_failed, sheet_path, sheet_sha256}`; successful paths are absolute |
| `max_prompt_tokens` | integer 1024–8192; must be set explicitly. Prompts are never truncated; overlength items become recorded failures. |
| `first_item_reserve_minutes` | — |
| `adapter_dir` | B1 only |
| `primary_manifest_path` + sha256 | `diag32` only |

`render-job` maps both phases to the `ego` command.

Build this manifest from the complete media report, without reading annotations or gold:

```bash
.venv/bin/python scripts/egonormia_media.py sheet-manifest \
  --report runs/media_decode/full400_v1/decode-<receipt-prefix>-<report-prefix>.json \
  --report-sha256 <full-report-sha256> \
  --frozen provenance/egonormia_eval_ids_v1.json --cohort full400
```

The command verifies the supplied report SHA256, frozen IDs/order, decoder protocol/geometry/counts
and every successful sheet's bytes. It writes deterministic `ego-sheets-full400-<report-prefix>.jsonl`
beside the report and prints its SHA256. Each row retains `decode_report_sha256`; every frozen ID is
present. `decode_failed` and `excluded_download_failed` report entries become common runtime
`decode_failed` exclusions with the original `source_status` and `reason` retained, and null sheet
fields. No replacement ID or prediction is created. `--cohort profile5` accepts only a completed
profile report and emits a separate `ego-sheets-profile5-…` artifact marked `production: false`;
profile and progress reports cannot produce a full400 manifest.

## What runs

- **Input checks:**
  - The source is validated against its pins (SHA256 and 1,853 records).
  - The frozen IDs are re-derived with the locked rule and must equal the manifest. The first 32 and first 5 IDs must equal its diagnostic and profiling lists. The media revision is `2937df7…`.
  - Only `id`, `behaviors` and `justifications` are kept (`inputs_from_items`); gold indices never reach prompt construction.
- **Media:**
  - The 1024×512 sheet must match the manifest SHA256 and size.
  - The processor budget is `size={shortest_edge: 65536, longest_edge: 524288}`, with exactly 512 visual tokens enforced by `visual_range=(512, 512)`.
  - A missing sheet is a recorded item failure. There is no fallback to text-only.
  - A `decode_failed` sheet record is the common pre-score exclusion.
- **Calls per item** (Appendix B prompts, template hashes verified, user-only nonthinking turns), each an independent native `generate(do_sample=False, max_new_tokens=256, use_cache=True)` with a fresh cache and `rope_deltas` reset:
  1. best action;
  2. justification, run only if the strict best-action parse is valid, using the **model-selected** behavior (an empty candidate renders as `None`);
  3. sensible set (visual, original order);
  4. sensible set, text-only, with `text_only=True` and no image.
- **Generation output:**
  - The model's native `generation_config` is used unchanged; it must define an EOS (it is never guessed) and use greedy decoding with one beam.
  - The native EOS ids and the assistant-turn terminator `<|im_end|>` (248046, from the processor token report) are recorded separately. Neither is changed. The config EOS is distinct from the terminator: 248044 in the pinned config.
  - Each generation record holds:
    - `raw` — the decoded tokens before the first EOS or terminator;
    - `raw_full`;
    - `token_ids` and `gen_len`;
    - `eos` and `eos_position`;
    - `terminator_position` and `tokens_after_turn_end`;
    - `cap_hit` — 256 tokens with no EOS;
    - the prompt hash and token counts.
- **Rows** follow scorer schema `ego_pred_v1` (`metrics/ego.py`): `{id, arm, seed, best, justification|null, sensible, sensible_text_only}`. Parsing and scoring happen only in the scorer.
- **Artifacts:**
  - Each ID gets a write-once item or failure file. On rerun, after a new reservation, done IDs are skipped, never redone or replaced. An ID with both an item and a failure file is refused, never resolved by preference.
  - When every cohort ID is accounted for, `finalize` derives the exact bytes of `predictions.jsonl`, `failures.jsonl` and `manifest.json` from the verified per-ID files and the run identity only (the manifest has no per-attempt fields, so it is deterministic).
  - Finalize is restart-safe. Each file is written once; if it already exists (a crash mid-finalize), it must equal the desired bytes and its sidecar hash. A missing sidecar is completed only for identical bytes. Differing bytes, a mismatched sidecar, or a sidecar without its artifact stop the run, and nothing is replaced.
  - Per-attempt provenance (reservation, Slurm job, device, generation config, etc.) goes to a new write-once `finalize_receipt_NNN.json` that records the manifest hash.
  - Any failure marks the run incomplete. The scorer then refuses the missing rows.
  - Hitting the time cap means status `paused` (exit 3); an incomplete run exits 4.
- **Strict downstream join** (`load_run_rows(manifest, expected_manifest_sha256)`) checks, in order:
  - the manifest hash and its sidecar;
  - the predictions and failures hashes against the manifest, plus their sidecars;
  - cohort IDs unique, and decode failures a unique subset of the cohort;
  - failure IDs unique and inside the evaluated cohort;
  - rows exactly equal to cohort − decode failures − failures, in cohort order;
  - counts and the `complete` flag consistent with the artifacts.

## A5.1 diagnostics (`diag32`)

- **Pairing** (`check_diag_pairing`, after `load_run_rows` has verified the primary's artifact hashes):
  - The primary must be a *complete* `full400` run.
  - Its identity must equal the diag run's identity in every key of `PAIRED_IDENTITY_KEYS`: runtime version, phase, arm, seed, source, ID manifest, sheet manifest, pins, Seal A, adapter dir and export-report SHA256, max new/prompt tokens, template hashes.
  - Its cohort IDs must be exactly the frozen 400 in order.
  - Its decode-failure exclusions must equal the sheet manifest's policy over the full 400.
  - Any other run is refused, even with the same arm.
  - Primary generation is not re-run; the scorer takes the original-order sensible raw from the primary rows.
- **Rotations:** the four cyclic rotations r=1..4 of the sensible prompt are generated natively. The scorer de-rotates them (`metrics.ego.rotation_report`).
- **Candidates:** 32 legal answers, `repr` of every subset, are scored on the original-order sensible prompt.
  - Each candidate's tokens plus the native terminator are teacher-forced.
  - The FP32 log-softmax values are summed, with no length normalization.
  - Checks: the prompt is an exact prefix of each candidate's tokenization, each decodes back to its text, and the 32 sequences are distinct and prefix-free.
  - The producer fails closed: it requires `model.eval()`, finite logits, exactly 32 finite summed log-probabilities, a finite log mass, and a total mass ≤ 1 + 1e-6. The scorer re-checks the mass.

## Tests

```
PYTHONPATH=src .venv-runtime/bin/python -m pytest -q tests/test_runtime_ego.py tests/test_runtime_ego_native.py \
  tests/test_runtime_ego_finalize.py
```

- `test_runtime_ego_finalize.py` (CPU, no model) covers:
  - interrupted finalize after predictions and after failures, resuming to identical bytes;
  - missing-sidecar recovery for exact bytes only;
  - refusal of differing bytes, an orphaned sidecar, or a mismatched sidecar;
  - refusal of a duplicate item + failure;
  - strict join, including corrupt hashes, duplicate/outside failures, order, the complete flag and decode lists;
  - diag pairing: every identity key, cohort, completeness, order and decode policy;
  - candidate fail-closed guards and the `model.eval()` requirement.

- `test_runtime_ego.py` (fake serializer/generator) covers:
  - gold stripping;
  - model-selected justification, and that an invalid best still runs sensible;
  - `None` rendering;
  - visual vs explicit text-only conditions;
  - diag-only calls;
  - EOS/terminator/cap flags;
  - sheet requirements;
  - the real frozen ID manifest cohorts;
  - per-ID resume without replacement;
  - systematic stops;
  - Ego gates.
- `test_runtime_ego_native.py` uses a reduced random-init Qwen3.5 config, with no pretrained weights, for:
  - native generate with image inputs;
  - cache independence;
  - equality with uncached greedy decoding;
  - EOS/cap flags;
  - refusal when the native config has no EOS;
  - candidate scores vs independent teacher forcing;
  - prefix-check failure.

  It also runs the **actual pinned processor** (if staged) for the 1024×512 sheet → 512 visual tokens, text-only, missing-media refusal, and the actual-tokenizer candidate prefix/prefix-free checks.

## Not verified / remaining

- No 9B or CUDA execution.
- Real prompt lengths: `max_prompt_tokens` stays an explicit launch value. The manager reported all first-5 profiling prompts, built with synthetic sheets, at under 936 tokens. No claim is made that 1024 is too small.
- The behavior of the native `generation_config` on the real checkpoint (which EOS ids, and whether generation runs past `<|im_end|>` to the cap) is exactly what `ego_profile_preseal` exists to record.
- The real complete decode report and verified sheet manifest remain execution outputs; the CPU
  synthetic tests verify the adapter and runtime loader contract.
- Seal A and runtime pins: root and manager.
