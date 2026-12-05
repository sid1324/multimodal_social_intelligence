# Baseline runtime (B0 / B1) — `grounded_norm_sft.runtime`

Status: **code + CPU tests only.** No real-model forward, weight load, GPU job or training has
been run by this slice. Nothing here is a capability claim; numbers appear in results only from
execution receipts (launch receipts, eval manifests, export reports).

Scope: plan FINAL v1.2 sections 6–9, A3, A6 for **B0** (frozen native evaluation) and **B1**
(clean all-family LoRA SFT). Refused, not stubbed: H-T/H-R/F-T/D-T (need reviewed SRER
integration + Seal B), H-Rmatch (stopped by plan 10.2), B0-cal (use `metrics.calibration` on B0
dev rows; no forward). No EOS/rationale targets exist anywhere.

## Commands (`PYTHONPATH=src python -m grounded_norm_sft.runtime COMMAND`)

| Command | Needs | What it does |
|---|---|---|
| `lora-expectation` | – | LoRA count derived from the pinned config (not a loaded inventory) |
| `pins [--model-dir D] [--processor-dir P]` | – | installed Transformers commit/source hash, snapshot integrity |
| `verify-processor --processor-dir D --image I --action A --example-id ID [--out F]` | CPU | processor-only boundary check, no weights |
| `gates --launch L [--no-env] [--no-files] [--no-reservation]` | – | dry-run every gate for the launch's phase |
| `render-job --template T --out-dir D` | approval envelope | reserve SU in the ledger, write final launch + sbatch script; **never submits** |
| `settle --approval A --reservation R --consumed-su X --source S` | – | record consumed SU (e.g. from `sacct`) |
| `ledger-summary --approval A` | – | committed SU by phase |
| `profile --launch L` | GPU job | pre-seal synthetic/train-only complete-update timing, adapters discarded |
| `train --launch L [--resume]` | GPU job | B1 training, epoch checkpoints, dev selection |
| `export-verify --launch L` | GPU job | export the dev-selected checkpoint + two fresh no-hook reloads |
| `evaluate --launch L` | GPU job | B0 or B1 (verified export only) native evaluation |

Exit codes: 0 ok, 2 gate/arm refusal (message lists every `GATE <name>: …`), 3 paused at the
time cap (resume with a new reservation), 4 evaluation incomplete, 1 other.

## Authorization model (nothing defaults to approval)

1. **Approval envelope** (JSON in which the manager records the user's explicit approval — the user
   need not hand-write it; referenced by path + SHA256 from each launch; any edit under the same
   `approval_id` makes ledger replay refuse — issue a new `approval_id` instead):
   `{"schema":"gn_compute_approval_v1","approval_id","approved_by","approved_at","account":"cis260338p",
   "partition":"GPU-shared","gres":"gpu:h100-80:1","remote_root":"/ocean/projects/cis260338p/ssingh40/grounded_norm_sft",
   "total_su","su_per_gpu_hour","ledger_path","phases":{"<phase>":{"max_su","max_wall_minutes"}}}`.
   All numbers must be finite and positive; `total_su` must not exceed pins `psc.approved_su_budget`.
   **No envelope exists; the displayed 2000 SU is not approved spend.**
2. **Ledger** (`ledger_path`, append-only JSONL, `fcntl` exclusive lock): `render-job` reserves
   time-cap × rate SU per attempt; refused if committed (settled consumption, else full
   reservation) would exceed the phase or total ceiling. The runtime marks the reservation
   `start`ed at job start; reservations are single-use, so retries consume new reservations.
   Every read replays the ledger strictly: unknown schema/events, duplicate reservation/start/settle,
   nonfinite or nonpositive reserved SU, nonfinite or negative consumed SU, or an envelope hash that
   differs from the reservations' hash all refuse. The hard bound per job is Slurm `--time`.
3. **Launch file** (`gn_baseline_launch_v1`) per job: `phase`, `arm`, `seed`, `authorization`
   {approval_path, approval_sha256, reservation_id}, `job` {account, partition, gres,
   remote_root, time_limit_minutes, stop_margin_minutes, dev_reserve_minutes (train)}, `paths`
   {model_dir, output_root, python}, `rights_attestation`, `seal_a` {path, sha256}, `data`
   {normlens_manifest(+sha256), normlens_image_dir, normbank_manifest(+sha256)}, plus `horizon`
   {epochs ∈ {1,3}, committed_at, basis} and `checkpoint_policy` for training, `eval`
   {split, task, condition, shuffle_map(+sha256), adapter_dir} for evaluation, `profile`
   {scope synthetic|train_only, max_updates, first_update_reserve_minutes}, `export` {checkpoint_dir}.
   Profiling reserves `first_update_reserve_minutes` before the first (unmeasured) update, then the
   slowest measured update; it reports `requested_updates`/`completed_updates` and status
   `incomplete` (exit 4) when the cap stops it. Synthetic profiles are labeled as such and do not
   establish real-image throughput.
4. Pins nulls in `configs/runtime_pins.json` are open gates; any GPU phase refuses while one is open.
5. Inside the job: Slurm account/partition, exactly one H100 ≥ 79 GB, before any weights load.

Pre-seal profiling needs approval/reservation/job/pins but not Seal A; `train_only` scope also
needs rights and reads only the train split. All B0/B1 inference and training need rights
attestation, Seal A (which must record the runtime-pins and manifest SHA256s) and data pins.

## Runtime contracts implemented

* Load: offline env, `local_files_only`, HF snapshot tied to the pinned revision by blob ids,
  `config.json` and every shard SHA256 pinned, safetensors only, no remote code, BF16 base,
  `attn_implementation="eager"` for text and vision (asserted per attention module), Delta via the
  pinned pure-PyTorch fallback (`fla`, `causal_conv1d`, `kernels` must be absent).
* Processor: exact chat template of the pinned revision; `image_processor.size =
  {shortest_edge: 65536, longest_edge: 262144}` (deprecated min/max_pixels unused); vision token
  IDs vs config; tokenizer eos/pad strings vs pinned tokenizer_config. `<|im_end|>` (assistant-turn
  terminator) and the config `eos_token_id` are recorded as **distinct** tokens; neither may be an
  answer token; the terminator is kept for Ego candidate scoring only.
* Serializer output is re-validated per example (row indices, ≤1024 tokens, 64–256 visual tokens,
  action row after the image, 3 distinct answer IDs identical across examples, no special IDs).
* LoRA: 152 split projections, rank 16 / α 32 / dropout 0 / bias none, FP32 adapters on a frozen
  BF16 base, exact 18,112,512 trainable parameters; seeded initialization hashed.
* Forward: batch 1, no padding, `use_cache=False`, rope_deltas reset, ViT/merger eval + `no_grad`
  via the native `mm_encoder_outputs` argument, `logits_to_keep=1`, FP32 full-vocabulary CE.
* B1: fixed `schedules.build_training_schedule(arm="B1")`; per-record sequential backward divided by
  the actual window size (merged remainder); clip 1.0; AdamW(1e-4, .9/.999, 1e-8, wd .01);
  warmup ceil(5%) linear from 1/W then cosine (terminal scheduler state u==T is defined and unused).
* Run control: time cap checked before every update and before every dev evaluation using
  measured update/checkpoint/dev times; epoch checkpoints record a pending dev evaluation, completed
  dev results are persisted write-once, and resume completes a pending dev evaluation before any
  further update or selection. Selection: minimum dev conditional NLL, ties → earlier epoch,
  duplicates refused. Frozen base verified by a streamed byte-level SHA256.
* Checkpoints: standard `safetensors` tensors (adapters FP32, AdamW state, RNG) + JSON state,
  MANIFEST hashes, explicit trusted root, pickle files refused. No `torch.load` anywhere. Written
  only after >=1 completed update at the trainer's cursor; caller metadata is nested under
  `state.extra` and cannot override cursor/identity/hash fields. A pause before the first update
  writes no checkpoint and `--resume` restarts from the identical seeded initial state.
* Nonfinite logits are detected by the runtime (NonfiniteError, hard stop) before the shared
  objective; any other shared `ObjectiveError` also propagates as a hard stop.
* Evaluation: input-only records (labels never reach prompts), FP32 answer log-probs/probabilities,
  conditional distribution, log valid mass, full-vocabulary argmax, serializer metadata; failures
  in `failures.jsonl`, manifest `complete=false` → scorer refuses; systematic errors stop.
* Export: dev-selected checkpoint only; pre-save repeat floor over 10 repeats of 4 fixed dev
  fixtures; two fresh standard HF+PEFT reloads with pinned-source/no-project-hook/no-patched-forward
  checks; identical argmax and |Δ log p| ≤ max(1e-6, 10×floor); floor > 1e-4 stops; empty or
  nonfinite fixtures fail; reloaded adapters bitwise FP32-equal to saved.

## Tests (CPU)

```
PYTHONPATH=src .venv-runtime/bin/python -m pytest -q tests/test_runtime_gates.py tests/test_runtime_pins.py \
  tests/test_runtime_lora.py tests/test_runtime_train.py tests/test_runtime_eval_export.py \
  tests/test_runtime_native.py tests/test_runtime_processor.py
```
`test_runtime_native.py` needs the pinned runtime env; it builds the full 9B tree on the meta
device (no allocation) and a reduced random-init Qwen3.5 config — not 9B/CUDA verification.
`test_runtime_processor.py`'s regression fixture needs `/tmp/gn-qwen-processor` (or
`GN_PROCESSOR_DIR`).

## Open items / needed changes outside this slice (report, not edited here)

* `configs/runtime_pins.json`: fill `runtime_gates_open` (torch 2.14.1, peft 0.21.2, accelerate
  1.15.0, safetensors 0.8.0 per the Mac freeze — Linux/CUDA build, CUDA, driver, env hash still
  needed), `delta_kernel_backend: "torch_native_fallback"` (only value supported here),
  `model.processor_and_chat_template_sha256` (definition: `pins.processor_assets_digest`),
  `model.safetensors_shard_sha256` {shard: sha256}, `psc.approved_su_budget`.
* Seal A producer must record the runtime-pins SHA256 and manifest SHA256s (gate checks substrings).
* Shuffle-map producer (data module): JSON {example_id: {image, rgb_sha256}} with sidecar, per A4.
* `objective.example_forward_logits` materializes all-position logits; the runtime uses its own
  `logits_to_keep=1` forward and only reuses `vote_ce`/`answer_logprobs`/`conditional_from_full`.
* Serializer missing-image / objective NaN-q / all-pad checks are queued to the owning session.
* Not implemented by design: gradient checkpointing (plan requires gradient tests first), padded
  batching (batch-1 only), automatic Slurm submission.
