# PSC verified assets and pin update (2026-10-22)

These are root/manager verification receipts. The code author did not run any of these checks and
ran no GPU job, weight load, torch CUDA probe, SSH or download. They are asset and environment
receipts, not results.

## Model (Qwen/Qwen3.5-9B @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a`)

Root independently verified all 4 remote shards against the immutable upstream LFS SHA-256 at this
revision. Names and hashes are copied from the pinned tree listing `/tmp/gn-qwen-pinned-tree.json`
(`lfs.oid`):

| Shard | Size (bytes) | SHA-256 |
|---|---|---|
| model.safetensors-00001-of-00004.safetensors | 5,276,436,216 | `db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e` |
| model.safetensors-00002-of-00004.safetensors | 5,335,161,512 | `31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330` |
| model.safetensors-00003-of-00004.safetensors | 5,368,717,440 | `7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec` |
| model.safetensors-00004-of-00004.safetensors | 3,325,995,712 | `b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6` |

- No weights have been loaded.
- Processor assets digest on PSC (`runtime.pins.processor_assets_digest`):
  `e9f18a36d425a6d2dd683858b85df3f5d2774b98a809f5f0c84ae2c322f46473`. It matches the local digest.
- The Transformers Git SHA `f348d3dc…` and `modeling_qwen3_5.py` SHA-256 `63b50baa…` are
  unchanged, and their verification passed on Linux.

## Linux runtime environment (`.venv-runtime`)

| Item | Value |
|---|---|
| Dependency freeze | `provenance/runtime_environment_linux.freeze.txt`, SHA-256 `33b42be8b9176f7e89b1e9525861f928a648cd8923c005e9540d4a86ff6b4011`. `pip check`: 61 packages compatible. |
| torch | distribution 2.14.1; `torch.__version__` 2.14.1+cu130; `torch.version.cuda` 13.0 |
| peft / accelerate / safetensors | 0.21.2 / 1.15.0 / 0.8.0 |

Pin semantics:
- `runtime_gates_open.torch = "2.14.1"`, because `pins.verify_runtime_packages` compares distribution versions.
- `gpu_inventory_proposal.json` `inventory.expected_torch_version = "2.14.1+cu130"`, because the
  inventory compares the exact runtime `torch.__version__`.
- `cuda = "13.0"` is the CUDA version the torch build was compiled for, not driver compatibility.
- `container_or_env_hash` is the freeze-file SHA-256. It fingerprints the resolved dependency list,
  **not** binaries, a container or an image.
- `delta_kernel_backend = "torch_native_fallback"` is the prescribed and only supported policy. It
  is not GPU-verified. Root verifies that `fla`, `causal_conv1d` and `kernels` are absent before any GPU run.

## PSC

- `remote_root_created`: true. The sole account is `cis260338p`.
- Rate: 2 SU per H100 GPU-hour, confirmed by root from the official PSC guide. This is a rate, not a budget.

## Still open (no permission inferred)

- `gpu_driver` is null: driver/device compatibility with the CUDA 13.0 torch build is **UNKNOWN**.
- `psc.approved_su_budget` is null. `jobs_launched` is 0. Every approval and authorization field is
  null. No user compute approval exists.

## Data assets

- NormLens/NormBank data assets: 16/16 downloads complete (root receipt).
- EgoNormia pre-action media: 400 verified, 0 failed, against the accepted frozen cohort and plan.
  Receipt `private/egonormia_download_receipt_v1.json`, SHA-256
  `e3600b4e870e4e23f5b965499786da956c0adc9b14d50e000670d2fa704b6893`. This is an asset receipt only:
  no decode, overlap audit or results exist.
