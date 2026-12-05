# Baseline evidence reproduction

Run from the project root with the existing isolated `.venv` environment and private manifests present. These commands consume saved predictions and launch no GPU/model jobs. Outputs use a fresh temporary directory because scorers write once; provenance artifacts remain authoritative. No calibration refit or checkpoint selection is performed. The local calibration copy lacks a sidecar; the command verifies its bytes against the primary artifact’s bound SHA256 and creates a temporary scoring copy with a sidecar.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
repro_dir=$(mktemp -d /tmp/gn-midterm-repro.XXXXXX)
.venv/bin/python - "$repro_dir" <<'PYVERIFY'
import hashlib, pathlib, sys
source = pathlib.Path('provenance/psc_b0_calibration_v1.json')
expected = 'afb9eb495f22acbdcd549e40facceb91c8b6c14daf0915207f286d5276bf6bea'
data = source.read_bytes()
assert hashlib.sha256(data).hexdigest() == expected
out = pathlib.Path(sys.argv[1]) / 'calibration.json'
out.write_bytes(data)
out.with_name(out.name + '.sha256').write_text(expected + '  calibration.json\n')
PYVERIFY
.venv/bin/python -m grounded_norm_sft.cli score-normlens \
  --manifest private/prepare_normlens_v1/normlens_examples.jsonl --split test \
  --model B0=provenance/psc_b0_test_image_text/runs/b0_eval/eval_B0_normlens_test_image_3ac2e5fefd98e994/predictions.jsonl \
  --model B1=provenance/psc_b1_test_image_49665696/runs/b1_eval/eval_B1_normlens_test_image_e019e740eef8f912/predictions.jsonl \
  --calibration "$repro_dir/calibration.json" \
  --calibration-dev-predictions provenance/psc_b0_dev_49607437/runs/b0_eval/eval_B0_normlens_dev_image_9cdafc627b31c188/predictions.jsonl \
  --contrast B1:B0-cal --contrast B1:B0 \
  --seal-a provenance/SEAL_A_BASELINE_SCORING_20261023.txt \
  --seal-a-sha256 61f71b05ba9b46193dde8a7ab1b48e76c1c53e3f5365004652882980d754f1c6 \
  --out "$repro_dir/primary.json"
.venv/bin/python scripts/report_normbank_retention.py --arm B0 \
  --manifest private/prepare_normbank_v1/normbank_examples.jsonl \
  --retention-ids private/eval_manifests_preseal_v1/normbank_retention_ids.json \
  --predictions provenance/psc_b0_retention_49659717/runs/b0_eval/eval_B0_normbank_retention_test_normbank_retention_1e85163c21d1990f/predictions.jsonl \
  --protocol-seal provenance/SEAL_A_BASELINE_PROTOCOL_20261022.txt \
  --protocol-seal-sha256 facddd4dec4e608bd4b81ff11a7fbcc754a914b58a224ffa411a5aee7c599456 \
  --out "$repro_dir/b0_retention.json"
.venv/bin/python scripts/report_normbank_retention.py --arm B1 \
  --manifest private/prepare_normbank_v1/normbank_examples.jsonl \
  --retention-ids private/eval_manifests_preseal_v1/normbank_retention_ids.json \
  --predictions provenance/psc_b1_retention_49667326/runs/b1_eval/eval_B1_normbank_retention_test_normbank_retention_579c722c8dda7665/predictions.jsonl \
  --protocol-seal provenance/SEAL_A_BASELINE_PROTOCOL_20261022.txt \
  --protocol-seal-sha256 facddd4dec4e608bd4b81ff11a7fbcc754a914b58a224ffa411a5aee7c599456 \
  --export-report provenance/psc_b1_export_49664312/runs/b1_train/export_b1_seed17_e3_5f4efe0f2e83e59f_u00261_epoch/export_report.json \
  --out "$repro_dir/b1_retention.json"
.venv/bin/python scripts/render_midterm_results.py
.venv/bin/python scripts/report_dev_taxonomy.py
.venv/bin/python scripts/render_midterm_qualitative.py
```

The last three commands regenerate the existing report assets and descriptive taxonomy files in place; contact sheets require the original image files and Pillow. Primary bootstrap settings remain 2,000 replicates, seed 20261021. Dev taxonomy is descriptive (including dev-fit B0-cal); dev image-neglect pairs are unavailable. See [the lane report](MIDTERM_LANE_REPORT.md) for interpretation and remaining project work.
