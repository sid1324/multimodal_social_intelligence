"""CPU report contract tests with small immutable native artifacts."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from grounded_norm_sft.io_utils import write_once_bytes, write_once_json, write_once_jsonl, read_json

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/report_normlens_conditions.py"
spec = importlib.util.spec_from_file_location("condition_report", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, change=None, arm="B0"):
    data = tmp_path / "data.jsonl"
    data_sha = write_once_jsonl(data, [{"example_id": "x", "split": "test", "vote_probs": [1, 0, 0],
        "unique_mode": 0, "agreement_stratum": "unanimous", "normalized_entropy": 0}])
    seal = tmp_path / "seal.txt"
    write_once_bytes(seal, data_sha.encode())
    args = dict(manifest=str(data), seal_a=str(seal), seal_a_sha256=module.sha256_file(seal), arm=arm,
                out=str(tmp_path / "report.json"))
    for condition in ("image", "text_only", "shuffle"):
        directory = tmp_path / condition
        identity = dict(runtime_version="baseline_runtime_v1", phase="eval", arm=arm,
            seed=None if arm == "B0" else 42, task="normlens", split="test", condition=condition,
            pins_sha256="pins", seal_a_sha256="original-runtime-seal", data_manifest_sha256=data_sha,
            shuffle_map_sha256="map" if condition == "shuffle" else None,
            adapter_export_report_sha256=None if arm == "B0" else "export",
            answer_letters=["A", "B", "C"], expected_ids_sha256=hashlib.sha256(b'["x"]').hexdigest())
        row = dict(example_id="x", schema="normlens_pred_v1", task="normlens", arm=arm,
                   seed=identity["seed"], condition=condition, full_logprobs=[-1., -2., -3.])
        if change:
            change(condition, identity, row)
        pred_sha = write_once_jsonl(directory / "predictions.jsonl", [row])
        fail_sha = write_once_jsonl(directory / "failures.jsonl", [])
        write_once_json(directory / "identity.json", identity)
        write_once_json(directory / "manifest.json", dict(schema="gn_native_eval_v2_resumable",
            prediction_schema="normlens_pred_v1", identity=identity, complete=True,
            expected=1, predicted=1, failed=0, unaccounted=[], expected_ids=["x"],
            predictions_sha256=pred_sha, failures_sha256=fail_sha))
        args[condition] = str(directory / "predictions.jsonl")
    return SimpleNamespace(**args)


@pytest.mark.parametrize("arm", ["B0", "B1"])
def test_successful_invocation(tmp_path, monkeypatch, arm):
    import sys
    args = fixture(tmp_path, arm=arm)
    argv = [str(SCRIPT)]
    for key, value in vars(args).items():
        argv += ["--" + key.replace("_", "-"), value]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    result = read_json(args.out, verify=True)
    assert set(result["summaries"]) == {"image", "text_only", "shuffle"}
    assert result["image_dependence"]["D_mean"] == 0
    assert "src/grounded_norm_sft/metrics/normlens.py" in result["sources"]


@pytest.mark.parametrize("kind", ["condition", "cohort", "identity", "checkpoint", "seed"])
def test_rejects_mismatch(tmp_path, kind):
    def change(condition, identity, row):
        if condition != "shuffle":
            return
        if kind == "condition": row["condition"] = "image"
        elif kind == "cohort": row["example_id"] = "other"
        elif kind == "identity": identity["pins_sha256"] = "different"
        elif kind == "checkpoint": identity["adapter_export_report_sha256"] = "different"
        elif kind == "seed": row["seed"] = 7
    with pytest.raises(ValueError):
        module.report(fixture(tmp_path, change))


def test_requires_seal_binding(tmp_path):
    args = fixture(tmp_path)
    Path(args.seal_a).write_text("unbound")
    args.seal_a_sha256 = module.sha256_file(args.seal_a)
    Path(args.seal_a + ".sha256").write_text(args.seal_a_sha256 + "  seal.txt\n")
    with pytest.raises(SystemExit, match="manifest"):
        module.report(args)


def test_verifies_sidecars(tmp_path):
    args = fixture(tmp_path)
    Path(args.shuffle).write_text("[]")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        module.report(args)
