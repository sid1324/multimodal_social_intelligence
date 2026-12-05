"""CPU-only retention math and fail-closed immutable artifact contracts."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from grounded_norm_sft.io_utils import write_once_bytes, write_once_json, write_once_jsonl, read_json
from grounded_norm_sft.metrics.normlens import NonfiniteError, ScoringError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/report_normbank_retention.py"
spec = importlib.util.spec_from_file_location("retention_report", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, arm="B0", change=None):
    examples = [{"example_id": str(i), "split": "test", "label_probs": [0, 0, 1]} for i in range(2000)]
    data = tmp_path / "data.jsonl"
    data_sha = write_once_jsonl(data, examples)
    ids = module.retention_subset(examples)
    cohort = tmp_path / "ids.json"
    cohort_sha = write_once_json(cohort, {"count": len(ids), "ids": ids, "ids_sha256": module.ids_digest(ids)})
    seal = tmp_path / "seal.txt"
    seal_sha = write_once_bytes(seal, f"{data_sha} {cohort_sha} pins".encode())
    export = None
    export_sha = None
    if arm == "B1":
        export = tmp_path / "export_report.json"
        export_sha = write_once_json(export, {"passed": True, "identity": {"arm": arm, "seed": 17},
            "provenance": {"seal_a_sha256": seal_sha, "pins_sha256": "pins"}})
    identity = dict(runtime_version="baseline_runtime_v1", phase=arm.lower() + "_eval", arm=arm,
        seed=None if arm == "B0" else 17, task="normbank_retention", split="test", condition="normbank_retention",
        pins_sha256="pins", seal_a_sha256=seal_sha, data_manifest_sha256=data_sha,
        shuffle_map_sha256=None, adapter_export_report_sha256=export_sha,
        answer_letters=["D", "E", "F"], expected_ids_sha256=module.ids_digest(ids))
    rows = [dict(example_id=i, schema="normlens_pred_v1", task="normbank_retention", arm=arm,
        seed=identity["seed"], condition="normbank_retention", answer_letters=["D", "E", "F"],
        full_logprobs=[math.log(.1), math.log(.2), math.log(.4)]) for i in ids]
    if change:
        change(identity, rows)
    pred = tmp_path / "run/predictions.jsonl"
    pred_sha = write_once_jsonl(pred, rows)
    fail_sha = write_once_jsonl(pred.parent / "failures.jsonl", [])
    write_once_json(pred.parent / "identity.json", identity)
    write_once_json(pred.parent / "manifest.json", dict(schema="gn_native_eval_v2_resumable",
        prediction_schema="normlens_pred_v1", identity=identity, complete=True,
        expected=len(ids), predicted=len(ids), failed=0, unaccounted=[], expected_ids=ids,
        predictions_sha256=pred_sha, failures_sha256=fail_sha))
    return SimpleNamespace(manifest=str(data), retention_ids=str(cohort), protocol_seal=str(seal),
        protocol_seal_sha256=seal_sha, predictions=str(pred), arm=arm,
        export_report=str(export) if export else None, out=str(tmp_path / "report.json"))


@pytest.mark.parametrize("arm", ["B0", "B1"])
def test_report_success(tmp_path, arm):
    args = fixture(tmp_path, arm)
    result = module.report(args)
    assert read_json(args.out, verify=True) == result
    assert result["class_names"] == ["taboo", "normal", "expected"]
    assert result["summary"]["modal_accuracy"] == 1
    assert result["summary"]["valid_mass"] == pytest.approx(.7)
    assert result["summary"]["cond_nll"] == pytest.approx(-math.log(4 / 7))
    assert result["summary"]["full_nll"] == pytest.approx(-math.log(.4))
    assert not any("impossible" in k or k.startswith("wo_") for k in result["summary"])


def test_soft_votes_and_ties():
    rows = [{"example_id": "x", "full_logprobs": [math.log(.1), math.log(.1), math.log(.1)]},
            {"example_id": "y", "full_logprobs": [math.log(.1), math.log(.2), math.log(.4)]}]
    result = module.summarize(rows, {"x": {"label_probs": [.5, .5, 0]}, "y": {"label_probs": [0, 0, 1]}})
    assert result["n_unique_mode"] == 1
    assert result["n_tied_mode_omitted"] == 1
    assert result["confusion_gold_by_pred"][2][2] == 1
    assert result["cond_nll"] == pytest.approx((math.log(3) - math.log(4 / 7)) / 2)
    assert result["brier"] == pytest.approx((1 / 6 + (1 / 7)**2 + (2 / 7)**2 + (3 / 7)**2) / 2)


@pytest.mark.parametrize("kind", ["seed", "arm", "split", "seal", "letters", "cohort", "nonfinite", "mass"])
def test_rejects_mismatch(tmp_path, kind):
    def change(identity, rows):
        if kind == "seed": rows[0]["seed"] = 17
        elif kind == "arm": identity["arm"] = "B1"
        elif kind == "split": identity["split"] = "dev"
        elif kind == "seal": identity["seal_a_sha256"] = "other"
        elif kind == "letters": rows[0]["answer_letters"] = ["A", "B", "C"]
        elif kind == "cohort": rows[0]["example_id"] = rows[1]["example_id"]
        elif kind == "nonfinite": rows[0]["full_logprobs"] = [float("nan"), -1, -2]
        elif kind == "mass": rows[0]["full_logprobs"] = [0, 0, 0]
    if kind == "nonfinite":
        # Immutable writers themselves reject NaN JSON; exercise scorer directly.
        with pytest.raises(NonfiniteError):
            module.summarize([{"example_id": "x", "full_logprobs": [float("nan"), -1, -2]}],
                             {"x": {"label_probs": [1, 0, 0]}})
        return
    with pytest.raises((ValueError, ScoringError)):
        module.report(fixture(tmp_path, change=change))


def test_requires_sidecars(tmp_path):
    args = fixture(tmp_path)
    Path(args.predictions).write_text("tampered")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        module.report(args)


def test_rejects_unbound_seal(tmp_path):
    args = fixture(tmp_path)
    Path(args.protocol_seal).unlink()
    Path(args.protocol_seal + ".sha256").unlink()
    args.protocol_seal_sha256 = write_once_bytes(args.protocol_seal, b"unbound")
    with pytest.raises(ValueError, match="does not bind"):
        module.report(args)


def test_rejects_export_mismatch(tmp_path):
    args = fixture(tmp_path, "B1", change=lambda identity, rows: identity.update(adapter_export_report_sha256="other"))
    with pytest.raises(ValueError, match="export binding"):
        module.report(args)
