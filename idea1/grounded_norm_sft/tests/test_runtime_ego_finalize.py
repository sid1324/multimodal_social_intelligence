"""Ego run integrity (CPU, no model): restart-safe deterministic finalize, per-ID state refusal,
strict downstream join, diag32 pairing and candidate fail-closed guards."""

import copy
import json
import math
from types import SimpleNamespace

import pytest

from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import write_once_json, write_once_jsonl
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime.errors import MissingImageError, RuntimeContractError
from grounded_norm_sft.runtime.pins import project_root

IDS = ["a", "b", "c", "d"]


def process(i):
    if i == "b":
        raise MissingImageError("b: sheet missing")
    return {"id": i, "arm": "B0", "sensible": {"raw": "[1]"}}


def finished(root):
    r = E.EgoRun(root, {"arm": "B0", "cohort": "full400"}, IDS, {"d"}, process, (MissingImageError,))
    r.open()
    assert r.run()["status"] == "items_complete"
    return r


def artifacts(root):
    return {n: (root / n).read_bytes() for n in ("predictions.jsonl", "failures.jsonl", "manifest.json")}


@pytest.fixture
def reference(tmp_path):
    r = finished(tmp_path / "ref")
    man = r.finalize({"attempt": "ref"})
    return man, artifacts(tmp_path / "ref")


@pytest.mark.parametrize("crash_on", ["failures.jsonl", "manifest.json"])
def test_interrupted_finalize_resumes_to_identical_bytes(tmp_path, monkeypatch, reference, crash_on):
    ref_man, ref_bytes = reference
    r = finished(tmp_path / "run")
    real = E._write_or_verify

    def crashing(path, data):
        if path.name == crash_on:
            raise KeyboardInterrupt("simulated crash")
        return real(path, data)

    monkeypatch.setattr(E, "_write_or_verify", crashing)
    with pytest.raises(KeyboardInterrupt):
        r.finalize({"attempt": 1})
    assert (tmp_path / "run" / "predictions.jsonl").exists() and not (tmp_path / "run" / "manifest.json").exists()
    monkeypatch.setattr(E, "_write_or_verify", real)
    man = finished(tmp_path / "run").finalize({"attempt": 2})
    assert man == ref_man and artifacts(tmp_path / "run") == ref_bytes
    assert json.loads((tmp_path / "run" / "finalize_receipt_000.json").read_text())["provenance"] == {"attempt": 2}


def test_missing_sidecar_recovered_only_for_exact_bytes(tmp_path, reference):
    r = finished(tmp_path / "run")
    r.finalize({"attempt": 1})
    for name in ("predictions.jsonl", "manifest.json"):
        (tmp_path / "run" / (name + ".sha256")).unlink()
    assert r.finalize({"attempt": 2}) == reference[0]
    for name in ("predictions.jsonl", "manifest.json"):
        side = (tmp_path / "run" / (name + ".sha256")).read_text().split()[0]
        assert side == sha256_file(tmp_path / "run" / name)
    assert (tmp_path / "run" / "finalize_receipt_001.json").exists()


def test_differing_or_orphaned_artifacts_refused(tmp_path):
    r = finished(tmp_path / "run")
    r.finalize({})
    p = tmp_path / "run" / "predictions.jsonl"
    p.write_bytes(p.read_bytes() + b'{"id": "x"}\n')
    with pytest.raises(RuntimeContractError, match="refusing to replace"):
        r.finalize({})
    assert p.read_bytes().endswith(b'{"id": "x"}\n')  # never replaced
    r2 = finished(tmp_path / "run2")
    r2.finalize({})
    (tmp_path / "run2" / "failures.jsonl").unlink()  # sidecar left behind
    with pytest.raises(RuntimeContractError, match="without its artifact"):
        r2.finalize({})
    r3 = finished(tmp_path / "run3")
    r3.finalize({})
    (tmp_path / "run3" / "manifest.json.sha256").write_text("0" * 64 + "  manifest.json\n")
    with pytest.raises(RuntimeContractError, match="does not match"):
        r3.finalize({})


def test_duplicate_item_and_failure_refused(tmp_path):
    r = finished(tmp_path / "run")
    write_once_json(r._path("failures", "a"), {"id": "a", "error_type": "X", "error": "planted"})
    with pytest.raises(RuntimeContractError, match="both an item and a failure"):
        r.remaining()
    with pytest.raises(RuntimeContractError, match="both an item and a failure"):
        r.finalize({})
    with pytest.raises(RuntimeContractError, match="both an item and a failure"):
        finished(tmp_path / "run")


# ------------------------------------------------------------------ strict join
def test_load_run_rows_strict(tmp_path, reference):
    root = tmp_path / "ref"
    sha = sha256_file(root / "manifest.json")
    man, rows = E.load_run_rows(root / "manifest.json", sha)
    assert [r["id"] for r in rows] == ["a", "c"] and man["failed"] == 1
    with pytest.raises(RuntimeContractError):
        E.load_run_rows(root / "manifest.json", "0" * 64)
    for name in ("predictions.jsonl", "failures.jsonl"):
        p = root / name
        original = p.read_bytes()
        p.write_bytes(original + b"\n")
        with pytest.raises(RuntimeContractError, match="differs from its manifest"):
            E.load_run_rows(root / "manifest.json", sha)
        p.write_bytes(original)


def _crafted(root, rows, fails, **manifest_overrides):
    pred = write_once_jsonl(root / "predictions.jsonl", rows)
    fail = write_once_jsonl(root / "failures.jsonl", fails)
    man = {"schema": "gn_ego_run_v1", "identity": {}, "cohort_ids": IDS, "decode_failed": ["d"],
           "predicted": len(rows), "failed": len(fails), "complete": not fails, "predictions_sha256": pred,
           "failures_sha256": fail, **manifest_overrides}
    write_once_json(root / "manifest.json", man)
    return sha256_file(root / "manifest.json")


@pytest.mark.parametrize("rows,fails,over,needle", [
    ([{"id": "a"}, {"id": "c"}], [{"id": "b"}, {"id": "b"}], {"failed": 1}, "duplicated"),
    ([{"id": "a"}, {"id": "c"}], [{"id": "d"}], {}, "outside"),
    ([{"id": "c"}, {"id": "a"}], [{"id": "b"}], {}, "cohort order"),
    ([{"id": "a"}, {"id": "c"}], [{"id": "b"}], {"complete": True}, "complete flag"),
    ([{"id": "a"}, {"id": "b"}, {"id": "c"}], [], {"decode_failed": ["d", "d"]}, "decode-failure"),
])
def test_load_run_rows_rejects_inconsistent_runs(tmp_path, rows, fails, over, needle):
    sha = _crafted(tmp_path, rows, fails, **over)
    with pytest.raises(RuntimeContractError, match=needle):
        E.load_run_rows(tmp_path / "manifest.json", sha)


# ------------------------------------------------------------------ diag pairing
def _ids_doc():
    p = project_root() / "provenance/egonormia_eval_ids_v1.json"
    return E.load_ids_manifest(p, sha256_file(p))


def _pair():
    doc = _ids_doc()
    sheets = {i: {"id": i, "status": "ok"} for i in doc["ids"]}
    sheets[doc["ids"][7]]["status"] = "decode_failed"
    ident = {"runtime_version": "v", "phase": "ego_eval", "arm": "B1", "seed": 17, "source_sha256": "s",
             "ids_manifest_sha256": "i", "sheet_manifest_sha256": "h", "pins_sha256": "p", "seal_a_sha256": "a",
             "adapter_dir": "/x", "adapter_export_report_sha256": "r", "max_new_tokens": 256,
             "max_prompt_tokens": 2048, "template_sha256": {"t": "1"}}
    prim = {"identity": {**ident, "cohort": "full400", "primary_manifest_sha256": None}, "complete": True,
            "cohort_ids": list(doc["ids"]), "decode_failed": [doc["ids"][7]]}
    diag = {**ident, "cohort": "diag32", "primary_manifest_sha256": "m"}
    return prim, diag, doc, sheets


def test_diag_pairing_accepts_exact_match():
    E.check_diag_pairing(*_pair())


@pytest.mark.parametrize("key", list(E.PAIRED_IDENTITY_KEYS))
def test_diag_pairing_rejects_any_identity_difference(key):
    prim, diag, doc, sheets = _pair()
    diag[key] = "different"
    with pytest.raises(RuntimeContractError, match=key):
        E.check_diag_pairing(prim, diag, doc, sheets)


@pytest.mark.parametrize("mutate,needle", [
    (lambda p, s, d: p["identity"].update(cohort="diag32"), "complete full400"),
    (lambda p, s, d: p.update(complete=False), "complete full400"),
    (lambda p, s, d: p.update(cohort_ids=list(reversed(p["cohort_ids"]))), "order"),
    (lambda p, s, d: p.update(decode_failed=[]), "decode-failure"),
    (lambda p, s, d: s[d["ids"][9]].update(status="decode_failed"), "decode-failure"),
])
def test_diag_pairing_rejects_cohort_and_policy_differences(mutate, needle):
    prim, diag, doc, sheets = _pair()
    mutate(prim, sheets, doc)
    with pytest.raises(RuntimeContractError, match=needle):
        E.check_diag_pairing(prim, diag, doc, sheets)


# ------------------------------------------------------------------ candidate guards
SEQS = [[1, 2]] * 32


def test_candidate_result_fail_closed():
    ok = E.candidate_result([math.log(1 / 64)] * 32, SEQS, 9)
    assert ok["mass"] == pytest.approx(0.5) and ok["token_lengths"] == [2] * 32
    for bad in ([-1.0] * 31, [-1.0] * 31 + [math.nan], [-1.0] * 31 + [-math.inf], [-1.0] * 31 + [math.inf]):
        with pytest.raises(RuntimeContractError, match="32 finite"):
            E.candidate_result(bad, SEQS, 9)
    with pytest.raises(RuntimeContractError, match="mass"):
        E.candidate_result([0.0] * 32, SEQS, 9)  # total canonical-completion mass 32 > 1


def test_candidate_scores_require_eval():
    with pytest.raises(RuntimeContractError, match="eval"):
        E.candidate_scores(SimpleNamespace(training=True), None, None, 9, "cpu")
