"""Synthetic-only tests for scripts/score_ego_run.py. Run directories are built with the real
runtime.ego.EgoRun finalize path; items/IDs are invented fixtures, never the real source or gold."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from grounded_norm_sft.data.egonormia import EgoItem
from grounded_norm_sft.hashing import sha256_bytes, sha256_file
from grounded_norm_sft.io_utils import ImmutableArtifactError, write_once_json, write_once_jsonl
from grounded_norm_sft.metrics.ego import EgoScoringError
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime.errors import MissingImageError, RuntimeContractError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_ego_run.py"
_spec = importlib.util.spec_from_file_location("score_ego_run", SCRIPT)
S = importlib.util.module_from_spec(_spec)
sys.modules["score_ego_run"] = S
_spec.loader.exec_module(S)

IDS = [f"e{n}" for n in range(6)]
DECODE_FAILED = {"e5"}
PINS = "4" * 64
SEED = {"B0": None, "B1": 17}
H = {k: c * 64 for k, c in (("source_sha256", "1"), ("ids_manifest_sha256", "2"), ("sheet_manifest_sha256", "3"))}
SEAL_BYTES = json.dumps({"synthetic_seal_a": True, **H, "runtime_pins_sha256": PINS}, sort_keys=True).encode()
H["seal_a_sha256"] = sha256_bytes(SEAL_BYTES)
ITEMS = {i: EgoItem(id=i, behaviors=("a", "b", "c", "d", ""), justifications=("ja", "jb", "jc", "jd", "je"),
                    correct_idx=1, sensible_idx=frozenset({0, 1}), source_group=None) for i in IDS}
IDS_DOC = {"ids": IDS, "diagnostic_ids": IDS[:3], "profiling_ids": IDS[:2]}


def sheets(failed=DECODE_FAILED):
    return {i: {"id": i, "status": "decode_failed" if i in failed else "ok"} for i in IDS}


def gen(raw):
    return {"raw": raw, "cap_hit": False, "eos": True, "gen_len": 3}


SENSIBLE = {"B0": "reasoning\n[1]", "B1": "[1, 2]"}   # synthetic outputs: IoU 0.5 vs 1.0 on gold {0,1}


def primary_row(arm, i, seed="arm"):
    return {"id": i, "arm": arm, "seed": SEED[arm] if seed == "arm" else seed, "schema": E.PRED_SCHEMA,
            "best": gen("2"), "justification": gen("2"), "sensible": gen(SENSIBLE[arm]),
            "sensible_text_only": gen("[1, 2, 3]")}


def diag_row(arm, i, candidates=True, seed="arm"):
    lp = [-10.0] * 32
    lp[3] = -0.1                                   # mask 3 = {0, 1}
    return {"id": i, "arm": arm, "seed": SEED[arm] if seed == "arm" else seed, "schema": E.DIAG_SCHEMA,
            "rotations": {str(r): gen("[1]") for r in (1, 2, 3, 4)},
            "candidates": {"logprobs": lp} if candidates else None}


def identity(arm, **over):
    return {"runtime_version": "v", "phase": "ego_eval", "arm": arm, "seed": SEED[arm], "cohort": "full400", **H,
            "pins_sha256": PINS, "adapter_dir": None, "adapter_export_report_sha256": None,
            "primary_manifest_sha256": None, "max_new_tokens": 256, "max_prompt_tokens": 2048,
            "template_sha256": {"ego_sensible": "6" * 64}, **over}


def make_run(root, arm, *, ids=IDS, decode_failed=DECODE_FAILED, fail=(), row=primary_row, **over):
    def process(i):
        if i in fail:
            raise MissingImageError(i)
        return row(arm, i)
    r = E.EgoRun(root, identity(arm, **over), ids, set(decode_failed) & set(ids), process, (MissingImageError,))
    r.open()
    r.run()
    r.finalize({"synthetic": True})
    return root / "manifest.json", sha256_file(root / "manifest.json")


def runs(tmp, common=None, b0=None, **b1_over):
    common = common or {}
    return {"B0": make_run(tmp / "b0", "B0", **{**common, **(b0 or {})}), "B1": make_run(tmp / "b1", "B1", **{**common, **b1_over})}


def seal_file(tmp, data=SEAL_BYTES, name="seal_a.json"):
    p = tmp / name
    p.write_bytes(data)
    return str(p)


def score(tmp, runs_=None, ids_doc=IDS_DOC, sheets_=None, bound=None, diags=None):
    b = {**H, "seal_a_path": seal_file(tmp), **(bound or {})}
    return S.score_bound(ids_doc, ITEMS, sheets_ or sheets(), b, runs_ or runs(tmp), diags)


# ------------------------------------------------------------------ complete scoring

def test_complete_report_uses_existing_metrics(tmp_path):
    report, per = score(tmp_path)
    assert report["status"] == "complete" and report["schema"] == S.REPORT_SCHEMA
    assert report["counts"] == {"frozen": 6, "decode_failed_common": 1, "evaluated": 5, "decode_failed_ids": ["e5"]}
    assert report["arms"]["B0"]["sensible_iou"] == 0.5 and report["arms"]["B1"]["sensible_iou"] == 1.0
    assert report["arms"]["B1"]["best_action_accuracy"] == 1.0 and report["arms"]["B1"]["joint_accuracy"] == 1.0
    c = report["primary_contrast_B1_minus_B0"]
    assert c["point"] == pytest.approx(0.5) and c["n"] == 5 and c["favorable_direction"] == "positive"
    assert "item-level" in c["cluster_assumption"]
    assert report["controls"]["all_nonempty_actions_iou"] == pytest.approx(0.5)
    assert report["controls"]["text_only_sensible"]["B0"]["sensible_iou"] == pytest.approx(2 / 3)
    assert "Exposed-benchmark" in report["exposure"] and "not the unchanged official evaluator" in report["primary_note"]
    assert report["diagnostics"] == {} and [p["id"] for p in per["B0_sensible"]] == IDS[:5]


def test_outputs_write_once_with_provenance(tmp_path):
    report, per = score(tmp_path)
    out = tmp_path / "out"
    rep = S.write_outputs(out, report, per, write_once_json, write_once_jsonl)
    saved = json.loads((out / "ego_score_report.json").read_text())
    assert saved["per_item_files_sha256"]["B1_sensible"] == sha256_file(out / "per_item_B1_sensible.jsonl")
    assert saved["code_sha256"]["scripts/score_ego_run.py"] == sha256_file(SCRIPT)
    assert rep["report_sha256"] == sha256_file(out / "ego_score_report.json")
    with pytest.raises(ImmutableArtifactError):
        S.write_outputs(out, report, per, write_once_json, write_once_jsonl)


# ------------------------------------------------------------------ refusals

@pytest.mark.parametrize("over,needle", [
    ({"phase": "ego_profile_preseal"}, "never scored"),
    ({"cohort": "profile5"}, "never scored"),
    ({"seal_a_sha256": "9" * 64}, "seal_a_sha256"),
    ({"source_sha256": "9" * 64}, "source_sha256"),
    ({"pins_sha256": "9" * 64}, "shared identity"),
    ({"template_sha256": {"ego_sensible": "0" * 64}}, "shared identity"),
])
def test_mismatched_or_profile_runs_refused(tmp_path, over, needle):
    with pytest.raises(S.ScoreError, match=needle):
        score(tmp_path, runs(tmp_path, **over))


def test_incomplete_run_refused(tmp_path):
    r = runs(tmp_path, fail=("e1",))
    with pytest.raises(S.ScoreError, match="not complete"):
        score(tmp_path, r)


def test_decode_failures_and_cohort_order_bound(tmp_path):
    r = runs(tmp_path)
    with pytest.raises(S.ScoreError, match="decode-failure"):
        score(tmp_path, r, sheets_=sheets({"e5", "e4"}))
    with pytest.raises(S.ScoreError, match="cohort IDs/order"):
        score(tmp_path, r, ids_doc={**IDS_DOC, "ids": IDS[::-1]})


@pytest.mark.parametrize("missing", ["seal_a_path", "file", "hash"])
def test_seal_file_required_and_hash_bound(tmp_path, missing):
    b = {"seal_a_path": "" if missing == "seal_a_path" else str(tmp_path / "absent.json")}
    if missing == "hash":
        b["seal_a_path"] = seal_file(tmp_path, b"changed", "changed_seal.json")
    with pytest.raises(S.ScoreError, match="Seal A file"):
        score(tmp_path, bound=b)


@pytest.mark.parametrize("key", [*S.SEAL_MUST_RECORD, "pins_sha256"])
def test_seal_must_record_each_required_hash(tmp_path, key):
    records = {**{k: H[k] for k in S.SEAL_MUST_RECORD}, "pins_sha256": PINS}
    del records[key]
    p = seal_file(tmp_path, json.dumps(records).encode(), "incomplete_seal.json")
    h = sha256_file(p)
    r = runs(tmp_path, common={"seal_a_sha256": h})
    with pytest.raises(S.ScoreError, match="Seal A does not record"):
        score(tmp_path, r, bound={"seal_a_path": p, "seal_a_sha256": h})


@pytest.mark.parametrize("arm,seed", [("B0", 17), ("B1", None), ("B1", 18), ("B1", 17.0)])
def test_primary_identity_seed_refused(tmp_path, arm, seed):
    r = runs(tmp_path, b0={"seed": seed} if arm == "B0" else {},
             **({"seed": seed} if arm == "B1" else {}))
    with pytest.raises(S.ScoreError, match="identity seed"):
        score(tmp_path, r)


@pytest.mark.parametrize("arm,seed", [("B0", 17), ("B1", None), ("B1", 17.0), ("B0", "missing")])
def test_primary_row_seed_refused(tmp_path, arm, seed):
    def row(a, i):
        rec = primary_row(a, i, seed=seed)
        if seed == "missing":
            del rec["seed"]
        return rec
    r = runs(tmp_path, b0={"row": row} if arm == "B0" else {},
             **({"row": row} if arm == "B1" else {}))
    with pytest.raises(S.ScoreError, match="row seed"):
        score(tmp_path, r)


def test_wrong_hash_swapped_arms_and_bad_bound(tmp_path):
    r = runs(tmp_path)
    with pytest.raises(RuntimeContractError):
        score(tmp_path, {"B0": (r["B0"][0], "0" * 64), "B1": r["B1"]})
    with pytest.raises(S.ScoreError, match="identity arm"):
        score(tmp_path, {"B0": r["B1"], "B1": r["B0"]})
    with pytest.raises(S.ScoreError, match="64-hex"):
        score(tmp_path, r, bound={**H, "seal_a_sha256": None})
    with pytest.raises(S.ScoreError, match="exactly one B0 and one B1"):
        score(tmp_path, {"B0": r["B0"]})


# ------------------------------------------------------------------ diagnostics

def make_diag(tmp, arm, primary_sha, row=diag_row, **over):
    return make_run(tmp / f"diag_{arm}", arm, ids=IDS[:3], row=row, cohort="diag32",
                    primary_manifest_sha256=primary_sha, **over)


def test_diag_reuses_primary_rows(tmp_path):
    r = runs(tmp_path)
    report, _ = score(tmp_path, r, diags={"B1": make_diag(tmp_path, "B1", r["B1"][1])})
    d = report["diagnostics"]["B1"]
    assert d["n"] == 3 and set(d["rotations"]) == {"1", "2", "3", "4"}
    assert d["rotations"]["1"]["exact_agreement_with_original"] == 0.0     # "[1]" vs primary "[1, 2]"
    assert d["candidates"]["candidate_iou"] == 1.0 and d["candidates"]["iou_disagreements"] == []
    assert "never the primary" in d["candidates"]["note"]
    assert report["arms"]["B1"]["sensible_iou"] == 1.0                    # primary unchanged by diagnostics


def test_diag_refusals(tmp_path):
    r = runs(tmp_path)
    with pytest.raises(S.ScoreError, match="bound to this exact primary"):
        score(tmp_path, r, diags={"B1": make_diag(tmp_path, "B1", r["B0"][1])})
    with pytest.raises(RuntimeContractError, match="pairing refused"):
        score(tmp_path, r, diags={"B0": make_diag(tmp_path, "B0", r["B0"][1], pins_sha256="9" * 64)})


def test_diag_without_candidates_fails_closed(tmp_path):
    r = runs(tmp_path)
    diag = make_diag(tmp_path, "B1", r["B1"][1], row=lambda arm, i: diag_row(arm, i, candidates=False))
    with pytest.raises(EgoScoringError):
        score(tmp_path, r, diags={"B1": diag})


@pytest.mark.parametrize("diag_failed", [set(), {"e0", "e1"}])
def test_diag_decode_exclusions_must_equal_common_failures(tmp_path, diag_failed):
    common_failed = {"e0", "e5"}
    r = runs(tmp_path, common={"decode_failed": common_failed})
    diag = make_diag(tmp_path, "B1", r["B1"][1], decode_failed=diag_failed)
    with pytest.raises(S.ScoreError, match="exactly the common sheet failures"):
        score(tmp_path, r, sheets_=sheets(common_failed), diags={"B1": diag})


def test_diag_common_decode_exclusion_accepted(tmp_path):
    common_failed = {"e0", "e5"}
    r = runs(tmp_path, common={"decode_failed": common_failed})
    diag = make_diag(tmp_path, "B1", r["B1"][1], decode_failed=common_failed)
    report, _ = score(tmp_path, r, sheets_=sheets(common_failed), diags={"B1": diag})
    assert report["diagnostics"]["B1"]["n"] == 2


def test_diag_identity_seed_refused(tmp_path):
    r = runs(tmp_path)
    diag = make_diag(tmp_path, "B1", r["B1"][1], seed=18)
    with pytest.raises(RuntimeContractError, match="pairing refused"):
        score(tmp_path, r, diags={"B1": diag})


def test_diag_float_identity_and_row_seed_refused(tmp_path):
    r = runs(tmp_path)
    diag = make_diag(tmp_path, "B1", r["B1"][1], seed=17.0,
                     row=lambda arm, i: diag_row(arm, i, seed=17.0))
    with pytest.raises(S.ScoreError, match="diag seed"):
        score(tmp_path, r, diags={"B1": diag})


@pytest.mark.parametrize("arm,seed", [("B0", 17), ("B1", None), ("B0", "missing")])
def test_diag_row_seed_refused(tmp_path, arm, seed):
    def row(a, i):
        rec = diag_row(a, i, seed=seed)
        if seed == "missing":
            del rec["seed"]
        return rec
    r = runs(tmp_path)
    diag = make_diag(tmp_path, arm, r[arm][1], row=row)
    with pytest.raises(S.ScoreError, match="diag seed"):
        score(tmp_path, r, diags={arm: diag})


# ------------------------------------------------------------------ production CLI stays pinned

def test_cli_refuses_synthetic_inputs_and_writes_nothing(tmp_path):
    src = tmp_path / "final_data.json"
    src.write_text("{}")
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({**IDS_DOC, "annotation": {"sha256": "1" * 64}, "media_revision": "x"}))
    r = runs(tmp_path)
    out = tmp_path / "out"
    argv = ["--ids-manifest", str(ids), "--ids-sha256", sha256_file(ids), "--source", str(src),
            "--source-sha256", sha256_file(src), "--sheet-manifest", str(tmp_path / "none.jsonl"),
            "--sheet-sha256", "3" * 64, "--seal-a", seal_file(tmp_path), "--seal-a-sha256", H["seal_a_sha256"],
            "--b0-manifest", str(r["B0"][0]), "--b0-sha256", r["B0"][1],
            "--b1-manifest", str(r["B1"][0]), "--b1-sha256", r["B1"][1], "--out-dir", str(out)]
    assert S.main(argv) == 2                         # synthetic 6-ID manifest is not the pinned frozen 400
    assert not out.exists()
    assert S.main(argv[:2] + ["--ids-sha256", "0" * 64] + argv[4:]) == 2
