"""Ego runtime on CPU with fake serializer/generator: gold stripping, call dependency rules,
EOS/terminator/cap flags, media requirements, per-ID resume without replacement, scorer
compatibility, and Ego gates. No model, no GPU, no downloads."""

import copy
import datetime as dt
import json
from types import SimpleNamespace

import pytest

from grounded_norm_sft.constants import EGO_SOURCE_SHA256, REMOTE_ROOT, ALLOCATION
from grounded_norm_sft.data.egonormia import validate_item
from grounded_norm_sft.hashing import sha256_file, sha256_text
from grounded_norm_sft.metrics.ego import per_item
from grounded_norm_sft.runtime import ego as E
from grounded_norm_sft.runtime import gates, launcher
from grounded_norm_sft.runtime.errors import (GateError, ImageIdentityError, MissingImageError,
                                              RuntimeContractError)
from grounded_norm_sft.runtime.pins import load_pins, project_root

BEH = ["wave hello", "ignore them", "take a photo", "offer help", ""]
JUS = ["it is polite", "privacy", "it is rude", "kindness", ""]
SHEET = object()


def item(i="x_1-00", correct=3, sensibles=(0, 3)):
    return validate_item({"id": i, "behaviors": BEH, "justifications": JUS, "correct": correct,
                          "sensibles": list(sensibles)}, "egonormia_final_data_1853_v1")


class FakeSer:
    def __init__(self):
        self.calls = []

    def ego(self, task, item_id, text, image, *, text_only, visual_range=None):
        if (image is None) != text_only:
            raise AssertionError("condition mismatch")
        self.calls.append({"task": task, "text": text, "image": image, "text_only": text_only,
                           "visual_range": visual_range})
        return SimpleNamespace(task=task, text=text, prompt_sha256=sha256_text(text))


def fake_gen(script):
    def g(ser):
        raw = script[ser.task]
        return {"raw": raw, "cap_hit": False, "eos": True, "gen_len": len(raw), "prompt_sha256": ser.prompt_sha256}
    return g


def test_inputs_strip_gold():
    inp = E.inputs_from_items({"x_1-00": item()}, ["x_1-00"])["x_1-00"]
    assert set(vars(inp)) == {"id", "behaviors", "justifications"}
    with pytest.raises(RuntimeContractError):
        E.inputs_from_items({}, ["missing"])


def test_valid_best_uses_model_selected_behavior():
    ser = FakeSer()
    inp = E.inputs_from_items({"x_1-00": item()}, ["x_1-00"])["x_1-00"]
    row = E.run_item(inp, SHEET, ser, fake_gen({"ego_best": "because\n3", "ego_justification": "2",
                                               "ego_sensible": "[1, 4]", "ego_sensible_text_only": "[]"}),
                     "primary", "B0", None)
    tasks = [c["task"] for c in ser.calls]
    assert tasks == ["ego_best", "ego_justification", "ego_sensible", "ego_sensible_text_only"]
    assert '"take a photo" is selected' in ser.calls[1]["text"]
    for c in ser.calls[:3]:
        assert c["image"] is SHEET and c["text_only"] is False and c["visual_range"] == (512, 512)
    assert ser.calls[3]["image"] is None and ser.calls[3]["text_only"] is True
    assert row["justification_selected_index"] == 2 and row["schema"] == "ego_pred_v1"
    scored = per_item(item(), row)
    assert scored["justification_attempted"] and scored["iou"] == 1.0


def test_invalid_best_skips_only_justification():
    ser = FakeSer()
    inp = E.inputs_from_items({"x_1-00": item()}, ["x_1-00"])["x_1-00"]
    row = E.run_item(inp, SHEET, ser, fake_gen({"ego_best": "I think B", "ego_sensible": "[2]",
                                               "ego_sensible_text_only": "[1]"}), "primary", "B0", None)
    assert row["justification"] is None and row["justification_selected_index"] is None
    assert [c["task"] for c in ser.calls] == ["ego_best", "ego_sensible", "ego_sensible_text_only"]
    scored = per_item(item(), row)
    assert scored["action_correct"] == 0.0 and scored["justification_attempted"] is False


def test_none_candidate_selected_renders_none():
    ser = FakeSer()
    inp = E.inputs_from_items({"x_1-00": item()}, ["x_1-00"])["x_1-00"]
    E.run_item(inp, SHEET, ser, fake_gen({"ego_best": "5", "ego_justification": "5", "ego_sensible": "[5]",
                                          "ego_sensible_text_only": "[5]"}), "primary", "B0", None)
    assert '"None" is selected' in ser.calls[1]["text"]


def test_diag_mode_rotations_and_candidates_only():
    ser, seen = FakeSer(), []
    inp = E.inputs_from_items({"x_1-00": item()}, ["x_1-00"])["x_1-00"]
    row = E.run_item(inp, SHEET, ser, fake_gen({"ego_sensible": "[1]"}), "diag", "B0", None,
                     candidates=lambda s: seen.append(s) or {"logprobs": [0.0] * 32})
    assert set(row["rotations"]) == {"1", "2", "3", "4"} and len(seen) == 1 and row["schema"] == "ego_diag_v1"
    assert all(c["task"] == "ego_sensible" for c in ser.calls) and len(ser.calls) == 5
    assert repr(BEH[1:] + BEH[:1]) in ser.calls[1]["text"]  # rotation 1 displays original (j+1)%5
    assert "best" not in row and "sensible" not in row  # primary generation is never re-run here


class CharTok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(f"<{i}>" if i >= 1000 else chr(i) for i in ids)


def test_gen_record_eos_terminator_cap_flags():
    tok = CharTok()
    r = E.gen_record([ord("1"), 248046, ord("x"), ord("y")], tok, [248044], 248046, 4, {})
    assert r["raw"] == "1" and r["eos"] is False and r["terminator_position"] == 1
    assert r["tokens_after_turn_end"] == 2 and r["cap_hit"] is True and r["raw_full"].endswith("xy")
    r = E.gen_record([ord("2"), 248044], tok, [248044], 248046, 4, {})
    assert r["eos"] is True and r["cap_hit"] is False and r["raw"] == "2" and r["eos_position"] == 1
    r = E.gen_record([ord("3")], tok, [248044], 248046, 4, {})
    assert r["eos"] is False and r["cap_hit"] is False and r["terminator_position"] is None
    with pytest.raises(RuntimeContractError):
        E.gen_record([1] * 5, tok, [248044], 248046, 4, {})


def test_sheet_requirements(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    loader = E.SheetLoader()
    with pytest.raises(MissingImageError):
        loader.load({"id": "a", "sheet_path": str(tmp_path / "none.png"), "sheet_sha256": "0" * 64})
    p = tmp_path / "s.png"
    Image.new("RGB", (512, 512)).save(p)
    with pytest.raises(ImageIdentityError, match="sha256"):
        loader.load({"id": "a", "sheet_path": str(p), "sheet_sha256": "0" * 64})
    with pytest.raises(ImageIdentityError, match="size"):
        loader.load({"id": "a", "sheet_path": str(p), "sheet_sha256": sha256_file(p)})
    q = tmp_path / "ok.png"
    Image.new("RGB", (1024, 512)).save(q)
    assert loader.load({"id": "a", "sheet_path": str(q), "sheet_sha256": sha256_file(q)}).size == (1024, 512)
    man = tmp_path / "sheets.jsonl"
    man.write_text(json.dumps({"id": "a", "status": "ok"}) + "\n")
    with pytest.raises(RuntimeContractError, match="no sheet record"):
        E.load_sheet_manifest(man, sha256_file(man), ["a", "b"])


def test_real_ids_manifest_cohorts():
    p = project_root() / "provenance/egonormia_eval_ids_v1.json"
    doc = E.load_ids_manifest(p, sha256_file(p))
    assert [len(E.cohort_ids(doc, c)) for c in ("profile5", "diag32", "full400")] == [5, 32, 400]
    with pytest.raises(RuntimeContractError):
        E.load_ids_manifest(p, "0" * 64)


class Scripted:
    def __init__(self, answers):
        self.answers = list(answers)

    def allows(self, reserve):
        return self.answers.pop(0) if self.answers else True


def _run(tmp_path, process, ids, budget=None, identity=None, decode_failed=()):
    r = E.EgoRun(tmp_path / "ego", identity or {"arm": "B0"}, ids, set(decode_failed), process,
                 (MissingImageError,), budget=budget)
    r.open()
    return r


def test_resume_never_redoes_or_replaces(tmp_path):
    ids = ["a", "b", "c", "d"]
    calls = []

    def process(i):
        calls.append(i)
        if i == "b":
            raise MissingImageError("b: sheet missing")
        return {"id": i, "arm": "B0"}

    r = _run(tmp_path, process, ids, budget=Scripted([True, True, False]), decode_failed=["d"])
    assert r.run()["status"] == "paused" and calls == ["a", "b"]
    with pytest.raises(RuntimeContractError, match="unaccounted"):
        r.finalize({})
    r2 = _run(tmp_path, process, ids, decode_failed=["d"])
    assert r2.run()["status"] == "items_complete" and calls == ["a", "b", "c"]
    man = r2.finalize({"complete": True})
    assert man["complete"] is False and man["predicted"] == 2 and man["failed"] == 1
    assert man["decode_failed"] == ["d"] and "provenance" not in man  # per-attempt data lives in receipts
    receipt = json.loads((tmp_path / "ego" / "finalize_receipt_000.json").read_text())
    assert receipt["provenance"] == {"complete": True}  # cannot override computed manifest fields
    assert receipt["manifest_sha256"] == sha256_file(tmp_path / "ego" / "manifest.json")
    rows = [json.loads(x) for x in (tmp_path / "ego" / "predictions.jsonl").read_text().splitlines()]
    assert [x["id"] for x in rows] == ["a", "c"]
    with pytest.raises(RuntimeContractError, match="different run identity"):
        _run(tmp_path, process, ids, identity={"arm": "B1"})


def test_systematic_and_contract_errors_stop(tmp_path):
    def missing(i):
        raise MissingImageError("x")

    with pytest.raises(RuntimeContractError, match="consecutive"):
        _run(tmp_path, missing, [str(i) for i in range(10)]).run()

    def wrong_id(i):
        return {"id": "other"}

    with pytest.raises(RuntimeContractError):
        _run(tmp_path / "w", wrong_id, ["a"]).run()

    def boom(i):
        raise ValueError("unexpected")

    with pytest.raises(ValueError):  # non-row errors are never recorded as item failures
        _run(tmp_path / "v", boom, ["a"]).run()


# ------------------------------------------------------------------ gates
NOW = dt.datetime(2026, 10, 22, 20, 0, tzinfo=dt.timezone.utc)


def filled_pins():
    pins = copy.deepcopy(load_pins()[0])
    for k in pins["runtime_gates_open"]:
        pins["runtime_gates_open"][k] = "test-only"
    pins["model"]["processor_and_chat_template_sha256"] = "0" * 64
    pins["model"]["safetensors_shard_sha256"] = {"m.safetensors": "0" * 64}
    pins["psc"]["approved_su_budget"] = 1.0
    return pins


def ego_launch(phase="ego_profile_preseal", arm="B0", cohort="profile5", **ego_extra):
    l = {"schema": gates.LAUNCH_SCHEMA, "phase": phase, "arm": arm, "seed": None if arm == "B0" else 17,
         "authorization": {"approval_path": "/a.json", "approval_sha256": "1" * 64, "reservation_id": "r"},
         "job": {"account": ALLOCATION, "partition": "GPU-shared", "gres": "gpu:h100-80:1", "remote_root": REMOTE_ROOT,
                 "time_limit_minutes": 30, "stop_margin_minutes": 5},
         "paths": {"output_root": REMOTE_ROOT + "/runs/ego", "model_dir": "/m", "python": "/p"},
         "rights_attestation": {"attested_by": "user", "attested_at": "2026-10-21T00:00:00Z",
                                "datasets": ["egonormia"], "statement": "User attests permissions complete."},
         "ego": {"cohort": cohort, "source_path": "/s.json", "source_sha256": EGO_SOURCE_SHA256,
                 "ids_manifest_path": "/i.json", "ids_manifest_sha256": "2" * 64, "sheet_manifest_path": "/h.jsonl",
                 "sheet_manifest_sha256": "3" * 64, "max_prompt_tokens": 2048, "first_item_reserve_minutes": 5,
                 **ego_extra}}
    if phase == "ego_eval":
        l["seal_a"] = {"path": "/seal.json", "sha256": "4" * 64}
    return l


def chk(launch, pins=None):
    return gates.check_launch(launch, launch["phase"], pins or filled_pins(), "a" * 64, env=None, now=NOW,
                              check_files=False)


def test_ego_gates_profile_and_eval():
    assert chk(ego_launch())["phase"] == "ego_profile_preseal"
    with pytest.raises(GateError, match="cohort"):
        chk(ego_launch(cohort="full400"))
    open_pins = copy.deepcopy(load_pins()[0])
    open_pins["model"]["processor_and_chat_template_sha256"] = None
    with pytest.raises(GateError, match="GATE pins"):
        chk(ego_launch(), pins=open_pins)
    assert chk(ego_launch("ego_eval", cohort="full400"))["arm"] == "B0"
    no_seal = ego_launch("ego_eval", cohort="full400")
    del no_seal["seal_a"]
    with pytest.raises(GateError, match="GATE seal_a"):
        chk(no_seal)
    with pytest.raises(GateError, match="adapter_dir"):
        chk(ego_launch("ego_eval", arm="B1", cohort="full400"))
    with pytest.raises(GateError, match="primary_manifest"):
        chk(ego_launch("ego_eval", cohort="diag32"))
    with pytest.raises(GateError, match="source_sha256"):
        chk(ego_launch(source_sha256="0" * 64))
    with pytest.raises(GateError, match="max_prompt_tokens"):
        chk(ego_launch(max_prompt_tokens=float("inf")))
    bad = ego_launch()
    bad["rights_attestation"]["datasets"] = ["normlens"]
    with pytest.raises(GateError, match="GATE rights"):
        chk(bad)
    for arm in ("H-T", "B0-cal"):
        with pytest.raises(GateError):
            chk(ego_launch(arm=arm))
    assert launcher.PHASE_COMMAND["ego_eval"] == launcher.PHASE_COMMAND["ego_profile_preseal"] == "ego"
