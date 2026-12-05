"""Native-evaluation artifacts, scorer compatibility, export verification guards, data-io label
separation (CPU, synthetic)."""

import json
import math

import pytest

torch = pytest.importorskip("torch")

from grounded_norm_sft.metrics.normlens import ScoringError, per_example, per_seed_values  # noqa: E402
from grounded_norm_sft.runtime import export as X  # noqa: E402
from grounded_norm_sft.runtime.data_io import (NORMLENS_INPUT_FIELDS, ImageLoader, normbank_input,  # noqa: E402
                                               normlens_input)
from grounded_norm_sft.runtime.errors import (ExportError, ImageIdentityError, MissingImageError,  # noqa: E402
                                              NonfiniteError, RuntimeContractError)
from grounded_norm_sft.runtime.evaluate import (dev_cond_nll, prediction_row, run_native_eval,  # noqa: E402
                                                write_eval_artifacts)
from grounded_norm_sft.serializer import MultiTokenAnswerError, QuarantineError  # noqa: E402

V, IDS, LETTERS = 20, [3, 4, 5], ("A", "B", "C")
LABEL = {"vote_probs": [0.2, 0.5, 0.3], "unique_mode": 1}


def logits_for(eid):
    g = torch.Generator().manual_seed(sum(map(ord, eid)))
    return torch.randn(V, generator=g)


def ok_fn(rec):
    return logits_for(rec["example_id"]), IDS, {"prompt_sha256": "p" + rec["example_id"]}


def test_prediction_row_scorer_compatible():
    row = prediction_row("e1", logits_for("e1"), IDS, LETTERS, seed=17, condition="image", task="normlens", arm="B1")
    assert math.isclose(sum(math.exp(x) for x in row["cond_logprobs"]), 1.0, rel_tol=1e-12)
    pe = per_example(row, LABEL)
    assert pe["full_nll"] == pytest.approx(pe["cond_nll"] - pe["log_valid_mass"], abs=1e-9)
    assert row["argmax_token_id"] == int(torch.argmax(logits_for("e1")))
    with pytest.raises(RuntimeContractError):
        prediction_row("e1", logits_for("e1"), [3, 4], LETTERS, seed=17, condition="image", task="normlens", arm="B1")
    with pytest.raises(RuntimeContractError):
        prediction_row("e1", logits_for("e1"), [3, 4, V], LETTERS, seed=17, condition="image", task="normlens", arm="B1")
    with pytest.raises(NonfiniteError):
        prediction_row("e1", logits_for("e1") * math.nan, IDS, LETTERS, seed=17, condition="image", task="normlens",
                       arm="B1")


def test_failures_recorded_never_dropped(tmp_path):
    def fn(rec):
        if rec["example_id"] == "bad":
            raise MissingImageError("bad: image missing")
        return ok_fn(rec)

    recs = [{"example_id": i} for i in ("a", "bad", "c")]
    rows, fails, _ = run_native_eval(recs, fn, LETTERS, seed=17, condition="image", task="normlens", arm="B1")
    assert [r["example_id"] for r in rows] == ["a", "c"] and fails[0]["error_type"] == "MissingImageError"
    man = write_eval_artifacts(tmp_path / "ev", rows, fails, ["a", "bad", "c"], {"complete": True, "expected": 0})
    assert man["complete"] is False and man["failed"] == 1 and man["expected"] == 3
    assert man["provenance"] == {"complete": True, "expected": 0}  # nested; cannot override computed fields
    with pytest.raises(ScoringError):
        per_seed_values(rows, {i: LABEL for i in ("a", "bad", "c")}, ["a", "bad", "c"])
    with pytest.raises(RuntimeContractError):
        write_eval_artifacts(tmp_path / "ev", rows, fails, ["a", "bad", "c"], {})


def test_artifact_id_validation(tmp_path):
    rows = [prediction_row("a", logits_for("a"), IDS, LETTERS, seed=None, condition="image", task="normlens", arm="B0")]
    with pytest.raises(RuntimeContractError):
        write_eval_artifacts(tmp_path / "e1", [], [], [], {})
    with pytest.raises(RuntimeContractError):
        write_eval_artifacts(tmp_path / "e2", rows, [], ["a", "a"], {})
    dup_fail = [{"example_id": "b"}, {"example_id": "b"}]
    with pytest.raises(RuntimeContractError):
        write_eval_artifacts(tmp_path / "e3", rows, dup_fail, ["a", "b"], {})
    with pytest.raises(RuntimeContractError):
        write_eval_artifacts(tmp_path / "e4", rows, [], ["b"], {})
    man = write_eval_artifacts(tmp_path / "e5", rows, [], ["a"], {})
    assert man["complete"] is True


def test_systematic_errors_stop():
    def multi(rec):
        raise MultiTokenAnswerError("A is two tokens")

    with pytest.raises(MultiTokenAnswerError):
        run_native_eval([{"example_id": "a"}], multi, LETTERS, seed=None, condition="image", task="normlens", arm="B0")

    def quarantine(rec):
        raise QuarantineError("too long")

    with pytest.raises(RuntimeContractError, match="consecutive"):
        run_native_eval([{"example_id": str(i)} for i in range(10)], quarantine, LETTERS, seed=None,
                        condition="image", task="normlens", arm="B0")


def test_dev_cond_nll_matches_manual():
    ids = ["a", "b", "c"]
    rows = [prediction_row(i, logits_for(i), IDS, LETTERS, seed=17, condition="image", task="normlens", arm="B1")
            for i in ids]
    labels = {i: LABEL for i in ids}
    manual = sum(per_example(r, LABEL)["cond_nll"] for r in rows) / 3
    assert dev_cond_nll(rows, labels, ids) == pytest.approx(manual)


def test_inputs_exclude_labels():
    ex = {"example_id": "e", "image": "x.jpg", "action": "Wave.", "rgb_sha256": "0" * 64, "vote_probs": [1, 0, 0],
          "unique_mode": 0, "group_id": "g", "split": "test", "votes": [0], "source_records": [{"x": 1}]}
    assert set(normlens_input(ex)) == set(NORMLENS_INPUT_FIELDS)
    assert "vote_probs" not in json.dumps(normlens_input(ex))
    nb = {"example_id": "n", "setting": "s", "behavior": "b", "constraints": "c", "label_probs": [1, 0, 0],
          "split": "train"}
    assert set(normbank_input(nb)) == {"example_id", "setting", "behavior", "constraints"}


def test_image_loader_missing_and_identity(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    loader = ImageLoader(tmp_path)
    with pytest.raises(MissingImageError):
        loader.load({"example_id": "e", "image": "absent.jpg", "rgb_sha256": "0" * 64})
    PIL.new("RGB", (8, 8), (1, 2, 3)).save(tmp_path / "x.png")
    with pytest.raises(ImageIdentityError):
        loader.load({"example_id": "e", "image": "x.png", "rgb_sha256": "0" * 64})


# ------------------------------------------------------------------ export
FIX = ["f1", "f2"]


def out(vals=None, argmax=7):
    vals = vals or {}
    return {k: {"full_logprobs": vals.get(k, [-1.0, -2.0, -3.0]), "argmax_token_id": argmax} for k in FIX}


def test_export_tolerance_rules():
    assert X.export_tolerance(0.0) == 1e-6
    assert X.export_tolerance(1e-6) == pytest.approx(1e-5)
    for bad in (2e-4, math.nan, math.inf, -1.0):
        with pytest.raises(ExportError):
            X.export_tolerance(bad)


def test_fixture_validation_fails_closed():
    with pytest.raises(ExportError):
        X.max_abs_diff({}, {}, [], 3)
    with pytest.raises(ExportError):
        X.max_abs_diff(out(), out({"f1": [math.nan, -1.0, -2.0]}), FIX, 3)
    with pytest.raises(ExportError):
        X.max_abs_diff(out(), out({"f1": [-1.0, -2.0]}), FIX, 3)
    with pytest.raises(ExportError):
        X.max_abs_diff(out(), {"f1": out()["f1"]}, FIX, 3)
    with pytest.raises(ExportError):
        X.max_abs_diff(out(), out(argmax=-1), FIX, 3)
    assert X.max_abs_diff(out(), out({"f2": [-1.0, -2.0, -3.5]}), FIX, 3) == pytest.approx(0.5)


def test_reload_comparison():
    ref = out()
    near = out({"f1": [-1.0 + 5e-7, -2.0, -3.0]})
    assert X.verify_reloads(ref, 0.0, [lambda: near, lambda: ref], FIX, 3)["passed"]
    with pytest.raises(ExportError):
        X.verify_reloads(ref, 0.0, [lambda: ref], FIX, 3)
    with pytest.raises(ExportError):
        X.verify_reloads(ref, 0.0, [lambda: ref, lambda: out(argmax=8)], FIX, 3)
    with pytest.raises(ExportError):
        X.verify_reloads(ref, 0.0, [lambda: ref, lambda: out({"f1": [-1.1, -2.0, -3.0]})], FIX, 3)
    with pytest.raises(ExportError):
        X.verify_reloads(ref, 0.0, [lambda: ref, lambda: {}], FIX, 3)
    with pytest.raises(ExportError):
        X.compare_to_reference(ref, ref, math.nan, FIX, 3)


def test_repeat_floor():
    floor, runs = X.native_repeat_floor(lambda m: out(), None, 3, FIX, 3)
    assert floor == 0.0 and len(runs) == 3
    flip = iter([7, 8, 7, 8, 7, 8])
    with pytest.raises(ExportError, match="argmax"):
        X.native_repeat_floor(lambda m: out(argmax=next(flip)), None, 3, FIX, 3)


def test_adapter_equality_guards():
    a = {"x.lora_A.weight": torch.ones(2, 2)}
    assert X.assert_adapter_equal(a, {k: v.clone() for k, v in a.items()})["bitwise_equal"]
    for bad in ({}, {"x.lora_A.weight": torch.ones(2, 2).bfloat16()}, {"x.lora_A.weight": torch.zeros(2, 2)},
                {"y": torch.ones(2, 2)}):
        with pytest.raises(ExportError):
            X.assert_adapter_equal(a, bad)
    with pytest.raises(ExportError):
        X.assert_adapter_equal({}, {})


def test_native_source_and_hook_checks():
    m = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert X.assert_native_source(m)["hooks"] == []

    def project_hook(mod, inp, outp):
        return None

    project_hook.__module__ = "grounded_norm_sft.runtime.fake"
    h = m[0].register_forward_hook(project_hook)
    with pytest.raises(ExportError, match="hooks"):
        X.assert_native_source(m)
    h.remove()
    m[0].forward = lambda x: x
    with pytest.raises(ExportError, match="monkeypatch"):
        X.assert_native_source(m)

    class Injected(torch.nn.Module):
        pass

    Injected.__module__ = "grounded_norm_sft.runtime.fake"
    m2 = torch.nn.Sequential(Injected())
    with pytest.raises(ExportError, match="project module class"):
        X.assert_native_source(m2)
