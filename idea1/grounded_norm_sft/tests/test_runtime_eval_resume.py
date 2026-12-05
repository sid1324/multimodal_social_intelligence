"""Per-ID resumable native evaluation (CPU, synthetic logits and clock; no model, no GPU)."""

import pytest

torch = pytest.importorskip("torch")

from grounded_norm_sft.io_utils import ImmutableArtifactError, write_once_json  # noqa: E402
from grounded_norm_sft.metrics.normlens import per_seed_values  # noqa: E402
from grounded_norm_sft.runtime import evaluate as EV  # noqa: E402
from grounded_norm_sft.runtime.errors import (MissingImageError, NonfiniteError,  # noqa: E402
                                              RuntimeContractError)
from grounded_norm_sft.runtime.train import Budget  # noqa: E402

IDS = [f"e{k}" for k in range(6)]
RECORDS = [{"example_id": i} for i in IDS]
LETTERS, ANS = ("A", "B", "C"), [3, 4, 5]
IDENTITY = {"arm": "B0", "task": "normlens", "split": "dev", "condition": "image", "pins_sha256": "p"}


class Logits:
    def __init__(self, fail=(), nan=(), clock=None):
        self.calls, self.fail, self.nan, self.clock = [], set(fail), set(nan), clock

    def __call__(self, rec):
        i = rec["example_id"]
        self.calls.append(i)
        if self.clock is not None:
            self.clock[0] += 3.0
        if i in self.fail:
            raise MissingImageError(f"{i}: image missing")
        g = torch.Generator().manual_seed(int(i[1:]))
        x = torch.randn(10, generator=g)
        if i in self.nan:
            x[0] = float("nan")
        return x, ANS, {"prompt_sha256": "h" + i}


class Scripted:
    def __init__(self, answers):
        self.answers = list(answers)

    def allows(self, reserve):
        return self.answers.pop(0) if self.answers else True


def make(root, fn, budget=None, identity=IDENTITY, records=RECORDS, reserve=0.0):
    r = EV.ResumableNativeEval(root, identity, records, fn, LETTERS, seed=None, condition="image", task="normlens",
                               arm="B0", budget=budget, first_forward_reserve_s=reserve)
    r.open()
    return r


def files(root):
    return {n: (root / n).read_bytes() for n in ("predictions.jsonl", "failures.jsonl", "manifest.json")}


def reference(tmp_path, fn=None):
    r = make(tmp_path / "ref", fn or Logits())
    assert r.run()["status"] == "items_complete"
    return r.finalize({"attempt": "ref"}), files(tmp_path / "ref")


def test_interrupted_resume_never_recomputes(tmp_path):
    ref_man, ref_bytes = reference(tmp_path)
    fn = Logits()
    r = make(tmp_path / "run", fn, budget=Scripted([True, True, False]))
    res = r.run()
    assert res["status"] == "paused" and res["remaining"] == 4 and fn.calls == ["e0", "e1"]
    with pytest.raises(RuntimeContractError, match="unaccounted"):
        r.finalize({})
    fn2 = Logits()
    r2 = make(tmp_path / "run", fn2)  # new reservation, same scientific identity -> same directory
    assert r2.run()["status"] == "items_complete" and fn2.calls == IDS[2:]
    assert r2.finalize({"attempt": 2}) == ref_man and files(tmp_path / "run") == ref_bytes


def test_zero_budget_runs_no_forward(tmp_path):
    fn = Logits()
    res = make(tmp_path / "run", fn, budget=Scripted([False])).run()
    assert res == {"status": "paused", "reason": "time cap", "remaining": 6} and fn.calls == []


def test_budget_checked_before_each_forward_with_reserve(tmp_path):
    clock = [0.0]
    fn = Logits(clock=clock)
    res = make(tmp_path / "run", fn, budget=Budget(10.0, clock=lambda: clock[0]), reserve=4.0).run()
    assert res["status"] == "paused" and fn.calls == ["e0", "e1", "e2"]  # remaining 10,7,4 >= 4; then 1 < 4


def test_changed_identity_refused(tmp_path):
    make(tmp_path / "run", Logits(), budget=Scripted([True, False])).run()
    with pytest.raises(RuntimeContractError, match="different run identity"):
        make(tmp_path / "run", Logits(), identity={**IDENTITY, "seal_a_sha256": "other"})


def test_failures_recorded_and_stop_errors_propagate(tmp_path):
    r = make(tmp_path / "run", Logits(fail={"e2"}))
    r.run()
    man = r.finalize({})
    assert man["complete"] is False and man["failed"] == 1 and man["predicted"] == 5
    fn = Logits(nan={"e1"})
    r2 = make(tmp_path / "nan", fn)
    with pytest.raises(NonfiniteError):
        r2.run()
    assert r2.state("e1") is None and r2.state("e0") == "item"  # no artifact for the stopped example
    many = [{"example_id": f"e{k}"} for k in range(EV.MAX_CONSECUTIVE_FAILURES + 2)]
    with pytest.raises(RuntimeContractError, match="consecutive"):
        make(tmp_path / "many", Logits(fail={r["example_id"] for r in many}), records=many).run()
    with pytest.raises(RuntimeContractError, match="nonempty and unique"):
        make(tmp_path / "dup", Logits(), records=RECORDS + RECORDS[:1])


def test_predictions_are_scorer_compatible(tmp_path):
    man, b = reference(tmp_path)
    import json

    rows = [json.loads(x) for x in b["predictions.jsonl"].decode().splitlines()]
    labels = {i: {"vote_probs": [0.2, 0.5, 0.3], "unique_mode": 1} for i in IDS}
    assert set(per_seed_values(rows, labels, IDS)[None]) == set(IDS)
    assert man["expected_ids"] == IDS and "provenance" not in man
    receipt = json.loads((tmp_path / "ref" / "eval_receipt_000.json").read_text())
    assert receipt["provenance"] == {"attempt": "ref"}


def test_corrupt_or_foreign_artifacts_refused(tmp_path):
    r = make(tmp_path / "run", Logits())
    r.run()
    p = r._path("items", "e3")
    p.write_bytes(p.read_bytes().replace(b'"seed"', b'"seed" ', 1))
    with pytest.raises(ImmutableArtifactError):  # sidecar hash mismatch
        r.finalize({})
    r2 = make(tmp_path / "foreign", Logits(), budget=Scripted([False]))
    r2.run()
    for i in IDS:
        row = EV.prediction_row(i, torch.zeros(10), ANS, LETTERS, seed=17, condition="image", task="normlens",
                                arm="B1")
        write_once_json(r2._path("items", i), row)
    with pytest.raises(RuntimeContractError, match="does not belong"):
        r2.finalize({})


def test_item_and_failure_for_same_id_refused(tmp_path):
    r = make(tmp_path / "run", Logits())
    r.run()
    write_once_json(r._path("failures", "e0"), {"example_id": "e0", "error": "planted"})
    with pytest.raises(RuntimeContractError, match="both a prediction and a failure"):
        r.finalize({})
    with pytest.raises(RuntimeContractError, match="both a prediction and a failure"):
        make(tmp_path / "run", Logits()).run()


@pytest.mark.parametrize("crash_on", ["failures.jsonl", "manifest.json"])
def test_partial_finalization_recovers_identically(tmp_path, monkeypatch, crash_on):
    ref_man, ref_bytes = reference(tmp_path, Logits(fail={"e4"}))
    r = make(tmp_path / "run", Logits(fail={"e4"}))
    r.run()
    real = EV._write_or_verify

    def crashing(path, data):
        if path.name == crash_on:
            raise KeyboardInterrupt("simulated crash")
        return real(path, data)

    monkeypatch.setattr(EV, "_write_or_verify", crashing)
    with pytest.raises(KeyboardInterrupt):
        r.finalize({})
    monkeypatch.setattr(EV, "_write_or_verify", real)
    assert make(tmp_path / "run", Logits()).finalize({}) == ref_man and files(tmp_path / "run") == ref_bytes


def test_finalize_sidecar_recovery_and_differing_bytes(tmp_path):
    r = make(tmp_path / "run", Logits())
    r.run()
    man = r.finalize({})
    (tmp_path / "run" / "manifest.json.sha256").unlink()
    assert r.finalize({}) == man and (tmp_path / "run" / "manifest.json.sha256").exists()
    p = tmp_path / "run" / "predictions.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(RuntimeContractError, match="refusing to replace"):
        r.finalize({})
