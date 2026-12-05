"""Dev checkpoint selection survives pauses/crashes using tiny synthetic CPU forwards only."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from grounded_norm_sft.io_utils import read_json, write_once_json  # noqa: E402
from grounded_norm_sft.runtime import evaluate as EV  # noqa: E402
from grounded_norm_sft.runtime.errors import MissingImageError, RuntimeContractError  # noqa: E402
from grounded_norm_sft.runtime.model import set_train_mode  # noqa: E402
from grounded_norm_sft.runtime.runner import _run_dev_eval  # noqa: E402
from grounded_norm_sft.runtime.train import B1Trainer, Budget, TrainingRun  # noqa: E402
from grounded_norm_sft.schedules import build_training_schedule  # noqa: E402

IDENTITY = {"arm": "B1", "seed": 17, "pins_sha256": "pins", "seal_a_sha256": "seal",
            "normlens_manifest_sha256": "nl", "normbank_manifest_sha256": "nb"}
DEV = [{"example_id": f"dev-{i}"} for i in range(5)]
IDS = [r["example_id"] for r in DEV]
LABELS = {i: {"vote_probs": [0.2, 0.5, 0.3], "unique_mode": 1} for i in IDS}


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(-0.2, 0.2, 12))
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Linear(1, 1).requires_grad_(False)
        set_train_mode(self)

    def logits(self, rec):
        return self.w * torch.roll(torch.arange(1, 13).float(), sum(map(ord, rec["example_id"])) % 12)

    def forward(self, task, rec):
        assert self.training and not self.model.visual.training
        return self.logits(rec), ([3, 4, 5] if task == "normlens" else [6, 7, 8])


def make(root, *, epochs=3, budget=None, clock=None, interrupt_id=None, identity=None):
    model, calls = Tiny(), []
    identity = {**(identity or IDENTITY), "epochs": epochs}
    nl = [f"nl-{i}" for i in range(16)]
    schedule = build_training_schedule(nl, ["nb"], 17, epochs, "B1")
    trainer = B1Trainer([("w", model.w)], model, schedule,
                        {i: {"example_id": i} for i in nl}, {i: [0.2, 0.5, 0.3] for i in nl},
                        {"nb": {"example_id": "nb"}}, {"nb": [0.4, 0.4, 0.2]})

    def dev(epoch, ck):
        def forward(rec):
            assert not model.training and not model.model.visual.training
            eid = rec["example_id"]
            if eid == interrupt_id:
                raise KeyboardInterrupt("synthetic interruption")
            calls.append((epoch, eid))
            if clock is not None:
                clock[0] += 1.0
            with torch.no_grad():
                return model.logits(rec), [3, 4, 5], {"prompt_sha256": "prompt-" + eid}

        return _run_dev_eval(model, root / f"dev_epoch{epoch}", identity, epoch, ck, DEV, forward, LABELS,
                             budget=budget, reserve_s=1.0, provenance={"attempt": "synthetic"})

    return TrainingRun(root, identity, trainer, dev, budget=budget), model, calls


def finish(root, **kwargs):
    run, model, calls = make(root, **kwargs)
    run.open(resume=root.exists())
    assert run.run()["status"] == "complete"
    return run, model.w.detach().clone(), calls


def assert_selection_equal(actual, reference):
    assert actual["selected_epoch"] == reference["selected_epoch"]
    assert actual["dev_cond_nll"] == reference["dev_cond_nll"]


def test_interrupt_mid_dev_resumes_ids_and_preserves_selection(tmp_path):
    ref, weights, _ = finish(tmp_path / "ref")
    root = tmp_path / "run"
    run, model, calls = make(root, interrupt_id="dev-2")
    run.open(resume=False)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert calls == [(0, i) for i in IDS[:2]]
    assert run.next_update == 1 and run.pending[0] == 0 and model.training
    resumed, resumed_weights, calls2 = finish(root)
    assert calls2 == [(0, i) for i in IDS[2:]] + [(e, i) for e in (1, 2) for i in IDS]
    assert torch.equal(resumed_weights, weights)
    assert_selection_equal(resumed.select(), ref.select())


@pytest.mark.parametrize("epochs", [1, 3])
def test_dev_budget_pause_retains_pending_and_performs_no_next_update(tmp_path, epochs):
    root = tmp_path / "run"
    clock = [0.0]
    budget = Budget(3.0, clock=lambda: clock[0])
    run, model, calls = make(root, epochs=epochs, budget=budget, clock=clock)
    run.open(resume=False)
    result = run.run()
    assert result["status"] == "paused" and result["pending_dev_epoch"] == 0
    assert run.next_update == 1 and run.trainer.scheduler.last_epoch == 1
    assert calls == [(0, i) for i in IDS[:3]] and model.training
    assert not (root / "dev_results" / "epoch0.json").exists()
    assert not (root / "selection.json").exists()
    with pytest.raises(RuntimeContractError, match="no pending dev"):
        run.select()
    before = model.w.detach().clone()
    assert run.run()["status"] == "paused"
    assert torch.equal(before, model.w) and run.trainer.scheduler.last_epoch == 1
    resumed, resumed_weights, calls2 = finish(root, epochs=epochs)
    ref, ref_weights, _ = finish(tmp_path / "ref", epochs=epochs)
    assert calls2[:2] == [(0, i) for i in IDS[3:]]
    assert torch.equal(resumed_weights, ref_weights)
    assert_selection_equal(resumed.select(), ref.select())


class Answers:
    def __init__(self, values):
        self.values = iter(values)

    def allows(self, reserve):
        return next(self.values, True)


def test_pause_before_final_epoch_dev_preserves_pending(tmp_path):
    # Each epoch: update budget check, dev entry check, five per-ID checks.
    root = tmp_path / "run"
    run, _, calls = make(root, budget=Answers([True] * 15 + [False]))
    run.open(resume=False)
    result = run.run()
    assert result["status"] == "paused" and result["pending_dev_epoch"] == 2 and result["next_update"] == 3
    assert calls == [(e, i) for e in (0, 1) for i in IDS]
    assert not (root / "selection.json").exists()
    resumed, weights, calls2 = finish(root)
    ref, ref_weights, _ = finish(tmp_path / "ref")
    assert calls2 == [(2, i) for i in IDS] and torch.equal(weights, ref_weights)
    assert_selection_equal(resumed.select(), ref.select())


@pytest.mark.parametrize("crash_on", ["failures.jsonl", "manifest.json", "epoch0.json", "metric_sidecar", "metric_done"])
def test_partial_dev_finalization_recovers_without_forward(tmp_path, monkeypatch, crash_on):
    root = tmp_path / "run"
    run, model, calls = make(root, epochs=1)
    run.open(resume=False)
    real = EV._write_or_verify

    def crashing(path, data):
        if path.name == crash_on:
            raise KeyboardInterrupt("synthetic finalization interruption")
        result = real(path, data)
        if crash_on in {"metric_sidecar", "metric_done"} and path.name == "epoch0.json":
            if crash_on == "metric_sidecar":
                path.with_name(path.name + ".sha256").unlink()
            raise KeyboardInterrupt("synthetic metric commit interruption")
        return result

    monkeypatch.setattr(EV, "_write_or_verify", crashing)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert calls == [(0, i) for i in IDS] and model.training
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*.json*")}
    monkeypatch.setattr(EV, "_write_or_verify", real)
    resumed, weights, calls2 = finish(root, epochs=1)
    assert calls2 == [] and resumed.pending is None
    for name, contents in before.items():
        assert (root / name).read_bytes() == contents
    ref, ref_weights, _ = finish(tmp_path / "ref", epochs=1)
    assert torch.equal(weights, ref_weights)
    assert_selection_equal(resumed.select(), ref.select())


def test_changed_dev_identity_is_refused_and_train_mode_restored(tmp_path):
    root = tmp_path / "run"
    run, _, _ = make(root, epochs=1, interrupt_id="dev-2")
    run.open(resume=False)
    with pytest.raises(KeyboardInterrupt):
        run.run()
    ck = run.latest_ckpt
    for identity, checkpoint, records in [
        ({**run.identity, "pins_sha256": "changed"}, ck, DEV),
        ({**run.identity, "seal_a_sha256": "changed"}, ck, DEV),
        ({**run.identity, "normlens_manifest_sha256": "changed"}, ck, DEV),
        ({**run.identity, "seed": 29}, ck, DEV),
        (run.identity, {**ck, "manifest_sha256": "changed"}, DEV),
        (run.identity, ck, DEV[:-1]),
    ]:
        model = Tiny()
        with pytest.raises(RuntimeContractError, match="different run identity"):
            _run_dev_eval(model, root / "dev_epoch0", identity, 0, checkpoint, records,
                          lambda rec: pytest.fail("changed identity must not forward"), LABELS,
                          budget=None, reserve_s=0.0, provenance={})
        assert model.training and not model.model.visual.training


def test_differing_finalized_metric_is_never_replaced(tmp_path):
    root = tmp_path / "run"
    run, _, _ = make(root, epochs=1)
    run.open(resume=False)
    run.run()
    metric = root / "dev_results" / "epoch0.json"
    record = read_json(metric, verify=True)
    metric.unlink()
    metric.with_name(metric.name + ".sha256").unlink()
    write_once_json(metric, {**record, "cond_nll": record["cond_nll"] + 1})
    # Simulate the sidecar boundary so resume re-enters deterministic finalization.
    metric.with_name(metric.name + ".sha256").unlink()
    before = metric.read_bytes()
    resumed, model, _ = make(root, epochs=1)
    resumed.open(resume=True)
    with pytest.raises(RuntimeContractError, match="refusing to replace"):
        resumed.run()
    assert metric.read_bytes() == before and resumed.pending[0] == 0 and model.training


def test_incomplete_dev_never_records_metric_and_restores_train_mode(tmp_path):
    model = Tiny()

    def missing(rec):
        assert not model.training
        raise MissingImageError("synthetic missing image")

    out = tmp_path / "dev_epoch0"
    with pytest.raises(RuntimeContractError, match="incomplete.*1 failures"):
        _run_dev_eval(model, out, IDENTITY, 0, {"manifest_sha256": "checkpoint"}, DEV[:1], missing, LABELS,
                      budget=None, reserve_s=0.0, provenance={})
    manifest = read_json(out / "manifest.json", verify=True)
    assert not manifest["complete"] and manifest["failed"] == 1
    assert model.training and not model.model.visual.training
