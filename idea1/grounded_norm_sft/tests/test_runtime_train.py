"""B1 objective, accumulation, LR schedule, checkpoint/resume and epoch-boundary interruption on a
tiny CPU model driving the real B1Trainer / TrainingRun code (no Hugging Face model)."""

import hashlib
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from grounded_norm_sft.constants import NORMBANK_LOSS_WEIGHT, TOL_FP32_GRAD  # noqa: E402
from grounded_norm_sft.objective import vote_ce  # noqa: E402
from grounded_norm_sft.schedules import build_training_schedule  # noqa: E402
from grounded_norm_sft.runtime import checkpoint as C  # noqa: E402
from grounded_norm_sft.runtime.errors import CheckpointError, NonfiniteError, RuntimeContractError  # noqa: E402
from grounded_norm_sft.runtime.train import (B1Trainer, Budget, TrainingRun, group_updates,  # noqa: E402
                                             lr_multiplier, select_epoch, warmup_steps)

V, D = 12, 6
NL_IDS, NB_IDS, EOS_ID = [3, 4, 5], [6, 7, 8], 11


def _vec(eid, n):
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(eid.encode()).digest()[:4], "big"))
    return torch.randn(n, generator=g)


class Tiny:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(V, D, generator=g) * 0.3)
        self.b = torch.nn.Parameter(torch.zeros(V))
        self.nan = False

    @property
    def named(self):
        return [("b", self.b), ("w", self.w)]

    def __call__(self, task, rec):
        logits = self.w @ _vec(rec["example_id"], D) + self.b
        if self.nan:
            logits = logits * float("nan")
        return logits, (NL_IDS if task == "normlens" else NB_IDS)


def _q(eid):
    return torch.softmax(_vec("q" + eid, 3), 0).tolist()


def make(n=32, epochs=2, seed=17, model=None, n_nb=50):
    model = model or Tiny()
    nl = [f"nl-{i:03d}" for i in range(n)]
    nb = [f"nb-{i:03d}" for i in range(n_nb)]
    schedule = build_training_schedule(nl, nb, seed, epochs, "B1")
    tr = B1Trainer(model.named, model, schedule, {i: {"example_id": i} for i in nl}, {i: _q(i) for i in nl},
                   {i: {"example_id": i} for i in nb}, {i: _q(i) for i in nb})
    return tr, model


def grads(params):
    return [p.grad.detach().clone() for p in params]


# ------------------------------------------------------------------ objective
def test_window_backward_equals_objective_with_merged_remainder():
    tr, m = make(n=37, epochs=1)
    assert [len(u) for u in tr.updates] == [16, 21]
    rows = tr.updates[1]
    tr.optimizer.zero_grad()
    tr.window_loss_terms(rows)
    seq = grads(tr.params)
    tr.optimizer.zero_grad()
    ce_n = torch.stack([vote_ce(*m("normlens", {"example_id": r["normlens_id"]}), _q(r["normlens_id"])) for r in rows])
    ce_t = torch.stack([vote_ce(*m("normbank", {"example_id": r["normbank_id"]}), _q(r["normbank_id"])) for r in rows])
    (ce_n.mean() + NORMBANK_LOSS_WEIGHT * ce_t.mean()).backward()
    for a, b in zip(seq, grads(tr.params)):
        assert torch.allclose(a, b, **TOL_FP32_GRAD)


def test_clean_half_equivalence():
    m = Tiny()
    rec, q = {"example_id": "nl-000"}, _q("nl-000")
    for p in (m.w, m.b):
        p.grad = None
    (vote_ce(*m("normlens", rec), q)).backward()
    full = grads([m.w, m.b])
    for p in (m.w, m.b):
        p.grad = None
    for _ in range(2):
        (0.5 * vote_ce(*m("normlens", rec), q)).backward()
    for a, b in zip(full, grads([m.w, m.b])):
        assert torch.allclose(a, b, **TOL_FP32_GRAD)


def test_last_position_only_and_no_eos_target():
    logits = torch.randn(5, V, requires_grad=True)
    q = [0.2, 0.5, 0.3]
    vote_ce(logits[-1], NL_IDS, q).backward()
    assert torch.count_nonzero(logits.grad[:-1]) == 0
    p = torch.softmax(logits[-1].detach().float(), 0)
    target = torch.zeros(V)
    target[NL_IDS] = torch.tensor(q)
    assert torch.allclose(logits.grad[-1], p - target, atol=1e-6)
    assert logits.grad[-1, EOS_ID] > 0  # EOS only receives the softmax-normalizer gradient, never a target


def test_nonfinite_stops():
    tr, m = make(n=16, epochs=1)
    m.nan = True
    with pytest.raises(NonfiniteError):
        tr.run_update(0)


# ------------------------------------------------------------------ schedule / LR
def test_lr_schedule_and_terminal_state():
    assert warmup_steps(87) == 5 and warmup_steps(261) == 14
    assert lr_multiplier(0, 87, 5) == pytest.approx(0.2)
    assert lr_multiplier(4, 87, 5) == lr_multiplier(5, 87, 5) == 1.0
    vals = [lr_multiplier(u, 87, 5) for u in range(5, 87)]
    assert all(a >= b for a, b in zip(vals, vals[1:])) and vals[-1] > 0
    assert lr_multiplier(87, 87, 5) == 0.0
    with pytest.raises(ValueError):
        lr_multiplier(88, 87, 5)


def test_final_update_scheduler_step_does_not_crash():
    tr, _ = make(n=48, epochs=1)
    lrs = []
    for u in range(tr.total_updates):
        lrs.append(tr.run_update(u)["lr"])
    assert tr.scheduler.last_epoch == tr.total_updates == 3
    w = warmup_steps(3)
    assert lrs == pytest.approx([1e-4 * lr_multiplier(u, 3, w) for u in range(3)])
    with pytest.raises(RuntimeContractError):
        tr.run_update(3)


def test_production_horizon_counts():
    nl = [f"x{i:04d}" for i in range(1394)]
    nb = [f"y{i:04d}" for i in range(3000)]
    s1 = build_training_schedule(nl, nb, 17, 1, "B1")
    assert s1["total_updates"] == 87 and s1["window_sizes"][-1] == 18
    assert len(group_updates(s1)) == 87
    assert build_training_schedule(nl, nb, 17, 3, "B1")["total_updates"] == 261


def test_rejects_intervention_schedule():
    s = build_training_schedule([f"a{i}" for i in range(16)], ["b"], 17, 1, "H-T")
    with pytest.raises(RuntimeContractError):
        group_updates(s)


def test_select_epoch_rules():
    r = select_epoch([{"epoch": 0, "cond_nll": 1.0}, {"epoch": 1, "cond_nll": 0.9}, {"epoch": 2, "cond_nll": 0.9}], 3)
    assert r["selected_epoch"] == 1
    with pytest.raises(RuntimeContractError, match="duplicate"):
        select_epoch([{"epoch": 0, "cond_nll": 1.0}, {"epoch": 0, "cond_nll": 0.5}], 1)
    with pytest.raises(RuntimeContractError):
        select_epoch([{"epoch": 0, "cond_nll": 1.0}], 3)
    with pytest.raises(NonfiniteError):
        select_epoch([{"epoch": 0, "cond_nll": math.nan}], 1)


def test_budget_rejects_nonfinite():
    for bad in (math.inf, math.nan, 0, -1):
        with pytest.raises(RuntimeContractError):
            Budget(bad)


# ------------------------------------------------------------------ run control / resume
IDENTITY = {"arm": "B1", "test": "tiny"}
DEV = [{"example_id": f"dev-{i}"} for i in range(5)]


class Recorder:
    def __init__(self, model):
        self.model, self.calls = model, []

    def __call__(self, epoch, ck):
        self.calls.append(epoch)
        with torch.no_grad():
            nll = sum(float(vote_ce(*self.model("normlens", r), _q(r["example_id"]))) for r in DEV) / len(DEV)
        return {"cond_nll": nll}


class Scripted:
    """Budget stand-in: allows() answers from a script, then True."""

    def __init__(self, answers):
        self.answers = list(answers)

    def allows(self, reserve):
        return self.answers.pop(0) if self.answers else True


def fresh_run(run_dir, budget=None, epochs=3):
    tr, m = make(n=32, epochs=epochs)
    rec = Recorder(m)
    return TrainingRun(run_dir, IDENTITY, tr, rec, budget=budget), tr, rec


def reference(tmp_path, epochs=3):
    run, tr, rec = fresh_run(tmp_path / "ref", epochs=epochs)
    run.open(resume=False)
    assert run.run()["status"] == "complete"
    return run.select(), [p.detach().clone() for p in tr.params], rec.calls


def assert_same_params(tr, ref_params):
    for a, b in zip(tr.params, ref_params):
        assert torch.equal(a, b)


def test_interrupt_at_epoch_boundary_before_dev_matches_uninterrupted(tmp_path):
    ref_sel, ref_params, ref_calls = reference(tmp_path)
    assert ref_calls == [0, 1, 2]
    run, tr, rec = fresh_run(tmp_path / "run", budget=Scripted([True, True, False]))
    run.open(resume=False)
    res = run.run()
    assert res["status"] == "paused" and res["pending_dev_epoch"] == 0 and rec.calls == []
    run2, tr2, rec2 = fresh_run(tmp_path / "run")
    run2.open(resume=True)
    assert run2.pending is not None and run2.pending[0] == 0
    assert run2.run()["status"] == "complete"
    assert rec2.calls == [0, 1, 2]
    sel = run2.select()
    assert sel["selected_epoch"] == ref_sel["selected_epoch"] and sel["dev_cond_nll"] == ref_sel["dev_cond_nll"]
    assert_same_params(tr2, ref_params)


def test_cap_before_pending_dev_on_resume(tmp_path):
    run, _, _ = fresh_run(tmp_path / "run", budget=Scripted([True, True, False]))
    run.open(resume=False)
    run.run()
    run2, _, rec2 = fresh_run(tmp_path / "run", budget=Scripted([False]))
    run2.open(resume=True)
    res = run2.run()
    assert res["status"] == "paused" and res["pending_dev_epoch"] == 0 and rec2.calls == []


def test_cap_mid_epoch_and_max_updates_resume_parity(tmp_path):
    ref_sel, ref_params, _ = reference(tmp_path)
    run, _, _ = fresh_run(tmp_path / "run", budget=Scripted([True, False]))
    run.open(resume=False)
    assert run.run()["reason"] == "time cap"
    while True:  # resume one update at a time, including the final update
        r, tr, _ = fresh_run(tmp_path / "run")
        r.open(resume=True)
        if r.run(max_updates=1)["status"] == "complete":
            break
    assert r.select()["dev_cond_nll"] == ref_sel["dev_cond_nll"]
    assert_same_params(tr, ref_params)


def test_cap_at_first_update_of_next_epoch(tmp_path):
    run, tr, rec = fresh_run(tmp_path / "run", budget=Scripted([True, True, True, False]))
    run.open(resume=False)
    res = run.run()
    assert res["status"] == "paused" and res["next_update"] == 2 and rec.calls == [0]
    assert res["checkpoint"]["kind"] == "epoch"  # no redundant pause checkpoint


def test_dev_missing_for_finished_epoch_is_refused(tmp_path):
    reference(tmp_path)
    (tmp_path / "ref" / "dev_results" / "epoch0.json").unlink()
    r, _, _ = fresh_run(tmp_path / "ref")
    with pytest.raises(CheckpointError, match="dev evaluation"):
        r.open(resume=True)


def test_zero_update_pause_restarts_from_initial_state(tmp_path):
    _, ref_params, _ = reference(tmp_path)
    run, _, _ = fresh_run(tmp_path / "run", budget=Scripted([False]))
    run.open(resume=False)
    res = run.run()
    assert res["status"] == "paused" and res["next_update"] == 0 and res["checkpoint"] is None
    assert not (tmp_path / "run" / "checkpoints").exists()
    run2, tr2, _ = fresh_run(tmp_path / "run")
    run2.open(resume=True)
    assert run2.next_update == 0 and run2.run()["status"] == "complete"
    assert_same_params(tr2, ref_params)


def test_no_update_checkpoint_refused(tmp_path):
    tr, _ = make(n=16, epochs=1)
    with pytest.raises(CheckpointError, match="completed update"):
        C.save_checkpoint(tmp_path / "c0", trainer=tr, next_update=0, epoch=0, kind="pause", identity=IDENTITY, log=[])


def test_extra_state_cannot_override_reserved_fields(tmp_path):
    tr, _ = make(n=16, epochs=1)
    tr.run_update(0)
    evil = {"next_update": 99, "identity": {"arm": "H-T"}, "schema": "x", "adapter_sha256": "0" * 64}
    info = C.save_checkpoint(tmp_path / "run" / "checkpoints" / "u00001_epoch", trainer=tr, next_update=1, epoch=0,
                             kind="epoch", identity=IDENTITY, log=[], extra=evil)
    st = C.load_checkpoint(info["dir"], tmp_path / "run")["state"]
    assert st["next_update"] == 1 and st["identity"] == IDENTITY and st["schema"] == C.CKPT_SCHEMA
    assert st["extra"] == evil
    tr2, _ = make(n=16, epochs=1)
    assert C.resume_trainer(tr2, C.load_checkpoint(info["dir"], tmp_path / "run"), IDENTITY) == 1


def _one_checkpoint(tmp_path):
    tr, _ = make(n=16, epochs=1)
    tr.run_update(0)
    info = C.save_checkpoint(tmp_path / "run" / "checkpoints" / "u00001_epoch", trainer=tr, next_update=1, epoch=0,
                             kind="epoch", identity=IDENTITY, log=[])
    return tr, info


def test_checkpoint_roundtrip_fp32_and_rng(tmp_path):
    tr, info = _one_checkpoint(tmp_path)
    ck = C.load_checkpoint(info["dir"], trusted_root=tmp_path / "run")
    for n, p in tr.named_params:
        assert ck["adapter"][n].dtype == torch.float32 and torch.equal(ck["adapter"][n], p.detach())
    t, s = C.capture_rng()
    a = torch.rand(3)
    C.restore_rng(t, s)
    assert torch.equal(a, torch.rand(3))


def test_checkpoint_refusals(tmp_path):
    tr, info = _one_checkpoint(tmp_path)
    with pytest.raises(CheckpointError, match="trusted root"):
        C.load_checkpoint(info["dir"], trusted_root=tmp_path / "elsewhere")
    tr2, _ = make(n=16, epochs=1)
    with pytest.raises(CheckpointError, match="different run"):
        C.resume_trainer(tr2, C.load_checkpoint(info["dir"], tmp_path / "run"), {"arm": "B1", "test": "other"})
    ckdir = tmp_path / "run" / "checkpoints" / "u00001_epoch"
    (ckdir / "extra.pt").write_bytes(b"pickle")
    with pytest.raises(CheckpointError, match="pickle"):
        C.load_checkpoint(ckdir, tmp_path / "run")
    (ckdir / "extra.pt").unlink()
    data = bytearray((ckdir / "adapter.safetensors").read_bytes())
    data[-1] ^= 0xFF
    (ckdir / "adapter.safetensors").write_bytes(bytes(data))
    with pytest.raises(CheckpointError, match="hash mismatch"):
        C.load_checkpoint(ckdir, tmp_path / "run")
    with pytest.raises(CheckpointError, match="overwrite"):
        C.save_checkpoint(ckdir, trainer=tr, next_update=1, epoch=0, kind="epoch", identity=IDENTITY, log=[])
