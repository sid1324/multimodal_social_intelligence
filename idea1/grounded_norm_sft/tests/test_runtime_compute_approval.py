"""60 SU v2 approval envelope, single-approval ledger and the executable inventory launch (CPU only;
nothing is submitted)."""

import json
from pathlib import Path

import pytest

from grounded_norm_sft.io_utils import ImmutableArtifactError
from grounded_norm_sft.runtime import gates, ledger
from grounded_norm_sft.runtime.errors import GateError

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "configs" / "compute_approval_60su_v1.template.json"
RECEIPT = REPO / "provenance" / "USER_COMPUTE_APPROVAL_20261022.txt"
INV_TEMPLATE = REPO / "configs" / "gpu_inventory_launch_60su_v1.template.json"
SLURM = {"SLURM_JOB_ID": "123", "SLURM_JOB_ACCOUNT": "cis260338p", "SLURM_JOB_PARTITION": "GPU-shared",
         "SLURM_GPUS_ON_NODE": "1"}


def make_env(tmp_path, receipt=RECEIPT, name="approval.json", **overrides):
    t = json.loads(TEMPLATE.read_text())
    t["ledger_path"] = str(tmp_path / "ledger.jsonl")
    t["source_approval"] = {"path": str(receipt), "sha256": None}
    t.update(overrides)
    tp = tmp_path / f"tmpl_{name}"
    tp.write_text(json.dumps(t))
    env, sha = ledger.instantiate_approval(tp, tmp_path / name, gates.PHASES)
    return env, sha, tmp_path / name


def test_template_envelope_is_valid_and_allocations_fit_60(tmp_path):
    env, sha, path = make_env(tmp_path)
    assert env["schema"] == ledger.APPROVAL_SCHEMA_V2 and env["total_su"] == 60
    assert env["approval_id"] == "gn-midterm-60su-20261022" and not any(k.startswith("_") for k in env)
    assert sum(p["max_su"] for p in env["phases"].values()) == 60
    for spec in env["phases"].values():
        assert spec["max_wall_minutes"] == min(360, 30 * spec["max_su"])
    assert set(env["phases"]) <= set(gates.PHASES) and "media_decode" in env["phases"]
    assert ledger.load_approval(path, sha, gates.PHASES, None)["total_su"] == 60   # pins cap unset is fine for v2
    with pytest.raises(GateError, match="approved_su_budget"):
        ledger.load_approval(path, sha, gates.PHASES, 30.0)                      # a set, lower pin still binds
    with pytest.raises(ImmutableArtifactError):
        make_env(tmp_path)                                                       # never re-instantiated


@pytest.mark.parametrize("override,match", [
    ({"total_su": 61}, "user-approved"), ({"su_per_gpu_hour": 2.5}, "verified rate"),
    ({"max_job_minutes": 400}, "max_job_minutes"), ({"max_concurrent_gpus": 2}, "max_concurrent_gpus"),
    ({"phases": {"b1_train": {"max_su": 12, "max_wall_minutes": 400}}}, "exceeds 360"),
    ({"account": "other"}, "account"), ({"phases": {"sweep": {"max_su": 1, "max_wall_minutes": 30}}}, "unknown phase"),
])
def test_envelope_bounds_refused(tmp_path, override, match):
    with pytest.raises(GateError, match=match):
        make_env(tmp_path, **override)


def test_source_receipt_binding(tmp_path):
    copy = tmp_path / "receipt.txt"
    copy.write_text(RECEIPT.read_text())
    env, sha, path = make_env(tmp_path, receipt=copy)
    copy.write_text(RECEIPT.read_text() + "edited\n")
    with pytest.raises(GateError, match="differs from the envelope"):
        ledger.load_approval(path, sha, gates.PHASES)
    other = tmp_path / "other.txt"
    other.write_text("User approval: 600 SU\n")
    with pytest.raises(GateError, match="does not contain the recorded 60 SU approval"):
        make_env(tmp_path, receipt=other, name="b.json")


def test_strict_v2_parsing(tmp_path):
    env, sha, path = make_env(tmp_path)
    raw = path.read_text()
    bad = tmp_path / "dup.json"
    bad.write_text(raw.replace('"total_su": 60', '"total_su": 60, "total_su": 6', 1))
    with pytest.raises(GateError, match="duplicate JSON keys"):
        ledger.load_approval(bad, ledger.sha256_file(bad), gates.PHASES)
    nan = tmp_path / "nan.json"
    nan.write_text(raw.replace('"total_su": 60', '"total_su": NaN', 1))
    with pytest.raises(GateError, match="nonfinite"):
        ledger.load_approval(nan, ledger.sha256_file(nan), gates.PHASES)


def test_one_job_at_a_time_and_reconcile(tmp_path):
    env, sha, _ = make_env(tmp_path)
    rid = ledger.reserve(env, sha, "gpu_inventory", 10)["reservation_id"]
    with pytest.raises(GateError, match="one GPU job at a time"):
        ledger.reserve(env, sha, "media_decode", 30)
    ledger.mark_started(env, sha, rid, "gpu_inventory", 10, "111")
    with pytest.raises(GateError, match="differs from the job"):
        ledger.reconcile(env, sha, rid, "222", 300, 1, "sacct -j 222")
    for bad in (dict(elapsed_seconds=-1), dict(elapsed_seconds=1.5), dict(elapsed_seconds=True),
                dict(alloc_gpus=2), dict(alloc_gpus=True)):
        kw = {"elapsed_seconds": 300, "alloc_gpus": 1, **bad}
        with pytest.raises(GateError):
            ledger.reconcile(env, sha, rid, "111", kw["elapsed_seconds"], kw["alloc_gpus"], "sacct")
    ev = ledger.reconcile(env, sha, rid, "111", 300, 1, "sacct -j 111 ElapsedRaw=300")
    assert ev["consumed_su"] == pytest.approx(300 / 3600 * 2)
    with pytest.raises(GateError, match="already settled"):
        ledger.reconcile(env, sha, rid, "111", 300, 1, "again")
    rid2 = ledger.reserve(env, sha, "media_decode", 30)["reservation_id"]       # freed after reconciliation
    acct = ledger.ledger_accounting(env, sha)
    assert acct["open_reservations"] == [rid2] and acct["committed_total"] == pytest.approx(1 / 6 + 1.0)


def test_phase_and_job_caps(tmp_path):
    env, sha, _ = make_env(tmp_path)
    with pytest.raises(GateError, match="max_wall_minutes"):
        ledger.reserve(env, sha, "b1_train", 361)
    for minutes, elapsed in ((360, 21600), (360, 21600), (240, 14400)):         # 12 + 12 + 8 = 32 SU
        rid = ledger.reserve(env, sha, "b1_train", minutes)["reservation_id"]
        ledger.reconcile(env, sha, rid, f"j{minutes}{elapsed}", elapsed, 1, "sacct")
    with pytest.raises(GateError, match="max_su 32"):
        ledger.reserve(env, sha, "b1_train", 30)
    assert ledger.ledger_accounting(env, sha)["committed_by_phase"]["b1_train"] == pytest.approx(32)


def test_global_cap(tmp_path):
    env, sha, _ = make_env(tmp_path, total_su=10, phases={"b1_train": {"max_su": 10, "max_wall_minutes": 300}})
    rid = ledger.reserve(env, sha, "b1_train", 300)["reservation_id"]
    ledger.reconcile(env, sha, rid, "j1", 18000, 1, "sacct")
    with pytest.raises(GateError, match="exceeds envelope total"):
        ledger.reserve(env, sha, "b1_train", 1)


def _append(path, obj):
    with open(path, "a") as fh:
        fh.write((obj if isinstance(obj, str) else json.dumps(obj)) + "\n")


@pytest.mark.parametrize("corrupt", ["foreign", "dup_event", "garbage", "nan_su", "no_event_id"])
def test_single_approval_ledger_replay_fails_closed(tmp_path, corrupt):
    env, sha, _ = make_env(tmp_path)
    ev = ledger.reserve(env, sha, "gpu_inventory", 10)
    lp = env["ledger_path"]
    if corrupt == "foreign":
        _append(lp, {**ev, "event_id": "x1", "approval_id": "another-approval", "reservation_id": "r2"})
    elif corrupt == "dup_event":
        _append(lp, ev)
    elif corrupt == "garbage":
        _append(lp, "{not json")
    elif corrupt == "nan_su":
        _append(lp, json.dumps({**ev, "event_id": "x2", "reservation_id": "r3", "su": float("nan")}))
    else:
        _append(lp, {k: v for k, v in {**ev, "reservation_id": "r4"}.items() if k != "event_id"})
    with pytest.raises(GateError, match="ledger"):
        ledger.ledger_accounting(env, sha)
    with pytest.raises(GateError):
        ledger.reserve(env, sha, "media_decode", 30)


def test_over_reservation_is_flagged(tmp_path):
    env, sha, _ = make_env(tmp_path)
    rid = ledger.reserve(env, sha, "gpu_inventory", 10)["reservation_id"]
    ledger.reconcile(env, sha, rid, "j", 1200, 1, "sacct")                      # 20 min recorded > 10 min reserved
    acct = ledger.ledger_accounting(env, sha)
    assert acct["over_reservation"] == [rid] and acct["committed_total"] == pytest.approx(20 / 60 * 2)


def _inventory_template(tmp_path, env_path, sha):
    t = json.loads(INV_TEMPLATE.read_text())
    t["authorization"]["approval_path"] = str(env_path)
    t["authorization"]["approval_sha256"] = sha
    p = tmp_path / "inventory_template.json"
    p.write_text(json.dumps(t))
    return p


def test_inventory_launch_renders_under_60su(tmp_path):
    from grounded_norm_sft.runtime.launcher import render_job
    from grounded_norm_sft.runtime.pins import load_pins

    env, sha, path = make_env(tmp_path)
    raw = json.loads(INV_TEMPLATE.read_text())
    assert raw["authorization"]["approval_sha256"] is None                       # template refuses as authored
    res = render_job(str(_inventory_template(tmp_path, path, sha)), str(tmp_path / "launches"))
    assert res["submitted"] is False and res["reservation"]["su"] == pytest.approx(10 / 60 * 2)
    script = Path(res["script"]).read_text()
    for line in ("#SBATCH --account=cis260338p", "#SBATCH --partition=GPU-shared", "#SBATCH --gres=gpu:h100-80:1",
                 "#SBATCH --time=00:10:00", "grounded_norm_sft.runtime inventory --launch"):
        assert line in script
    pins, pins_sha = load_pins()
    launch, _ = gates.load_launch(res["launch"])
    assert gates.check_launch(launch, "gpu_inventory", pins, pins_sha, env=SLURM)["reservation_checked"]
    (tmp_path / "b").mkdir()
    second = _inventory_template(tmp_path / "b", path, sha)
    with pytest.raises(GateError, match="one GPU job at a time"):
        render_job(str(second), str(tmp_path / "launches2"))


def test_model_phase_with_v2_envelope_keeps_other_pin_gates(tmp_path):
    from grounded_norm_sft.runtime.pins import load_pins

    env, sha, path = make_env(tmp_path)
    pins, pins_sha = load_pins()
    launch = {"schema": gates.LAUNCH_SCHEMA, "phase": "b0_eval", "arm": "B0", "seed": None,
              "authorization": {"approval_path": str(path), "approval_sha256": sha, "reservation_id": None}}
    with pytest.raises(GateError) as ei:
        gates.check_launch(launch, "b0_eval", pins, pins_sha, env=None, require_reservation=False)
    msg = str(ei.value)
    assert "psc.approved_su_budget" not in msg                                   # v2 envelope is the budget authority
    if pins["runtime_gates_open"].get("gpu_driver") is None:
        assert "gpu_driver" in msg                                               # every other open pin still blocks


def test_render_cli_binds_approval_without_editing_template(tmp_path):
    from grounded_norm_sft.runtime.__main__ import main

    _, sha, path = make_env(tmp_path)
    original = INV_TEMPLATE.read_bytes()
    out = tmp_path / "rendered"
    assert main(["render-job", "--template", str(INV_TEMPLATE), "--approval", str(path),
                 "--out-dir", str(out)]) == 0
    launch = json.loads(next(out.glob("launch_*.json")).read_text())
    assert launch["authorization"]["approval_path"] == str(path.resolve())
    assert launch["authorization"]["approval_sha256"] == sha
    assert launch["authorization"]["reservation_id"]
    assert INV_TEMPLATE.read_bytes() == original
    assert "#SBATCH --time=00:10:00" in next(out.glob("*.sbatch")).read_text()


def test_render_cli_missing_approval_refuses_without_reservation(tmp_path):
    from grounded_norm_sft.runtime.__main__ import main

    out = tmp_path / "rendered"
    assert main(["render-job", "--template", str(INV_TEMPLATE), "--approval", str(tmp_path / "missing"),
                 "--out-dir", str(out)]) == 2
    assert not out.exists()


@pytest.mark.parametrize("mismatch", ["sha", "path"])
def test_render_existing_binding_mismatch_refuses(tmp_path, mismatch):
    from grounded_norm_sft.runtime.__main__ import main

    env, sha, path = make_env(tmp_path)
    template = json.loads(INV_TEMPLATE.read_text())
    template["authorization"].update(approval_path=str(path), approval_sha256=sha)
    if mismatch == "sha":
        template["authorization"]["approval_sha256"] = "0" * 64
    else:
        other = tmp_path / "other.json"
        other.write_bytes(path.read_bytes())
        template["authorization"]["approval_path"] = str(other)
    tp = tmp_path / "bound.json"
    tp.write_text(json.dumps(template))
    assert main(["render-job", "--template", str(tp), "--approval", str(path),
                 "--out-dir", str(tmp_path / "rendered")]) == 2
    assert not Path(env["ledger_path"]).exists()


def test_synthetic_profile_template_renders_with_existing_approval(tmp_path):
    from grounded_norm_sft.runtime.__main__ import main
    from grounded_norm_sft.runtime.pins import load_pins

    template = REPO / "configs/baseline_profile_launch_60su_v1.template.json"
    original = template.read_bytes()
    _, sha, approval = make_env(tmp_path)  # isolated fixture, never the production ledger
    approval_bytes = approval.read_bytes()
    out = tmp_path / "profile_launch"
    assert main(["render-job", "--template", str(template), "--approval", str(approval),
                 "--out-dir", str(out)]) == 0
    launch = json.loads(next(out.glob("launch_*.json")).read_text())
    assert launch["authorization"]["approval_sha256"] == sha
    assert launch["arm"] == "B1" and launch["seed"] == 17
    assert launch["profile"] == {"scope": "synthetic", "max_updates": 2, "first_update_reserve_minutes": 15}
    assert launch["job"]["stop_margin_minutes"] == 5
    assert not {"data", "seal_a", "rights_attestation"} & launch.keys()
    pins, pins_sha = load_pins()
    assert gates.check_launch(launch, "gpu_profile_preseal", pins, pins_sha, env=SLURM)["reservation_checked"]
    script = next(out.glob("*.sbatch")).read_text()
    assert "#SBATCH --time=00:25:00" in script and "grounded_norm_sft.runtime profile --launch" in script
    assert ledger.ledger_accounting(ledger.load_approval(approval, sha, gates.PHASES), sha)["committed_total"] == pytest.approx(5 / 6)
    assert template.read_bytes() == original and approval.read_bytes() == approval_bytes


def test_serial_queue_chain_submission_and_budget(tmp_path, monkeypatch):
    env, sha, _ = make_env(tmp_path)
    first = ledger.reserve(env, sha, "media_decode", 60)["reservation_id"]
    with pytest.raises(GateError, match="chain tail"):
        ledger.reserve(env, sha, "media_decode", 60, after_job="123")
    ledger.mark_started(env, sha, first, "media_decode", 60, "123")
    ledger.record_submission(env, sha, first, "123")  # attach an existing running job
    second = ledger.reserve(env, sha, "media_decode", 60, after_job="123")["reservation_id"]
    assert ledger.check_reservation(env, sha, second, "media_decode", 60)
    assert not ledger.check_reservation(env, sha, second, "media_decode", 60, "123")
    with pytest.raises(GateError, match="chain tail"):
        ledger.reserve(env, sha, "media_decode", 60, after_job="123")
    for invalid in ("0", "12_3", "123;evil", "-1"):
        with pytest.raises(GateError):
            ledger.record_submission(env, sha, second, invalid)
    with pytest.raises(GateError, match="duplicate"):
        ledger.record_submission(env, sha, second, "123")
    ledger.record_submission(env, sha, second, "124")
    monkeypatch.setattr(ledger, "predecessor_terminal", lambda job: False)
    with pytest.raises(GateError, match="positively terminal"):
        ledger.mark_started(env, sha, second, "media_decode", 60, "124")
    monkeypatch.setattr(ledger, "predecessor_terminal", lambda job: job == "123")
    with pytest.raises(GateError, match="match recorded"):
        ledger.mark_started(env, sha, second, "media_decode", 60, "125")
    ledger.mark_started(env, sha, second, "media_decode", 60, "124")
    assert ledger.ledger_accounting(env, sha)["committed_total"] == 4
    with pytest.raises(GateError, match="differs"):
        ledger.reconcile(env, sha, second, "125", 0, 0, "sacct")


def test_terminal_scheduler_evidence_is_exact_and_fail_closed(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    def output(text):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    for text in ("", "123|RUNNING|\n", "123.batch|COMPLETED|\n", "124|COMPLETED|\n", "123|COMPLETED|\n123|FAILED|\n"):
        output(text)
        assert not ledger.predecessor_terminal("123")
    output("123|CANCELLED by 1234|\n")
    assert ledger.predecessor_terminal("123")


def test_serial_queue_render_dependency(tmp_path, monkeypatch):
    from grounded_norm_sft.runtime import launcher
    env, sha, path = make_env(tmp_path)
    first = ledger.reserve(env, sha, "gpu_inventory", 5)["reservation_id"]
    ledger.record_submission(env, sha, first, "123")
    out = launcher.render_job(str(_inventory_template(tmp_path, path, sha)), str(tmp_path / "queued"), after_job="123")
    launch = json.loads(Path(out["launch"]).read_text())
    assert launch["authorization"]["after_job"] == "123"
    assert "#SBATCH --dependency=afterany:123" in Path(out["script"]).read_text()
    assert ledger.ledger_accounting(env, sha)["committed_total"] > ledger.job_su(env, 5)


def test_pending_predecessor_without_start_requires_terminal_proof(tmp_path, monkeypatch):
    env, sha, _ = make_env(tmp_path)
    first = ledger.reserve(env, sha, "media_decode", 60)["reservation_id"]
    ledger.record_submission(env, sha, first, "123")
    second = ledger.reserve(env, sha, "media_decode", 60, after_job="123")["reservation_id"]
    ledger.record_submission(env, sha, second, "124")
    monkeypatch.setattr(ledger, "predecessor_terminal", lambda job: False)
    with pytest.raises(GateError, match="positively terminal"):
        ledger.mark_started(env, sha, second, "media_decode", 60, "124")
    monkeypatch.setattr(ledger, "predecessor_terminal", lambda job: True)
    ledger.mark_started(env, sha, second, "media_decode", 60, "124")
