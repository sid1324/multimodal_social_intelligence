"""Inventory-only phase: minimal gates without model pins, unchanged model gates, one 1.0 SU
envelope covering inventory + profile (+ retries), launcher rendering, CPU-safe collection.
No GPU, no model, no Slurm submission."""

import copy
import datetime as dt
import json

import pytest

from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.runtime import gates, launcher, ledger
from grounded_norm_sft.runtime.errors import GateError
from grounded_norm_sft.runtime.pins import load_pins, project_root

NOW = dt.datetime(2026, 10, 22, 20, 0, tzinfo=dt.timezone.utc)
PINS_SHA = "a" * 64
INV = json.loads((project_root() / "configs/gpu_inventory_proposal.json").read_text())
PROF = json.loads((project_root() / "configs/baseline_profile_proposal.json").read_text())


def budget_only_pins(cap=1.0):
    """Real pins (all model/runtime pins still null) with only the user budget set — test copy only."""
    pins = copy.deepcopy(load_pins()[0])
    pins["runtime_gates_open"]["gpu_driver"] = None
    pins["psc"]["approved_su_budget"] = cap
    return pins


def envelope(tmp_path):
    env = dict(PROF["_proposal"]["approval_envelope_proposed"])
    env.update(approval_id="test-envelope", approved_by="test fixture", approved_at="2026-10-21T00:00:00Z",
               ledger_path=str(tmp_path / "ledger.jsonl"))
    p = tmp_path / "approval.json"
    p.write_text(json.dumps(env))
    return p, sha256_file(p), ledger.load_approval(p, sha256_file(p), gates.PHASES, 1.0)


def launch_from(proposal, path, sha, rid=None, **extra):
    l = copy.deepcopy(proposal)
    l.pop("_proposal")
    l["authorization"] = {"approval_path": str(path), "approval_sha256": sha, "reservation_id": rid}
    if l["phase"] == "gpu_inventory":
        l["inventory"]["expected_torch_version"] = "2.14.1+cu130-test"
    l.update(extra)
    return l


def check(launch, pins, **kw):
    return gates.check_launch(launch, launch["phase"], pins, PINS_SHA, env=None, now=NOW, **kw)


def test_proposal_budget_arithmetic():
    env = PROF["_proposal"]["approval_envelope_proposed"]
    assert env["total_su"] == 1.0 and set(env["phases"]) == {"gpu_inventory", "gpu_profile_preseal"}
    assert INV["job"]["time_limit_minutes"] == 5 and PROF["job"]["time_limit_minutes"] == 25
    assert PROF["job"]["stop_margin_minutes"] == 5 and PROF["profile"]["first_update_reserve_minutes"] == 15
    assert ledger.job_su(env, 5) == pytest.approx(1 / 6) and ledger.job_su(env, 25) == pytest.approx(5 / 6)
    assert env["phases"]["gpu_inventory"]["max_su"] + env["phases"]["gpu_profile_preseal"]["max_su"] == \
        pytest.approx(env["total_su"])


def test_unapproved_proposals_refuse():
    for prop in (INV, PROF):
        with pytest.raises(GateError) as ei:
            check(prop, budget_only_pins())
        assert "GATE approval" in str(ei.value) or "GATE authorization" in str(ei.value)
    no_torch = copy.deepcopy(INV)
    no_torch["inventory"]["expected_torch_version"] = None
    with pytest.raises(GateError, match="expected_torch_version"):
        check(no_torch, budget_only_pins())


def test_inventory_passes_without_model_pins_but_model_phases_refuse(tmp_path):
    path, sha, env = envelope(tmp_path)
    pins = budget_only_pins()
    assert "runtime_gates_open.gpu_driver" in [g for g in gates.open_pin_gates(pins)]
    rid = ledger.reserve(env, sha, "gpu_inventory", 5)["reservation_id"]
    rep = check(launch_from(INV, path, sha, rid), pins)
    assert rep["phase"] == "gpu_inventory" and rep["model_pins_checked"] is False
    prid = ledger.reserve(env, sha, "gpu_profile_preseal", 25)["reservation_id"]
    with pytest.raises(GateError) as ei:
        check(launch_from(PROF, path, sha, prid), pins)
    assert "GATE pins" in str(ei.value) and "gpu_driver" in str(ei.value)


def test_inventory_needs_explicit_approval_and_user_budget(tmp_path):
    path, sha, env = envelope(tmp_path)
    rid = ledger.reserve(env, sha, "gpu_inventory", 5)["reservation_id"]
    good = launch_from(INV, path, sha, rid)
    with pytest.raises(GateError, match="approved_su_budget"):
        check(good, budget_only_pins(cap=None))
    no_auth = copy.deepcopy(good)
    del no_auth["authorization"]
    with pytest.raises(GateError, match="GATE authorization"):
        check(no_auth, budget_only_pins())
    with pytest.raises(GateError, match="reservation_id missing"):
        check(launch_from(INV, path, sha, None), budget_only_pins())


def test_inventory_cannot_carry_model_sections(tmp_path):
    path, sha, env = envelope(tmp_path)
    rid = ledger.reserve(env, sha, "gpu_inventory", 5)["reservation_id"]
    for extra in ({"arm": "B1"}, {"seed": 17}, {"profile": {"scope": "synthetic"}}, {"data": {}}):
        with pytest.raises(GateError, match="GATE inventory"):
            check(launch_from(INV, path, sha, rid, **extra), budget_only_pins())
    l = launch_from(INV, path, sha, rid)
    l["paths"]["model_dir"] = "/models/x"
    with pytest.raises(GateError, match="model_dir"):
        check(l, budget_only_pins())
    l = launch_from(INV, path, sha, rid)
    l["job"]["gres"] = "gpu:v100-32:1"
    with pytest.raises(GateError, match="gres"):
        check(l, budget_only_pins())


def test_one_su_envelope_counts_both_jobs_and_retries(tmp_path):
    path, sha, env = envelope(tmp_path)
    with pytest.raises(GateError, match="max_wall_minutes"):
        ledger.reserve(env, sha, "gpu_inventory", 6)
    inv = ledger.reserve(env, sha, "gpu_inventory", 5)["reservation_id"]
    ledger.reserve(env, sha, "gpu_profile_preseal", 25)
    acct = ledger.accounting(ledger.read_events(env["ledger_path"]), env["approval_id"], sha)
    assert acct["committed_total"] == pytest.approx(1.0)
    for phase, minutes in (("gpu_inventory", 5), ("gpu_profile_preseal", 25), ("gpu_profile_preseal", 1)):
        with pytest.raises(GateError, match="exceeds"):
            ledger.reserve(env, sha, phase, minutes)
    ledger.mark_started(env, sha, inv, "gpu_inventory", 5, "job-1")
    with pytest.raises(GateError, match="already used"):
        ledger.mark_started(env, sha, inv, "gpu_inventory", 5, "job-retry")


def test_render_inventory_job_never_submits(tmp_path, monkeypatch):
    path, sha, _ = envelope(tmp_path)
    monkeypatch.setattr(launcher, "load_pins", lambda: (budget_only_pins(), PINS_SHA))
    tmpl = tmp_path / "inventory_template.json"
    tmpl.write_text(json.dumps(launch_from(INV, path, sha)))
    out = launcher.render_job(str(tmpl), str(tmp_path / "rendered"))
    script = open(out["script"]).read()
    assert out["submitted"] is False
    for needle in ("--account=cis260338p", "--partition=GPU-shared", "--gres=gpu:h100-80:1", "--time=00:05:00",
                   "grounded_norm_sft.runtime inventory --launch"):
        assert needle in script
    assert "launch_gpu_inventory_" in out["launch"]


def test_collect_records_incompatibility_without_raising():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("CPU-only fixture")
    from grounded_norm_sft.runtime.inventory import collect

    fake = {"returncode": 0, "stdout": "NVIDIA H100 80GB HBM3, 999.99, 81559 MiB, GPU-x, 9.0, 00000000:01:00.0\n"}
    rec = collect(torch.__version__, run=lambda cmd: {**fake, "cmd": cmd})
    assert rec["status"] == "incompatible" and rec["torch"]["__version__"] == torch.__version__
    assert any("is_available" in p for p in rec["problems"])
    rec2 = collect("0.0.0-not-installed", run=lambda cmd: {**fake, "cmd": cmd})
    assert any("no substitution" in p for p in rec2["problems"])
