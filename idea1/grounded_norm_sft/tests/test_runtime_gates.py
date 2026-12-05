"""Launch gates, approval envelope, SU ledger and launcher (pure CPU; no model, no Slurm)."""

import copy
import datetime as dt
import json
import threading

import pytest

from grounded_norm_sft.constants import ALLOCATION, INTERVENTION_ARMS, REMOTE_ROOT
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.runtime import gates, launcher, ledger
from grounded_norm_sft.runtime.errors import ArmRefused, GateError
from grounded_norm_sft.runtime.pins import load_pins

NOW = dt.datetime(2026, 10, 22, 20, 0, tzinfo=dt.timezone.utc)
PINS_SHA = "a" * 64
ALL_PHASES = {p: {"max_su": 20, "max_wall_minutes": 300} for p in gates.PHASES}


def filled_pins(cap=100.0):
    """Test-only copy of the real pins with every open gate filled (never written to disk)."""
    pins, _ = load_pins()
    pins = copy.deepcopy(pins)
    for k in pins["runtime_gates_open"]:
        pins["runtime_gates_open"][k] = "test-only"
    pins["model"]["processor_and_chat_template_sha256"] = "0" * 64
    pins["model"]["safetensors_shard_sha256"] = {"model.safetensors": "0" * 64}
    pins["psc"]["approved_su_budget"] = cap
    return pins


def files(tmp_path, phases=None, total=50, rate=2.0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    nl = tmp_path / "nl.jsonl"
    nl.write_text('{"example_id": "x"}\n')
    nb = tmp_path / "nb.jsonl"
    nb.write_text('{"example_id": "y"}\n')
    (tmp_path / "img").mkdir()
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"pins": PINS_SHA, "nl": sha256_file(nl), "nb": sha256_file(nb)}))
    env = {"schema": ledger.APPROVAL_SCHEMA, "approval_id": "test-envelope", "approved_by": "test fixture",
           "approved_at": "2026-10-22T18:00:00Z", "ledger_path": str(tmp_path / "ledger.jsonl"),
           "account": ALLOCATION, "partition": "GPU-shared", "gres": "gpu:h100-80:1", "remote_root": REMOTE_ROOT,
           "total_su": total, "su_per_gpu_hour": rate, "phases": phases if phases is not None else ALL_PHASES}
    ap = tmp_path / "approval.json"
    ap.write_text(json.dumps(env))
    return {"nl": nl, "nb": nb, "img": tmp_path / "img", "seal": seal, "approval": ap}


def make_launch(f, phase="b1_train", reservation=None, minutes=120):
    launch = {
        "schema": gates.LAUNCH_SCHEMA, "phase": phase, "arm": gates.PHASE_ARM[phase],
        "seed": None if phase == "b0_eval" else 17,
        "authorization": {"approval_path": str(f["approval"]), "approval_sha256": sha256_file(f["approval"]),
                          "reservation_id": reservation},
        "job": {"account": ALLOCATION, "partition": "GPU-shared", "gres": "gpu:h100-80:1", "remote_root": REMOTE_ROOT,
                "time_limit_minutes": minutes, "stop_margin_minutes": 10, "dev_reserve_minutes": 15},
        "paths": {"output_root": REMOTE_ROOT + "/runs", "model_dir": "/models/snapshot", "python": "/env/bin/python"},
        "rights_attestation": {"attested_by": "user", "attested_at": "2026-10-21T12:00:00Z",
                               "datasets": ["normlens", "normbank"], "statement": "User attests permissions complete."},
        "seal_a": {"path": str(f["seal"]), "sha256": sha256_file(f["seal"])},
        "data": {"normlens_manifest": str(f["nl"]), "normlens_manifest_sha256": sha256_file(f["nl"]),
                 "normlens_image_dir": str(f["img"]), "normbank_manifest": str(f["nb"]),
                 "normbank_manifest_sha256": sha256_file(f["nb"])},
    }
    if phase == "b1_train":
        launch["horizon"] = {"epochs": 1, "committed_at": "2026-10-21T12:00:00Z", "basis": "profile receipt P1"}
        launch["checkpoint_policy"] = gates.CHECKPOINT_POLICY
    if phase in ("b0_eval", "b1_eval"):
        launch["eval"] = {"split": "dev", "task": "normlens", "condition": "image"}
    if phase == "gpu_profile_preseal":
        launch["profile"] = {"scope": "synthetic", "max_updates": 2, "first_update_reserve_minutes": 20}
        for k in ("rights_attestation", "seal_a", "data"):
            launch.pop(k)
    return launch


def reserve_for(f, phase, minutes=120):
    sha = sha256_file(f["approval"])
    env = ledger.load_approval(f["approval"], sha, gates.PHASES, 100.0)
    return ledger.reserve(env, sha, phase, minutes)["reservation_id"], env, sha


def check(launch, pins=None, **kw):
    return gates.check_launch(launch, launch["phase"], pins or filled_pins(), PINS_SHA, env=None, now=NOW, **kw)


def problems(launch, pins=None, **kw):
    with pytest.raises(GateError) as ei:
        check(launch, pins, **kw)
    return str(ei.value)


def test_valid_b1_train_passes(tmp_path):
    f = files(tmp_path)
    rid, _, _ = reserve_for(f, "b1_train")
    rep = check(make_launch(f, reservation=rid))
    assert rep["phase"] == "b1_train" and rep["reservation_checked"]


def test_missing_authorization_names_gate(tmp_path):
    launch = make_launch(files(tmp_path))
    del launch["authorization"]
    assert "GATE authorization" in problems(launch)


def test_no_envelope_means_no_approval(tmp_path):
    f = files(tmp_path)
    launch = make_launch(f)
    f["approval"].unlink()
    assert "GATE approval" in problems(launch)


def test_open_driver_fixture_refuses(tmp_path):
    f = files(tmp_path)
    rid, _, _ = reserve_for(f, "b1_train")
    pins, _ = load_pins()
    pins = copy.deepcopy(pins)
    pins["runtime_gates_open"]["gpu_driver"] = None
    msg = problems(make_launch(f, reservation=rid), pins=pins)
    assert "GATE pins" in msg and "gpu_driver" in msg
    assert "psc.approved_su_budget" not in msg


@pytest.mark.parametrize("field,value", [("total_su", float("inf")), ("total_su", float("nan")),
                                         ("su_per_gpu_hour", float("inf")), ("total_su", 0), ("total_su", True)])
def test_nonfinite_or_invalid_envelope_numbers(tmp_path, field, value):
    f = files(tmp_path)
    env = json.loads(f["approval"].read_text())
    env[field] = value
    f["approval"].write_text(json.dumps(env))
    assert field in problems(make_launch(f))


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0, -5, 90.5, "120"])
def test_nonfinite_time_limit_refused(tmp_path, value):
    f = files(tmp_path)
    launch = make_launch(f)
    launch["job"]["time_limit_minutes"] = value
    assert "time_limit_minutes" in problems(launch, require_reservation=False)


def test_phase_must_be_enumerated(tmp_path):
    f = files(tmp_path, phases={"b0_eval": {"max_su": 10, "max_wall_minutes": 60}})
    assert "not enumerated" in problems(make_launch(f), require_reservation=False)


def test_time_cap_beyond_phase_limits(tmp_path):
    f = files(tmp_path, phases={"b1_train": {"max_su": 3, "max_wall_minutes": 60}})
    msg = problems(make_launch(f, minutes=120), require_reservation=False)
    assert "max_wall_minutes" in msg and "max_su" in msg


def test_envelope_cannot_exceed_project_cap(tmp_path):
    f = files(tmp_path, total=150)
    assert "psc.approved_su_budget" in problems(make_launch(f), pins=filled_pins(cap=100.0), require_reservation=False)


def test_reservation_required_and_single_use(tmp_path):
    f = files(tmp_path)
    assert "reservation_id missing" in problems(make_launch(f))
    rid, env, sha = reserve_for(f, "b1_train")
    launch = make_launch(f, reservation=rid)
    check(launch)
    ledger.mark_started(env, sha, rid, "b1_train", 120, "job-1")
    assert "already used" in problems(launch)
    with pytest.raises(GateError):
        ledger.mark_started(env, sha, rid, "b1_train", 120, "job-2")


def test_reservation_must_cover_cap_and_phase(tmp_path):
    f = files(tmp_path)
    rid, _, _ = reserve_for(f, "b1_train", minutes=60)
    assert "does not cover" in problems(make_launch(f, reservation=rid, minutes=120))
    rid2, _, _ = reserve_for(f, "b0_eval", minutes=120)
    assert "approval/phase differ" in problems(make_launch(f, reservation=rid2))


def test_cumulative_ledger_counts_retries_and_settlement(tmp_path):
    f = files(tmp_path)  # phase max 20 SU; 120 min x 2 SU/h = 4 SU per attempt
    ids = [reserve_for(f, "b1_train")[0] for _ in range(5)]
    with pytest.raises(GateError, match="exceeds phase"):
        reserve_for(f, "b1_train")
    _, env, sha = reserve_for(f, "b0_eval")
    ledger.settle(env, sha, ids[0], 0.0, "sacct test: never ran")
    reserve_for(f, "b1_train")  # 4 SU freed by settlement
    acct = ledger.accounting(ledger.read_events(env["ledger_path"]), env["approval_id"], sha)
    assert acct["committed_by_phase"]["b1_train"] == pytest.approx(4 * 5)
    assert acct["committed_total"] == pytest.approx(4 * 6)
    with pytest.raises(GateError):
        ledger.settle(env, sha, ids[0], 1.0, "twice")


def _append(env, event):
    with open(env["ledger_path"], "a") as fh:
        fh.write(json.dumps({"schema": ledger.LEDGER_SCHEMA, "approval_id": env["approval_id"], **event}) + "\n")


@pytest.mark.parametrize("event", [
    {"event": "start", "slurm_job_id": "dup"},                      # duplicate start
    {"event": "refund"},                                             # unknown event
    {"event": "settle", "consumed_su": float("nan")},                # nonfinite consumption
    {"event": "settle", "consumed_su": -1.0},                        # negative consumption
])
def test_ledger_replay_rejects_corrupt_events(tmp_path, event):
    f = files(tmp_path)
    rid, env, sha = reserve_for(f, "b1_train")
    ledger.mark_started(env, sha, rid, "b1_train", 120, "job-1")
    _append(env, {"reservation_id": rid, **event})
    with pytest.raises(GateError, match="ledger replay refused"):
        ledger.accounting(ledger.read_events(env["ledger_path"]), env["approval_id"], sha)
    with pytest.raises(GateError):
        reserve_for(f, "b1_train")


def test_ledger_replay_rejects_bad_reservation_su_and_changed_envelope(tmp_path):
    f = files(tmp_path)
    _, env, sha = reserve_for(f, "b1_train")
    changed = json.loads(f["approval"].read_text())
    changed["total_su"] = 49  # same approval_id, different envelope bytes
    f["approval"].write_text(json.dumps(changed))
    with pytest.raises(GateError, match="envelope changed"):
        reserve_for(f, "b1_train")
    f2 = files(tmp_path / "b")
    _, env2, sha2 = reserve_for(f2, "b1_train")
    _append(env2, {"event": "reserve", "reservation_id": "x", "approval_sha256": sha2, "phase": "b1_train",
                   "su": float("inf")})
    with pytest.raises(GateError, match="nonfinite"):
        ledger.accounting(ledger.read_events(env2["ledger_path"]), env2["approval_id"], sha2)


def test_concurrent_reservations_respect_ceiling(tmp_path):
    f = files(tmp_path)
    ok, refused = [], []

    def worker():
        try:
            ok.append(reserve_for(f, "b1_train")[0])
        except GateError:
            refused.append(1)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ok) == 5 and len(refused) == 3


def test_settle_rejects_nonfinite(tmp_path):
    f = files(tmp_path)
    rid, env, sha = reserve_for(f, "b1_train")
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(GateError):
            ledger.settle(env, sha, rid, bad, "bad")


def test_wrong_allocation_partition_gres(tmp_path):
    f = files(tmp_path)
    launch = make_launch(f)
    launch["job"].update(account="other", gres="gpu:v100:1")
    msg = problems(launch, require_reservation=False)
    assert "account" in msg and "gres" in msg


@pytest.mark.parametrize("arm", list(INTERVENTION_ARMS) + ["H-Rmatch", "B0-cal", "B2"])
def test_non_baseline_arms_refused(arm):
    with pytest.raises(ArmRefused) as ei:
        gates.check_arm(arm)
    assert "GATE arm" in str(ei.value)


def test_launch_with_intervention_arm_refused(tmp_path):
    launch = make_launch(files(tmp_path))
    launch["arm"] = "H-T"
    with pytest.raises(ArmRefused):
        check(launch)


def test_seal_hash_and_contents(tmp_path):
    f = files(tmp_path)
    launch = make_launch(f)
    launch["seal_a"]["sha256"] = "b" * 64
    assert "GATE seal_a" in problems(launch, require_reservation=False)
    f["seal"].write_text("{}")
    launch = make_launch(f)
    assert "does not record" in problems(launch, require_reservation=False)


@pytest.mark.parametrize("epochs", [2, 0, None, True])
def test_horizon_must_be_precommitted(tmp_path, epochs):
    launch = make_launch(files(tmp_path))
    launch["horizon"]["epochs"] = epochs
    assert "GATE horizon" in problems(launch, require_reservation=False)


def test_checkpoint_policy_and_dev_reserve_required(tmp_path):
    launch = make_launch(files(tmp_path))
    launch["checkpoint_policy"] = "best_step"
    launch["job"]["dev_reserve_minutes"] = float("inf")
    msg = problems(launch, require_reservation=False)
    assert "checkpoint_policy" in msg and "dev_reserve_minutes" in msg


def test_preseal_profile_needs_budget_not_seal(tmp_path):
    f = files(tmp_path)
    rid, _, _ = reserve_for(f, "gpu_profile_preseal")
    check(make_launch(f, "gpu_profile_preseal", reservation=rid))
    launch = make_launch(f, "gpu_profile_preseal", reservation=rid)
    del launch["authorization"]
    assert "GATE authorization" in problems(launch)


def test_train_only_profile_requires_rights(tmp_path):
    f = files(tmp_path)
    launch = make_launch(f, "gpu_profile_preseal")
    launch["profile"]["scope"] = "train_only"
    assert "GATE rights" in problems(launch, require_reservation=False)


def test_b0_eval_seed_and_b1_eval_export(tmp_path):
    f = files(tmp_path)
    rid, _, _ = reserve_for(f, "b0_eval")
    check(make_launch(f, "b0_eval", reservation=rid))
    bad = make_launch(f, "b0_eval", reservation=rid)
    bad["seed"] = 17
    assert "GATE seed" in problems(bad)
    b1 = make_launch(f, "b1_eval")
    b1["eval"]["adapter_dir"] = str(tmp_path)
    assert "GATE export" in problems(b1, require_reservation=False)


def test_environment_checks():
    launch = {"job": {"account": ALLOCATION}}
    assert len(gates.check_environment(launch, {})) >= 2
    good = {"SLURM_JOB_ID": "1", "SLURM_JOB_ACCOUNT": ALLOCATION, "SLURM_JOB_PARTITION": "GPU-shared",
            "SLURM_GPUS_ON_NODE": "1"}
    assert gates.check_environment(launch, good) == []
    assert gates.check_environment(launch, {**good, "SLURM_GPUS_ON_NODE": "2"})


def test_deadline_seconds():
    assert gates.deadline_seconds({"job": {"time_limit_minutes": 120, "stop_margin_minutes": 10}}) == 6600.0


def test_render_job_reserves_and_never_submits(tmp_path, monkeypatch):
    f = files(tmp_path)
    monkeypatch.setattr(launcher, "load_pins", lambda: (filled_pins(), PINS_SHA))
    tmpl = tmp_path / "template.json"
    tmpl.write_text(json.dumps(make_launch(f)))
    out = launcher.render_job(str(tmpl), str(tmp_path / "rendered"))
    assert out["submitted"] is False
    script = open(out["script"]).read()
    for needle in ("--account=cis260338p", "--partition=GPU-shared", "--gres=gpu:h100-80:1", "--time=02:00:00",
                   "grounded_norm_sft.runtime train --launch"):
        assert needle in script
    final = json.load(open(out["launch"]))
    assert final["authorization"]["reservation_id"] == out["reservation"]["reservation_id"]
    check(final)


def test_cli_gates_refuses_with_open_pins(tmp_path, capsys, monkeypatch):
    from grounded_norm_sft.runtime.__main__ import main

    from grounded_norm_sft.runtime import pins as pin_module

    pins, pins_sha = load_pins()
    pins = copy.deepcopy(pins)
    pins["runtime_gates_open"]["gpu_driver"] = None
    monkeypatch.setattr(pin_module, "load_pins", lambda: (pins, pins_sha))
    f = files(tmp_path)
    p = tmp_path / "launch.json"
    p.write_text(json.dumps(make_launch(f)))
    assert main(["gates", "--launch", str(p), "--no-env", "--no-reservation"]) == 2
    assert "GATE pins" in capsys.readouterr().err


def test_aggregate_script_is_held_and_uses_success_dependency(tmp_path):
    launch = make_launch(files(tmp_path))
    launch['authorization']['after_job'] = '12345'
    launch['queue_policy'] = 'held_afterok_root_release'
    script = launcher.render_script(launch, '/launch.json')
    assert '#SBATCH --hold\n' in script
    assert '#SBATCH --dependency=afterok:12345\n' in script
    assert 'afterany' not in script
    launch.pop('queue_policy')
    legacy = launcher.render_script(launch, '/launch.json')
    assert '#SBATCH --hold' not in legacy
    assert '#SBATCH --dependency=afterany:12345\n' in legacy
