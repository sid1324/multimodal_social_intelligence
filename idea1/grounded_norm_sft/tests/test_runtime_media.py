"""Resumable media decode + guarded media_decode phase on a synthetic, protocol-valid chain.

A fake decoder stands in for PyAV (no real video); frame/RGB/pHash/sheet code is the unchanged script.
Nothing is submitted; Slurm is simulated by environment variables only."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("imagehash")

from grounded_norm_sft.runtime import gates, ledger  # noqa: E402
from grounded_norm_sft.runtime.errors import GateError  # noqa: E402
from grounded_norm_sft.runtime.media import load_media_module, media_decode  # noqa: E402

M, _ = load_media_module()
REPO = Path(__file__).resolve().parents[1]
IDS = [f"id{i}" for i in range(7)]


class FakeDecoder:
    def __init__(self):
        self.counted = []

    def count(self, path, max_frames):
        self.counted.append(Path(path).parent.name)
        return 10

    def select(self, path, wanted):
        tone = int(hashlib.sha256(str(Path(path).parent.name).encode()).hexdigest()[:2], 16)
        return {i: Image.new("RGB", (64, 48), (tone, (i * 25) % 256, 90)) for i in wanted}


VERSIONS = {"python": "3.11", "packages": M.pinned_packages(), "ffmpeg_libraries": dict(M.PINNED_FFMPEG)}


def chain(tmp, failed=(), ids=IDS):
    root = tmp / "media"
    entries, r_entries = [], []
    for i in ids:
        data = f"video-{i}".encode()
        p = root / M.media_path(i)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        entries.append({"id": i, "path": M.media_path(i), "url": M.resolve_url(i), "lfs_sha256": sha,
                        "lfs_size": len(data)})
        ok = i not in failed
        r_entries.append({"id": i, "path": M.media_path(i), "expected_lfs_sha256": sha, "expected_lfs_size": len(data),
                          "observed_sha256": sha if ok else None, "observed_size": len(data) if ok else None,
                          "status": "verified" if ok else "failed", **({} if ok else {"reason": "http_404"})})
    frozen = {"schema": M.FROZEN_SCHEMA, "repo": M.REPO, "media_revision": M.MEDIA_REVISION,
              "annotation": M._annotation_tuple(), "rule": M.SELECTION_RULE, "ids": ids,
              "ids_sha256": M.ids_digest(ids), "diagnostic_ids": ids[:32], "profiling_ids": ids[:5],
              "counts": {"frozen": len(ids)}}
    fp = tmp / "frozen.json"
    fp.write_bytes(M.canonical_json(frozen))
    ref = {"filename": fp.name, "file_sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
           "ids_sha256": frozen["ids_sha256"], "count": len(ids)}
    plan = {"schema": M.MEDIA_SCHEMA, "kind": "plan", "repo": M.REPO, "media_revision": M.MEDIA_REVISION,
            "annotation": M._annotation_tuple(), "frozen": ref, "entries": entries,
            "total_bytes": sum(e["lfs_size"] for e in entries)}
    pp = tmp / "plan.json"
    pp.write_bytes(M.canonical_json(plan))
    receipt = {"schema": M.MEDIA_SCHEMA, "kind": "download_receipt", "repo": M.REPO, "media_revision": M.MEDIA_REVISION,
               "annotation": M._annotation_tuple(), "plan_sha256": hashlib.sha256(pp.read_bytes()).hexdigest(),
               "frozen": ref, "entries": r_entries,
               "counts": {"requested": len(ids), "verified": len(ids) - len(failed), "failed": len(failed)}}
    rp = tmp / "receipt.json"
    rp.write_bytes(M.canonical_json(receipt))
    return {"receipt": rp, "plan": pp, "frozen": fp, "root": root}


class Counter:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def run(c, out, cohort, **kw):
    return M.decode_resumable(c["receipt"], c["plan"], c["frozen"], c["root"], out, cohort=cohort,
                              versions=VERSIONS, **{"decoder": FakeDecoder(), **kw})


def test_profile5_is_exactly_the_frozen_profiling_ids(tmp_path):
    c = chain(tmp_path)
    rep, path = run(c, tmp_path / "out" / "profile5", "profile5")
    assert rep["kind"] == "decode_profile_report" and rep["production"] is False
    assert [e["id"] for e in rep["entries"]] == IDS[:5] and len(rep["timings"]) == 5
    assert Path(path).name.startswith("decode-profile5-")


def test_deadline_partial_then_resume_matches_original_decode(tmp_path):
    c = chain(tmp_path, failed={"id6"})
    out = tmp_path / "full400_out"
    rep, _ = run(c, out, "full400", deadline=8.0, item_reserve_seconds=0.0, clock=Counter())
    assert rep["kind"] == "decode_progress" and rep["complete"] is False
    assert rep["done"] == 2 and rep["remaining"] == 5
    assert rep["next_item_reserve_seconds"] == 1.5
    dec = FakeDecoder()
    rep2, _ = run(c, out, "full400", decoder=dec)
    assert rep2["kind"] == "decode_report" and dec.counted == IDS[2:6]          # checkpoints reused, id6 never decoded
    ref, _ = M.decode(c["receipt"], c["plan"], c["frozen"], c["root"], tmp_path / "ref", decoder=FakeDecoder(),
                      versions=VERSIONS)
    assert rep2["entries"] == ref["entries"] and rep2["counts"] == ref["counts"]
    assert {k for k in rep2 if k != "entries"} == {k for k in ref if k != "entries"}
    assert rep2["entries"][6]["status"] == "excluded_download_failed"          # explicit failure, no substitution


def test_tampered_checkpoint_or_sheet_stops(tmp_path):
    c = chain(tmp_path)
    out = tmp_path / "profile5_out"
    run(c, out, "profile5")
    sheet = next((out / "sheets").iterdir())
    sheet.write_bytes(b"tampered")
    with pytest.raises(M.MediaError, match="never overwritten"):
        run(c, out, "profile5")


def test_deadline_before_first_item_writes_nothing_complete(tmp_path):
    c = chain(tmp_path)
    rep, _ = run(c, tmp_path / "full400_x", "full400", deadline=0.0, item_reserve_seconds=60.0, clock=Counter())
    assert rep["kind"] == "decode_progress" and rep["done"] == 0


@pytest.mark.parametrize("field,value", [("receipt_sha256", "0" * 64),
                                         ("decode_protocol", "old/v1"),
                                         ("identity_sha256", "0" * 64),
                                         ("entry_sha256", "0" * 64),
                                         ("seconds", float("nan"))])
def test_checkpoint_identity_and_timing_mismatch_refused(tmp_path, field, value):
    c = chain(tmp_path)
    out = tmp_path / "profile5_out"
    run(c, out, "profile5")
    cp = out / "items" / f"{IDS[0]}.json"
    rec = json.loads(cp.read_bytes())
    rec[field] = value
    cp.write_bytes(M.canonical_json(rec))
    with pytest.raises(M.MediaError, match="never overwritten"):
        run(c, out, "profile5")


@pytest.mark.parametrize("change", ["receipt", "versions", "geometry", "decoder_receipt", "cohort", "limits"])
def test_immutable_run_identity_cannot_relabel_old_frames(tmp_path, monkeypatch, change):
    c = chain(tmp_path)
    out = tmp_path / "profile5_out"
    run(c, out, "profile5")
    kw = {}
    cohort = "profile5"
    if change == "receipt":
        rec = json.loads(c["receipt"].read_bytes())
        rec["entries"][0]["note"] = "same source hash, different receipt bytes"
        c["receipt"].write_bytes(M.canonical_json(rec))
    elif change == "versions":
        kw["versions"] = {**VERSIONS, "python": "different-build"}
    elif change == "geometry":
        monkeypatch.setattr(M, "FRAME_HASH", "different geometry/hash contract")
    elif change == "decoder_receipt":
        kw["decoder_receipt_sha256"] = "1" * 64
    elif change == "limits":
        kw["max_frames"] = 10
    else:
        cohort = "full400"
    with pytest.raises(M.MediaError, match="decode_identity.json.*never overwritten"):
        M.decode_resumable(c["receipt"], c["plan"], c["frozen"], c["root"], out, cohort=cohort,
                           decoder=FakeDecoder(), **{"versions": VERSIONS, **kw})


def test_deadline_reserve_uses_observed_duration_on_resume(tmp_path):
    c = chain(tmp_path)
    out = tmp_path / "full400_out"
    run(c, out, "full400", deadline=5.0, item_reserve_seconds=0.0, clock=Counter())
    cp = out / "items" / f"{IDS[0]}.json"
    rec = json.loads(cp.read_bytes())
    rec["seconds"] = 20.0
    cp.write_bytes(M.canonical_json(rec))
    decoder = FakeDecoder()
    rep, path = run(c, out, "full400", deadline=10.0, item_reserve_seconds=1.0, clock=Counter(), decoder=decoder)
    assert rep["kind"] == "decode_progress" and rep["complete"] is False
    assert rep["done"] == 1 and rep["remaining"] == len(IDS) - 1
    assert rep["next_item_reserve_seconds"] == 30.0 and decoder.counted == []
    assert "decode-progress-full400" in path.name


def test_sheet_manifest_preserves_ids_failure_reasons_and_report_binding(tmp_path):
    from grounded_norm_sft.hashing import sha256_file
    from grounded_norm_sft.runtime.ego import load_sheet_manifest, SheetLoader

    c = chain(tmp_path, failed={"id6"})
    class ZeroFrames(FakeDecoder):
        def count(self, path, max_frames):
            return 0 if Path(path).parent.name == "id5" else super().count(path, max_frames)
    report, report_path = run(c, tmp_path / "full400_out", "full400", decoder=ZeroFrames())
    report_sha = sha256_file(report_path)
    rows, path = M.sheet_manifest(report_path, report_sha, c["frozen"], cohort="full400")
    assert [r["id"] for r in rows] == IDS
    assert all(r["decode_report_sha256"] == report_sha and r["production"] for r in rows)
    assert [r["source_status"] for r in rows] == [e["status"] for e in report["entries"]]
    assert rows[5]["status"] == rows[6]["status"] == "decode_failed"
    assert rows[5]["reason"] == "zero_frames" and rows[6]["reason"] == "http_404"
    assert rows[6]["source_status"] == "excluded_download_failed" and rows[6]["sheet_path"] is None
    manifest = load_sheet_manifest(path, sha256_file(path), IDS)
    assert Path(rows[0]["sheet_path"]).is_absolute() and SheetLoader().load(manifest[IDS[0]]).size == (1024, 512)
    original = path.read_bytes()
    assert M.sheet_manifest(report_path, report_sha, c["frozen"], cohort="full400")[1] == path
    assert path.read_bytes() == original
    with pytest.raises(M.MediaError, match="SHA256"):
        M.sheet_manifest(report_path, "0" * 64, c["frozen"], cohort="full400")
    Path(rows[0]["sheet_path"]).write_bytes(b"changed")
    with pytest.raises(M.MediaError, match="sheet bytes differ"):
        M.sheet_manifest(report_path, report_sha, c["frozen"], cohort="full400")


def test_sheet_manifest_profile_is_separate_and_progress_is_refused(tmp_path):
    c = chain(tmp_path)
    _, profile = run(c, tmp_path / "profile5_out", "profile5")
    sha = M.hash_file(profile)[0]
    rows, path = M.sheet_manifest(profile, sha, c["frozen"], cohort="profile5")
    assert "profile5" in path.name and [r["id"] for r in rows] == IDS[:5]
    assert all(r["production"] is False for r in rows)
    with pytest.raises(M.MediaError, match="complete report"):
        M.sheet_manifest(profile, sha, c["frozen"], cohort="full400")
    _, progress = run(c, tmp_path / "full400_out", "full400", deadline=0, clock=Counter())
    with pytest.raises(M.MediaError, match="complete report"):
        M.sheet_manifest(progress, M.hash_file(progress)[0], c["frozen"], cohort="full400")


def test_sheet_manifest_keeps_all_400_frozen_ids_when_media_fails(tmp_path):
    ids = [f"frozen{i}" for i in range(400)]
    c = chain(tmp_path, failed=set(ids), ids=ids)
    report, path = run(c, tmp_path / "full400_out", "full400")
    rows, _ = M.sheet_manifest(path, M.hash_file(path)[0], c["frozen"], cohort="full400")
    assert report["counts"] == {"requested": 400, "ok": 0, "decode_failed": 0, "excluded_download_failed": 400}
    assert [r["id"] for r in rows] == ids and len(rows) == 400
    assert all(r["status"] == "decode_failed" and r["source_status"] == "excluded_download_failed"
               and r["reason"] == "http_404" for r in rows)


@pytest.mark.parametrize("change", ["missing", "reordered", "count", "escape", "geometry", "incomplete"])
def test_sheet_manifest_refuses_inconsistent_report(tmp_path, change):
    c = chain(tmp_path)
    report, path = run(c, tmp_path / "full400_out", "full400")
    if change == "missing":
        report["entries"].pop()
    elif change == "reordered":
        report["entries"].reverse()
    elif change == "count":
        report["counts"]["ok"] = 0
    elif change == "escape":
        report["entries"][0]["sheet_path"] = "../outside.png"
    elif change == "geometry":
        report["geometry"]["tile"] = 128
    else:
        report["complete"] = False
    path.write_bytes(M.canonical_json(report))
    with pytest.raises(M.MediaError):
        M.sheet_manifest(path, M.hash_file(path)[0], c["frozen"], cohort="full400")


# ------------------------------------------------------------------ guarded runtime phase

SLURM = {"SLURM_JOB_ID": "777", "SLURM_JOB_ACCOUNT": "cis260338p", "SLURM_JOB_PARTITION": "GPU-shared",
         "SLURM_GPUS_ON_NODE": "1"}


@pytest.fixture
def runtime_setup(tmp_path, monkeypatch):
    from grounded_norm_sft.data import overlap
    from grounded_norm_sft.runtime import pins as pins_mod

    remote = tmp_path / "remote"
    remote.mkdir()
    real_pins, real_sha = pins_mod.load_pins()
    p = copy.deepcopy(real_pins)
    p["psc"]["remote_root"] = str(remote)
    monkeypatch.setattr(pins_mod, "load_pins", lambda: (p, real_sha))
    monkeypatch.setattr(gates, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(ledger, "REMOTE_ROOT", str(remote))
    monkeypatch.setattr(gates, "MEDIA_PYTHON", str(remote) + "/.venv/bin/python")
    c = chain(tmp_path)
    monkeypatch.setattr(overlap, "FROZEN_MANIFEST_SHA256", hashlib.sha256(c["frozen"].read_bytes()).hexdigest())
    monkeypatch.setattr(gates, "MEDIA_DOWNLOAD_RECEIPT_SHA256", hashlib.sha256(c["receipt"].read_bytes()).hexdigest())
    t = json.loads((REPO / "configs" / "compute_approval_60su_v1.template.json").read_text())
    t.update(ledger_path=str(tmp_path / "ledger.jsonl"), remote_root=str(remote),
             source_approval={"path": str(REPO / "provenance" / "USER_COMPUTE_APPROVAL_20261022.txt"), "sha256": None})
    (tmp_path / "tmpl.json").write_text(json.dumps(t))
    env, sha = ledger.instantiate_approval(tmp_path / "tmpl.json", tmp_path / "approval.json", gates.PHASES)
    dr = tmp_path / "decoder_receipt.json"
    dr.write_text(json.dumps({"schema": gates.DECODER_RECEIPT_SCHEMA, "status": "verified",
                              "wheels": [{"wheel": {"name": "av"}}, {"wheel": {"name": "pillow"}}]}))
    sha_of = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()  # noqa: E731
    launch = {"schema": gates.LAUNCH_SCHEMA, "phase": "media_decode",
              "authorization": {"approval_path": str(tmp_path / "approval.json"), "approval_sha256": sha,
                                "reservation_id": None},
              "job": {"account": "cis260338p", "partition": "GPU-shared", "gres": "gpu:h100-80:1",
                      "remote_root": str(remote), "time_limit_minutes": 30, "stop_margin_minutes": 3},
              "paths": {"python": str(remote) + "/.venv/bin/python", "output_root": str(remote / "runs")},
              "media": {"cohort": "profile5", "frozen_path": str(c["frozen"]), "frozen_sha256": sha_of(c["frozen"]),
                        "receipt_path": str(c["receipt"]), "receipt_sha256": sha_of(c["receipt"]),
                        "plan_path": str(c["plan"]), "plan_sha256": sha_of(c["plan"]),
                        "decoder_receipt_path": str(dr), "decoder_receipt_sha256": sha_of(dr),
                        "media_root": str(c["root"]), "out_dir": str(remote / "runs" / "profile5_v1"),
                        "workers": 1, "item_reserve_seconds": 60}}
    return {"launch": launch, "env": env, "sha": sha, "pins": p, "pins_sha": real_sha, "tmp": tmp_path}


def _write(tmp, launch, name="launch.json"):
    path = tmp / name
    path.write_text(json.dumps(launch))
    return str(path)


def test_media_phase_runs_profile_and_marks_reservation(runtime_setup):
    s = runtime_setup
    rid = ledger.reserve(s["env"], s["sha"], "media_decode", 30)["reservation_id"]
    launch = copy.deepcopy(s["launch"])
    launch["authorization"]["reservation_id"] = rid
    lp = _write(s["tmp"], launch)
    res = media_decode(lp, env=SLURM, clock=Counter(), decoder=FakeDecoder(), versions=VERSIONS)
    assert res["status"] == "complete" and res["report_kind"] == "decode_profile_report" and not res["production"]
    acct = ledger.ledger_accounting(s["env"], s["sha"])
    assert acct["reservations"][rid]["started"]["slurm_job_id"] == "777"
    assert Path(res["run_receipt"]).exists() and res["media_script_sha256"]
    identity = json.loads((Path(launch["media"]["out_dir"]) / "decode_identity.json").read_text())
    assert identity["decoder_receipt_sha256"] == launch["media"]["decoder_receipt_sha256"]
    with pytest.raises(GateError, match="already used"):
        media_decode(lp, env=SLURM, clock=Counter(), decoder=FakeDecoder(), versions=VERSIONS)


def test_media_phase_outside_slurm_or_without_reservation_refused(runtime_setup):
    s = runtime_setup
    with pytest.raises(GateError, match="reservation_id missing"):
        gates.check_launch(s["launch"], "media_decode", s["pins"], s["pins_sha"], env=SLURM)
    rid = ledger.reserve(s["env"], s["sha"], "media_decode", 30)["reservation_id"]
    launch = copy.deepcopy(s["launch"])
    launch["authorization"]["reservation_id"] = rid
    with pytest.raises(GateError, match="SLURM_JOB_ID"):
        gates.check_launch(launch, "media_decode", s["pins"], s["pins_sha"], env={})
    assert gates.check_launch(launch, "media_decode", s["pins"], s["pins_sha"], env=SLURM)["model_pins_checked"] is False


@pytest.mark.parametrize("mutate,match", [
    (lambda L: L.__setitem__("data", {"normlens_manifest": "x"}), "must not carry"),
    (lambda L: L["paths"].__setitem__("model_dir", "/m"), "model_dir"),
    (lambda L: L["paths"].__setitem__("python", "/usr/bin/python3"), "CPU decoder environment"),
    (lambda L: L["media"].__setitem__("cohort", "first7"), "cohort"),
    (lambda L: L["media"].__setitem__("out_dir", L["media"]["out_dir"].replace("profile5_v1", "full400_v1")),
     "start with the cohort"),
    (lambda L: L["media"].__setitem__("workers", 4), "workers"),
    (lambda L: L["media"].__setitem__("frozen_sha256", "0" * 64), "accepted frozen"),
    (lambda L: L["media"].__setitem__("receipt_sha256", "0" * 64), "download receipt"),
    (lambda L: L["media"].__setitem__("item_reserve_seconds", 99999), "item_reserve_seconds"),
    (lambda L: L["job"].__setitem__("time_limit_minutes", 200), "max_wall_minutes"),
])
def test_media_gate_refusals(runtime_setup, mutate, match):
    s = runtime_setup
    launch = copy.deepcopy(s["launch"])
    mutate(launch)
    with pytest.raises(GateError, match=match):
        gates.check_launch(launch, "media_decode", s["pins"], s["pins_sha"], env=None, require_reservation=False)


def test_decoder_receipt_must_be_verified(runtime_setup):
    s = runtime_setup
    dr = s["tmp"] / "bad_decoder.json"
    dr.write_text(json.dumps({"schema": gates.DECODER_RECEIPT_SCHEMA, "status": "failed",
                              "wheels": [{"wheel": {"name": "pillow"}}]}))
    launch = copy.deepcopy(s["launch"])
    launch["media"]["decoder_receipt_path"] = str(dr)
    launch["media"]["decoder_receipt_sha256"] = hashlib.sha256(dr.read_bytes()).hexdigest()
    with pytest.raises(GateError) as ei:
        gates.check_launch(launch, "media_decode", s["pins"], s["pins_sha"], env=None, require_reservation=False)
    assert "status 'verified'" in str(ei.value) and "['av']" in str(ei.value)
