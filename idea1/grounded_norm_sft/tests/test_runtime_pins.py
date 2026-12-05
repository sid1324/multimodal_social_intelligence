"""Pins: provenance receipts vs configs/runtime_pins.json, installed-runtime and snapshot checks
on synthetic directories (no downloads, no weights)."""

import copy
import json
import os
from pathlib import Path

import pytest

from grounded_norm_sft.hashing import sha256_bytes, sha256_file
from grounded_norm_sft.runtime import pins as P
from grounded_norm_sft.runtime.errors import PinError

ROOT = P.project_root()


def real():
    return P.load_pins()[0]


def test_receipts_match_pins():
    pins = real()
    receipt = json.loads((ROOT / pins["transformers"]["receipt"]).read_text())
    assert receipt["sha"] == pins["transformers"]["git_sha"]
    assert sha256_file(ROOT / "provenance/native_source/modeling_qwen3_5.py") == pins["transformers"]["modeling_qwen3_5_sha256"]
    assert sha256_file(ROOT / pins["model"]["config_source"]) == pins["model"]["config_sha256"]
    assert P.receipt_metadata(pins)["sha"] == pins["model"]["hf_commit_sha"]


def test_open_pin_gates_reported():
    pins = real()
    gates = P.open_pin_gates(pins)
    # Accepted inventory closes the driver pin; CPU data-environment provenance is separate.
    assert pins["psc"]["approved_su_budget"] == 60 and "psc.approved_su_budget" not in gates
    assert gates == []
    assert all(g.startswith(("runtime_gates_open.", "model.", "psc.")) for g in gates)


@pytest.mark.parametrize("value", [None, "", 0])
def test_null_budget_fixture_is_an_open_gate(value):
    """Explicit test-only copy: an unset user budget must still be reported as an open gate."""
    pins = copy.deepcopy(real())
    pins["psc"]["approved_su_budget"] = value
    assert "psc.approved_su_budget" in P.open_pin_gates(pins)


def test_model_config_assertions():
    cfg = P.receipt_config(real())
    assert P.assert_model_config(cfg)["full_attention_layers"] == [3, 7, 11, 15, 19, 23, 27, 31]
    bad = copy.deepcopy(cfg)
    bad["text_config"]["layer_types"][3] = "linear_attention"
    with pytest.raises(PinError):
        P.assert_model_config(bad)
    bad = copy.deepcopy(cfg)
    bad["vision_config"]["deepstack_visual_indexes"] = [5]
    with pytest.raises(PinError):
        P.assert_model_config(bad)


def test_tokenizer_receipt_identities():
    tc = P.receipt_tokenizer_config(real())
    assert tc["eos_token"] == "<|im_end|>" and tc["pad_token"] == "<|endoftext|>"
    assert "generation_config.json" not in tc["siblings"]


def _info(**kw):
    pins = real()
    base = {"version": P.TRANSFORMERS_VERSION, "commit": pins["transformers"]["git_sha"],
            "modeling_path": str(ROOT / "provenance/native_source/modeling_qwen3_5.py")}
    return pins, {**base, **kw}


def test_verify_transformers_logic():
    pins, info = _info()
    assert P.verify_transformers(pins, info)["modeling_sha256"] == pins["transformers"]["modeling_qwen3_5_sha256"]
    for bad in ({"commit": None}, {"commit": "0" * 40}, {"version": "5.21.0"},
                {"modeling_path": str(ROOT / "pyproject.toml")}):
        with pytest.raises(PinError, match="PIN transformers"):
            P.verify_transformers(pins, _info(**bad)[1])


def test_installed_transformers_if_present():
    pytest.importorskip("transformers")
    pins = real()
    info = P.verify_transformers(pins)
    assert info["commit"] == pins["transformers"]["git_sha"]


def _snapshot(tmp_path, rev, shard_bytes=b"fake shard"):
    repo = tmp_path / "models--Qwen--Qwen3.5-9B"
    blobs, snap = repo / "blobs", repo / "snapshots" / rev
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    contents = {
        "config.json": (ROOT / "provenance/native_source/model-config.json").read_bytes(),
        "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}).encode(),
        "model-00001-of-00001.safetensors": shard_bytes,
    }
    for name, data in contents.items():
        digest = sha256_bytes(data)
        (blobs / digest).write_bytes(data)
        os.symlink(os.path.relpath(blobs / digest, snap), snap / name)
    return snap, sha256_bytes(shard_bytes)


def _pins_with_shard(shard_sha):
    pins = copy.deepcopy(real())
    pins["model"]["safetensors_shard_sha256"] = {"model-00001-of-00001.safetensors": shard_sha}
    return pins


def test_model_snapshot_integrity(tmp_path):
    rev = real()["model"]["hf_commit_sha"]
    snap, shard_sha = _snapshot(tmp_path, rev)
    rep = P.verify_model_dir(_pins_with_shard(shard_sha), snap)
    assert rep["revision"] == rev and rep["files"]["model-00001-of-00001.safetensors"]["sha256"] == shard_sha
    with pytest.raises(PinError, match="safetensors_shard_sha256"):
        P.verify_model_dir(real(), snap)  # open shard pin gate
    with pytest.raises(PinError, match="pinned"):
        P.verify_model_dir(_pins_with_shard("0" * 64), snap)


def test_model_snapshot_tamper_and_pickle(tmp_path):
    rev = real()["model"]["hf_commit_sha"]
    snap, shard_sha = _snapshot(tmp_path, rev)
    blob = (snap / "model-00001-of-00001.safetensors").resolve()
    blob.write_bytes(b"tampered")
    with pytest.raises(PinError, match="blob id"):
        P.verify_model_dir(_pins_with_shard(shard_sha), snap)
    snap2, sha2 = _snapshot(tmp_path / "b", rev)
    (snap2 / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(PinError, match="pickle"):
        P.verify_model_dir(_pins_with_shard(sha2), snap2)


def test_model_dir_without_revision_evidence(tmp_path):
    snap, sha = _snapshot(tmp_path, "not-the-revision")
    with pytest.raises(PinError, match="revision"):
        P.verify_model_dir(_pins_with_shard(sha), snap)


def test_processor_digest(tmp_path):
    for n in P.PROCESSOR_FILES:
        (tmp_path / n).write_text(n)
    d1, files = P.processor_assets_digest(tmp_path)
    assert sorted(files) == sorted(P.PROCESSOR_FILES)
    rep = P.verify_processor_dir(real(), tmp_path, require_pin=False)
    assert rep["assets_digest"] == d1 and rep["matches_pin"] is False
    with pytest.raises(PinError):
        P.verify_processor_dir(real(), tmp_path, require_pin=True)
    pins = copy.deepcopy(real())
    pins["model"]["processor_and_chat_template_sha256"] = d1
    assert P.verify_processor_dir(pins, tmp_path, require_pin=True)["matches_pin"]
    (tmp_path / "hack.py").write_text("x")
    with pytest.raises(PinError, match="code"):
        P.verify_processor_dir(pins, tmp_path, require_pin=False)


def test_runtime_packages_refuse_open_pins():
    pytest.importorskip("torch")
    with pytest.raises(PinError, match="runtime_gates_open"):
        pins = copy.deepcopy(real())
        pins["runtime_gates_open"]["gpu_driver"] = None
        P.verify_runtime_packages(pins)


def test_driver_pin_matches_accepted_inventory():
    path = ROOT / "provenance/psc_inventory_49600003.json"
    assert sha256_file(path) == "01f0fa875d383e7637a0a92019646c975f05f270aabfcbcc27c294c065a39b93"
    inventory = json.loads(path.read_text())
    assert inventory["status"] == "complete" and inventory["cuda"]["context_probe"]["ok"]
    driver = inventory["nvidia_smi_query"]["stdout"].split(",")[1].strip()
    assert real()["runtime_gates_open"]["gpu_driver"] == driver == "610.57.04"
