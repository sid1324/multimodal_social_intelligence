from pathlib import Path

import pytest

from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.runtime import source_snapshot
from grounded_norm_sft.runtime.errors import GateError


def test_release_manifest_identity_coverage_tamper_and_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(source_snapshot, "REMOTE_ROOT", str(tmp_path))
    root = tmp_path / "releases" / ("a" * 64)
    file = root / "src" / "package" / "runtime.py"
    file.parent.mkdir(parents=True)
    file.write_text("pass\n")
    (root / "SOURCE_SNAPSHOT_SHA256").write_text(root.name + "\n")
    (root / "SHA256SUMS").write_text(f"{sha256_file(file)}  src/package/runtime.py\n")
    assert source_snapshot.verify_source_snapshot(str(root), root.name) == root.name
    with pytest.raises(GateError, match="identity"):
        source_snapshot.verify_source_snapshot(str(root), "b" * 64)
    missing = file.with_name("other.py")
    missing.write_text("pass\n")
    with pytest.raises(GateError, match="cover"):
        source_snapshot.verify_source_snapshot(str(root))
    missing.unlink()
    file.write_text("changed\n")
    with pytest.raises(GateError, match="hash mismatch"):
        source_snapshot.verify_source_snapshot(str(root))
    file.unlink()
    file.symlink_to(tmp_path / "outside.py")
    with pytest.raises(GateError, match="symlinked"):
        source_snapshot.verify_source_snapshot(str(root))
