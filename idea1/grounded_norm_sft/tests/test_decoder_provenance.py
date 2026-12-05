"""Synthetic tests for scripts/verify_decoder_provenance.py. Builds tiny wheel ZIPs and installed
site directories read through the real importlib.metadata.PathDistribution; no wheel content is
executed, nothing is downloaded, and no real Pillow/PyAV import happens (import facts are injected)."""

import base64
import csv
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_decoder_provenance.py"
_spec = importlib.util.spec_from_file_location("verify_decoder_provenance", SCRIPT)
V = importlib.util.module_from_spec(_spec)
sys.modules["verify_decoder_provenance"] = V
_spec.loader.exec_module(V)

TAG = "cp311-cp311-manylinux_2_28_x86_64"
FILES = {"PIL/__init__.py": b"__version__ = '13.0.0'\n", "PIL/Image.py": b"# image\n",
         "PIL/_imaging.cpython-311-x86_64-linux-gnu.so": b"\x7fELF fake imaging",
         "pillow.libs/libjpeg-6dc8d115.so.62.4.0": b"\x7fELF fake jpeg"}
DI = "pillow-13.0.0.dist-info"


def rh(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def csv_text(rows) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def build_wheel(tmp, *, name="pillow", version="13.0.0", tag=TAG, files=None, record_edit=None, extra=None,
                metadata_version=None, wheel_tags=None, entry_points=None, fname=None):
    di = f"{name}-{version}.dist-info"
    members = dict(FILES if files is None else files)
    members[f"{di}/METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: {metadata_version or version}\n\n".encode()
    members[f"{di}/WHEEL"] = ("Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\n" +
                              "".join(f"Tag: {t}\n" for t in (wheel_tags or [tag]))).encode()
    if entry_points:
        members[f"{di}/entry_points.txt"] = entry_points.encode()
    rows = [[p, rh(b), str(len(b))] for p, b in members.items()] + [[f"{di}/RECORD", "", ""]]
    if record_edit:
        rows = record_edit(rows)
    path = Path(tmp) / (fname or f"{name}-{version}-{tag}.whl")
    with zipfile.ZipFile(path, "w") as z:
        for p, b in members.items():
            z.writestr(p, b)
        z.writestr(f"{di}/RECORD", csv_text(rows))
        for p, b in (extra or {}).items():
            z.writestr(p, b)
    return path


def install(site, wheel, *, alter=None, skip=(), extra_installed=None, pyc=True):
    """Simulate a pip install: copy members, write install-generated dist-info files and RECORD."""
    site = Path(site)
    alter = alter or {}
    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        di = next(n.split("/")[0] for n in names if n.endswith(".dist-info/METADATA"))
        rows = []
        for n in names:
            if n == f"{di}/RECORD":
                continue
            data = z.read(n)
            rows.append([n, rh(data), str(len(data))])
            if n in skip:
                continue
            target = site / n
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(alter.get(n, data))
    generated = {f"{di}/INSTALLER": b"pip\n", f"{di}/REQUESTED": b""}
    if pyc:
        generated["PIL/__pycache__/Image.cpython-311.pyc"] = b"bytecode"
    for n, data in {**generated, **(extra_installed or {})}.items():
        (site / n).parent.mkdir(parents=True, exist_ok=True)
        (site / n).write_bytes(data)
        rows.append([n, rh(data), str(len(data))])
    rows.append([f"{di}/RECORD", "", ""])
    (site / di / "RECORD").write_text(csv_text(rows))
    return md.PathDistribution(site / di)


def sub(tmp, name):
    d = Path(tmp) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def facts_ok(name, dist):
    f = str(Path(dist.locate_file("PIL/__init__.py")).resolve())
    return {"module": "PIL", "module_file": f, "expected_module_file": f, "__version__": dist.version,
            "libjpeg_turbo": "3.2.0"}


def run(wheels, dists, facts=facts_ok):
    def find(name):
        key = V.normalize(name)
        if key not in dists:
            raise md.PackageNotFoundError(name)
        return dists[key]
    return V.verify([Path(w) for w in wheels], find_distribution=find, facts_fn=facts)


def setup(tmp_path, **wheel_kw):
    wheel = build_wheel(tmp_path, **wheel_kw)
    return wheel, install(tmp_path / "site", wheel)


def problems(receipt):
    return " | ".join(p for w in receipt["wheels"] for p in w["problems"])


# ------------------------------------------------------------------ happy path

def test_verified_receipt_contents_and_determinism(tmp_path):
    wheel, dist = setup(tmp_path)
    r = run([wheel], {"pillow": dist})
    assert r["status"] == "verified", problems(r)
    w = r["wheels"][0]
    assert w["wheel"]["sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert w["wheel"]["tags"] == [TAG] == w["wheel"]["wheel_metadata_tags"]
    inst = w["installed"]
    assert inst["verified_files"] == inst["wheel_record_files"] == 6        # 4 package + METADATA + WHEEL
    assert [b["path"] for b in inst["native_binaries"]] == ["PIL/_imaging.cpython-311-x86_64-linux-gnu.so",
                                                            "pillow.libs/libjpeg-6dc8d115.so.62.4.0"]
    assert inst["native_binaries"][1]["sha256"] == hashlib.sha256(FILES["pillow.libs/libjpeg-6dc8d115.so.62.4.0"]).hexdigest()
    assert inst["install_generated_dist_info"] == ["INSTALLER", "RECORD", "REQUESTED"] and inst["bytecode_files"] == 1
    assert w["import_facts"]["libjpeg_turbo"] == "3.2.0"
    assert "authenticity" in r["scope"]
    assert json.dumps(run([wheel], {"pillow": dist}), sort_keys=True) == json.dumps(r, sort_keys=True)


def test_compressed_platform_tags(tmp_path):
    tag = "cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64"
    wheel, dist = setup(tmp_path, tag=tag, wheel_tags=["cp311-cp311-manylinux_2_27_x86_64",
                                                       "cp311-cp311-manylinux_2_28_x86_64"])
    assert run([wheel], {"pillow": dist})["status"] == "verified"


# ------------------------------------------------------------------ wheel archive / RECORD corruption

def _edit(path, **cols):
    def f(rows):
        return [[r[0], cols.get("hash", r[1]), cols.get("size", r[2])] if r[0] == path else r for r in rows]
    return f


@pytest.mark.parametrize("kw,needle", [
    ({"record_edit": _edit("PIL/Image.py", hash=rh(b"other"))}, "does not match its RECORD"),
    ({"record_edit": _edit("PIL/Image.py", size="999")}, "does not match its RECORD"),
    ({"record_edit": _edit("PIL/Image.py", size="-1")}, "nonnegative integer"),
    ({"record_edit": _edit("PIL/Image.py", hash="md5=abc")}, "malformed RECORD hash"),
    ({"record_edit": _edit("PIL/Image.py", hash="")}, "without hash"),
    ({"record_edit": lambda rows: rows + [rows[0]]}, "duplicate wheel RECORD"),
    ({"record_edit": lambda rows: rows + [["PIL/missing.py", rh(b"x"), "1"]]}, "RECORD/zip mismatch"),
    ({"record_edit": lambda rows: rows + [["../evil.py", rh(b"x"), "1"]]}, "RECORD/zip mismatch"),
    ({"record_edit": lambda rows: rows[:1] + [["PIL/Image.py", "x"]] + rows[1:]}, "malformed RECORD row"),
    ({"extra": {"PIL/unlisted.py": b"x"}}, "RECORD/zip mismatch"),
    ({"extra": {"../evil.py": b"x"}}, "unsafe zip member"),
    ({"metadata_version": "12.0.0"}, "wheel METADATA"),
    ({"wheel_tags": ["py3-none-any"]}, "WHEEL Tag lines"),
])
def test_wheel_corruption_fails(tmp_path, kw, needle):
    wheel = build_wheel(tmp_path, **kw)
    r = run([wheel], {})
    assert r["status"] == "failed" and needle in problems(r)


def test_symlink_member_and_bad_filename(tmp_path):
    wheel = build_wheel(tmp_path)
    with zipfile.ZipFile(wheel, "a") as z:
        info = zipfile.ZipInfo("PIL/link.py")
        info.external_attr = (0o120777 << 16)
        z.writestr(info, "Image.py")
    assert "symlink" in problems(run([wheel], {}))
    bad = tmp_path / "pillow.whl"
    bad.write_bytes(b"not a wheel")
    assert "PEP 427" in problems(run([bad], {}))
    junk = tmp_path / "pillow-13.0.0-cp311-cp311-linux_x86_64.whl"
    junk.write_bytes(b"not a zip")
    assert "BadZipFile" in problems(run([junk], {}))


@pytest.mark.parametrize("p,ok", [("PIL/a.py", True), ("../a", False), ("/abs", False), ("a\\b", False),
                                  ("C:x", False), ("a//b", False), ("./a", False), ("a\x00b", False), ("", False)])
def test_safe_rel(p, ok):
    assert V.safe_rel(p) is ok


# ------------------------------------------------------------------ installed distribution

def test_wrong_or_missing_distribution(tmp_path):
    wheel = build_wheel(tmp_path)
    assert "not installed" in problems(run([wheel], {}))
    other = build_wheel(sub(tmp_path, "o"), version="12.0.0",
                        files={**FILES, "PIL/__init__.py": b"__version__ = '12.0.0'\n"})
    dist12 = install(tmp_path / "site12", other)
    assert "installed distribution" in problems(run([wheel], {"pillow": dist12}))


def test_altered_or_missing_installed_binary(tmp_path):
    wheel = build_wheel(tmp_path)
    lib = "pillow.libs/libjpeg-6dc8d115.so.62.4.0"
    dist = install(tmp_path / "s1", wheel, alter={lib: b"\x7fELF patched"})
    r = run([wheel], {"pillow": dist})
    assert r["status"] == "failed" and f"installed file differs from wheel: {lib}" in problems(r)
    assert "import_facts" not in r["wheels"][0]                     # no import after a file mismatch
    dist = install(tmp_path / "s2", wheel, skip=(lib,))
    assert f"missing or not regular: {lib}" in problems(run([wheel], {"pillow": dist}))


def test_altered_installed_metadata_and_unexpected_extra(tmp_path):
    wheel = build_wheel(tmp_path)
    meta = f"{DI}/METADATA"
    dist = install(tmp_path / "s1", wheel,
                   alter={meta: b"Metadata-Version: 2.1\nName: pillow\nVersion: 13.0.0\nSummary: edited\n\n"})
    assert f"installed file differs from wheel: {meta}" in problems(run([wheel], {"pillow": dist}))
    dist = install(tmp_path / "s2", wheel, extra_installed={"PIL/injected.so": b"\x7fELF"})
    assert "installed files not from the wheel" in problems(run([wheel], {"pillow": dist}))


def test_console_scripts_only_with_entry_points(tmp_path):
    script = {"../../../bin/pyav": b"#!python\n"}
    wheel = build_wheel(sub(tmp_path, "a"), entry_points="[console_scripts]\npyav = av.__main__:main\n")
    dist = install(tmp_path / "a" / "lib" / "python3.11" / "site-packages", wheel, extra_installed=script)
    r = run([wheel], {"pillow": dist})
    assert r["status"] == "verified", problems(r)
    assert r["wheels"][0]["installed"]["console_scripts"] == ["../../../bin/pyav"]
    wheel2 = build_wheel(sub(tmp_path, "b"))
    dist2 = install(tmp_path / "b" / "lib" / "python3.11" / "site-packages", wheel2, extra_installed=script)
    assert "installed files not from the wheel" in problems(run([wheel2], {"pillow": dist2}))


# ------------------------------------------------------------------ import facts, duplicates, receipts

def test_import_path_and_version_mismatch(tmp_path):
    wheel, dist = setup(tmp_path)

    def elsewhere(name, d):
        return {**facts_ok(name, d), "module_file": "/other/site-packages/PIL/__init__.py"}

    def old(name, d):
        return {**facts_ok(name, d), "__version__": "12.0.0"}

    assert "not the verified distribution" in problems(run([wheel], {"pillow": dist}, elsewhere))
    assert "__version__ 12.0.0 != distribution 13.0.0" in problems(run([wheel], {"pillow": dist}, old))


def test_duplicate_wheels_for_one_distribution(tmp_path):
    a = build_wheel(tmp_path)
    b = build_wheel(tmp_path, tag="cp311-cp311-macosx_11_0_arm64")
    dist = install(tmp_path / "site", a)
    r = run([a, b], {"pillow": dist})
    assert r["status"] == "failed" and "more than one wheel" in problems(r)


def test_receipt_write_once(tmp_path):
    wheel, dist = setup(tmp_path)
    r = run([wheel], {"pillow": dist})
    out = tmp_path / "out" / "receipt.json"
    V.write_receipt(out, r)
    V.write_receipt(out, r)                                         # identical bytes: no-op
    with pytest.raises(V.VerifyError, match="write-once"):
        V.write_receipt(out, {**r, "status": "failed"})
    assert json.loads(out.read_text())["status"] == "verified"


def test_cli_missing_wheel_is_usage_error(tmp_path, capsys):
    assert V.main(["--wheel", str(tmp_path / "absent.whl"), "--output", str(tmp_path / "r.json")]) == 2
    assert not (tmp_path / "r.json").exists()
