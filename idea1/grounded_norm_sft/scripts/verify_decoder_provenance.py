#!/usr/bin/env python3
"""CPU metadata-only verifier: do the installed Pillow / PyAV distributions correspond to explicit local wheels?

For each --wheel:
  * SHA256/size of the wheel file; PEP 427 filename (name, version, build, tags) vs the wheel's own
    METADATA (Name/Version) and WHEEL (Tag lines, Root-Is-Purelib).
  * Wheel RECORD: parsed with csv, every path safe (relative, no '..', no backslash/drive/control
    chars), every zip member listed exactly once, sha256=urlsafe-b64 hash and size verified against the
    member bytes (only RECORD/RECORD.jws/RECORD.p7s may be unhashed). Symlink/duplicate members fail.
  * Installed distribution (importlib.metadata): same normalized name and exact version; every
    hash-bearing wheel package file exists at dist.locate_file(path) with identical sha256 and size
    (native bundled libraries included); wheel dist-info files (METADATA, WHEEL, licenses, ...) are
    byte-identical when installed. Install-generated dist-info files (INSTALLER, REQUESTED,
    direct_url.json, RECORD), __pycache__ bytecode and console scripts declared in entry_points.txt
    may exist only in the installed RECORD; any other extra installed file fails.
  * Optional import facts (default on): imported module file is the verified installed file; Pillow
    PIL.__version__ and PIL.features.version('libjpeg_turbo'); PyAV av.__version__ and av.library_versions.

Scope: this proves byte correspondence between the given wheel files and the installed files. It
does NOT establish publisher authenticity (no signature/attestation check), how the wheel was
obtained, or behaviour of the binaries. Wheel contents are only read as bytes, never executed or
extracted; nothing is downloaded. Receipts are deterministic JSON (no timestamps) and write-once.

Exit codes: 0 verified, 1 verification failure (receipt still written with problems), 2 usage/IO error.
"""

from __future__ import annotations

import argparse
import base64
import csv
import email.parser
import hashlib
import io
import itertools
import json
import os
import platform
import re
import sys
import sysconfig
import zipfile
from pathlib import Path, PurePosixPath

SCHEMA = "decoder_wheel_provenance/v1"
SCOPE = ("Byte correspondence between the explicitly supplied wheel files and the installed distribution files "
         "(wheel RECORD hashes/sizes == wheel member bytes == installed files). Not a publisher-authenticity, "
         "signature, provenance-of-download or binary-behaviour claim.")
UNHASHED_OK = {"RECORD", "RECORD.jws", "RECORD.p7s"}
INSTALL_GENERATED = {"INSTALLER", "REQUESTED", "direct_url.json", "RECORD"}
NATIVE_RE = re.compile(r"\.(so|dylib|pyd|dll)(\.[0-9][0-9.]*)?$")
IMPORT_MODULE = {"pillow": "PIL", "av": "av"}
CHUNK = 1 << 20


class VerifyError(Exception):
    pass


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def record_hash(data_sha256: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(data_sha256).rstrip(b"=").decode("ascii")


def hash_stream(f) -> tuple[bytes, int]:
    h, n = hashlib.sha256(), 0
    while buf := f.read(CHUNK):
        h.update(buf)
        n += len(buf)
    return h.digest(), n


def hash_path(path: Path) -> tuple[bytes, int]:
    with open(path, "rb") as f:
        return hash_stream(f)


def safe_rel(p: str) -> bool:
    if not p or "\\" in p or p.startswith("/") or re.match(r"^[A-Za-z]:", p) or any(ord(c) < 32 or ord(c) == 127 for c in p):
        return False
    return all(part not in ("", ".", "..") for part in p.split("/"))


def parse_wheel_filename(filename: str) -> dict:
    if not filename.endswith(".whl"):
        raise VerifyError(f"{filename}: not a .whl file")
    parts = filename[:-4].split("-")
    if len(parts) not in (5, 6):
        raise VerifyError(f"{filename}: not a PEP 427 wheel filename")
    name, version = parts[0], parts[1]
    build = parts[2] if len(parts) == 6 else None
    py, abi, plat = parts[-3:]
    tags = sorted("-".join(t) for t in itertools.product(py.split("."), abi.split("."), plat.split(".")))
    return {"name": name, "version": version, "build_tag": build, "tags": tags}


def _read_record(text: str, where: str) -> list[tuple[str, str, str]]:
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if len(row) != 3:
            raise VerifyError(f"{where}: malformed RECORD row {row!r}")
        rows.append((row[0], row[1], row[2]))
    return rows


def _parse_hash(value: str) -> str | None:
    if not value:
        return None
    algo, sep, digest = value.partition("=")
    if algo != "sha256" or not sep or not re.fullmatch(r"[A-Za-z0-9_-]{43}", digest):
        raise VerifyError(f"unsupported or malformed RECORD hash {value!r} (sha256 urlsafe-b64 required)")
    return value


# ---------------------------------------------------------------- wheel

def inspect_wheel(wheel_path: Path) -> dict:
    """Read-only wheel inspection; returns entries {path: (record_hash|None, size|None)} after verification."""
    fn = parse_wheel_filename(wheel_path.name)
    digest, size = hash_path(wheel_path)
    with zipfile.ZipFile(wheel_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise VerifyError("duplicate zip members")
        for i in infos:
            if not safe_rel(i.filename):
                raise VerifyError(f"unsafe zip member path {i.filename!r}")
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise VerifyError(f"symlink zip member {i.filename!r}")
        di = sorted({n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")})
        want_di = [d for d in di if normalize(d[:-len(".dist-info")].rsplit("-", 1)[0]) == normalize(fn["name"])
                   and d[:-len(".dist-info")].rsplit("-", 1)[-1] == fn["version"]]
        if len(di) != 1 or len(want_di) != 1:
            raise VerifyError(f"wheel must contain exactly one {fn['name']}-{fn['version']}.dist-info (found {di})")
        dist_info = want_di[0]
        meta = email.parser.Parser().parsestr(zf.read(f"{dist_info}/METADATA").decode("utf-8"))
        if normalize(meta.get("Name", "")) != normalize(fn["name"]) or meta.get("Version") != fn["version"]:
            raise VerifyError(f"wheel METADATA {meta.get('Name')} {meta.get('Version')} != filename "
                              f"{fn['name']} {fn['version']}")
        wheel_meta = email.parser.Parser().parsestr(zf.read(f"{dist_info}/WHEEL").decode("utf-8"))
        wtags = sorted(wheel_meta.get_all("Tag") or [])
        if wtags != fn["tags"]:
            raise VerifyError(f"WHEEL Tag lines {wtags} != filename tags {fn['tags']}")
        rows = _read_record(zf.read(f"{dist_info}/RECORD").decode("utf-8"), "wheel RECORD")
        paths = [r[0] for r in rows]
        if len(set(paths)) != len(paths):
            raise VerifyError("duplicate wheel RECORD paths")
        if set(paths) != set(names):
            raise VerifyError(f"wheel RECORD/zip mismatch: unlisted {sorted(set(names) - set(paths))[:5]}, "
                              f"missing {sorted(set(paths) - set(names))[:5]}")
        entries = {}
        for path, h, sz in rows:
            if not safe_rel(path):
                raise VerifyError(f"unsafe RECORD path {path!r}")
            h = _parse_hash(h)
            base = PurePosixPath(path)
            if h is None:
                if not (base.parent.name == dist_info and base.name in UNHASHED_OK and not sz):
                    raise VerifyError(f"RECORD entry without hash: {path!r}")
                entries[path] = (None, None)
                continue
            if not sz.isdigit():
                raise VerifyError(f"RECORD size for {path!r} is not a nonnegative integer")
            with zf.open(path) as f:
                d, n = hash_stream(f)
            if record_hash(d) != h or n != int(sz):
                raise VerifyError(f"wheel member {path!r} does not match its RECORD hash/size")
            entries[path] = (h, n)
        ep = zf.read(f"{dist_info}/entry_points.txt").decode("utf-8") if f"{dist_info}/entry_points.txt" in names else ""
    if any(p.split("/")[0].endswith(".data") for p in entries):
        raise VerifyError("wheel .data/ scheme directories are not supported by this verifier")
    return {"filename": wheel_path.name, "sha256": digest.hex(), "size": size, **fn, "dist_info": dist_info,
            "wheel_metadata_tags": wtags, "root_is_purelib": wheel_meta.get("Root-Is-Purelib"),
            "has_console_scripts": "[console_scripts]" in ep or "[gui_scripts]" in ep, "entries": entries,
            "wheel_bytes": wheel_path}


# ---------------------------------------------------------------- installed

def _installed_dist_info(dist) -> str:
    for f in dist.files or []:
        parts = PurePosixPath(str(f)).parts
        if len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] == "METADATA":
            return parts[0]
    raise VerifyError("installed distribution has no dist-info/METADATA in its RECORD")


def verify_installed(w: dict, dist) -> dict:
    problems = []
    name, version = dist.metadata["Name"], dist.version
    if normalize(name or "") != normalize(w["name"]) or version != w["version"]:
        raise VerifyError(f"installed distribution {name} {version} != wheel {w['name']} {w['version']}")
    files = dist.files
    if not files:
        raise VerifyError("installed distribution has no RECORD (cannot compare files)")
    inst_di = _installed_dist_info(dist)
    installed = {str(f): f for f in files}
    wheel_di = w["dist_info"]
    expected = {}  # installed relpath -> (record hash, size, wheel path)
    for path, (h, n) in w["entries"].items():
        if h is None:
            continue
        rel = inst_di + path[len(wheel_di):] if path.startswith(wheel_di + "/") else path
        expected[rel] = (h, n, path)
    native = []
    for rel, (h, n, wpath) in sorted(expected.items()):
        target = Path(dist.locate_file(rel))
        if target.is_symlink() or not target.is_file():
            problems.append(f"installed file missing or not regular: {rel}")
            continue
        d, size = hash_path(target)
        if record_hash(d) != h or size != n:
            problems.append(f"installed file differs from wheel: {rel}")
            continue
        rec = installed.get(rel)
        if rec is None:
            problems.append(f"installed RECORD does not list wheel file {rel}")
        elif rec.hash is not None and (f"{rec.hash.mode}={rec.hash.value}" != h or rec.size != n):
            problems.append(f"installed RECORD hash/size differs from wheel for {rel}")
        if NATIVE_RE.search(wpath):
            native.append({"path": wpath, "sha256": d.hex(), "size": size})
    generated, bytecode, scripts, extras = [], 0, [], []
    for rel in sorted(set(installed) - set(expected)):
        p = PurePosixPath(rel)
        if p.parts[0] == inst_di and len(p.parts) == 2 and (p.name in INSTALL_GENERATED or
                                                            p.name in UNHASHED_OK):
            generated.append(p.name)
        elif "__pycache__" in p.parts and p.suffix == ".pyc":
            bytecode += 1
        elif p.parts[0] == ".." and w["has_console_scripts"]:
            scripts.append(rel)
        else:
            extras.append(rel)
    if extras:
        problems.append(f"installed files not from the wheel: {extras[:10]}")
    package_hashes = {wpath: h for _, (h, _, wpath) in sorted(expected.items())}
    return {"problems": problems, "report": {
        "distribution_name": name, "distribution_version": version, "dist_info": inst_di,
        "location": str(Path(dist.locate_file("")).resolve()),
        "verified_files": len(expected) - sum(1 for p in problems if p.startswith(("installed file", "installed RECORD"))),
        "wheel_record_files": len(expected),
        "file_hashes_sha256": hashlib.sha256(json.dumps(package_hashes, sort_keys=True, separators=(",", ":"))
                                             .encode()).hexdigest(),
        "native_binaries": native,
        "install_generated_dist_info": sorted(set(generated)), "bytecode_files": bytecode, "console_scripts": scripts}}


def import_facts(name: str, dist) -> dict:
    """Import the installed package (not wheel contents) and record runtime-reported versions."""
    import importlib
    mod_name = IMPORT_MODULE.get(normalize(name))
    if mod_name is None:
        return {}
    mod = importlib.import_module(mod_name)
    facts = {"module": mod_name, "module_file": str(Path(mod.__file__).resolve()),
             "expected_module_file": str(Path(dist.locate_file(f"{mod_name}/__init__.py")).resolve()),
             "__version__": getattr(mod, "__version__", None)}
    if mod_name == "PIL":
        from PIL import features
        facts["libjpeg_turbo"] = features.version("libjpeg_turbo")
    else:
        facts["library_versions"] = {k: ".".join(map(str, v)) if isinstance(v, tuple) else str(v)
                                     for k, v in sorted(mod.library_versions.items())}
    return facts


def check_import_facts(facts: dict, version: str) -> list[str]:
    if not facts:
        return []
    probs = []
    if facts["module_file"] != facts["expected_module_file"]:
        probs.append(f"imported {facts['module']} from {facts['module_file']}, not the verified distribution")
    if facts["__version__"] != version:
        probs.append(f"imported {facts['module']}.__version__ {facts['__version__']} != distribution {version}")
    return probs


# ---------------------------------------------------------------- receipt

def verify(wheels: list[Path], *, find_distribution=None, facts_fn=import_facts, collect_imports=True) -> dict:
    """find_distribution(name) -> importlib.metadata Distribution (tests inject PathDistribution)."""
    import importlib.metadata as md
    find_distribution = find_distribution or md.distribution
    results, seen = [], set()
    for path in sorted(wheels, key=lambda p: Path(p).name):
        path = Path(path)
        entry = {"filename": path.name, "problems": []}
        try:
            w = inspect_wheel(path)
            key = normalize(w["name"])
            if key in seen:
                raise VerifyError(f"more than one wheel supplied for distribution {w['name']}")
            seen.add(key)
            entry["wheel"] = {k: w[k] for k in ("sha256", "size", "name", "version", "build_tag", "tags",
                                                "wheel_metadata_tags", "root_is_purelib", "dist_info")}
            try:
                dist = find_distribution(w["name"])
            except md.PackageNotFoundError:
                raise VerifyError(f"distribution {w['name']} is not installed")
            inst = verify_installed(w, dist)
            entry["installed"] = inst["report"]
            entry["problems"] += inst["problems"]
            if collect_imports and not inst["problems"]:
                facts = facts_fn(w["name"], dist)
                entry["import_facts"] = facts
                entry["problems"] += check_import_facts(facts, dist.version)
        except (VerifyError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, OSError) as exc:
            entry["problems"].append(f"{type(exc).__name__}: {exc}")
        entry["status"] = "verified" if not entry["problems"] else "failed"
        results.append(entry)
    return {"schema": SCHEMA, "scope": SCOPE,
            "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                       "platform": sysconfig.get_platform()},
            "status": "verified" if results and all(r["status"] == "verified" for r in results) else "failed",
            "wheels": results}


def write_receipt(path: Path, receipt: dict) -> None:
    data = (json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() == data:
            return
        raise VerifyError(f"{path} exists with different content; receipts are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wheel", action="append", required=True, help="local wheel file (repeatable)")
    ap.add_argument("--output", required=True, help="receipt JSON path (write-once)")
    ap.add_argument("--skip-import-facts", action="store_true", help="do not import the installed packages")
    a = ap.parse_args(argv)
    wheels = [Path(w) for w in a.wheel]
    missing = [str(w) for w in wheels if not w.is_file()]
    if missing:
        print(f"error: wheel not found: {missing}", file=sys.stderr)
        return 2
    receipt = verify(wheels, collect_imports=not a.skip_import_facts)
    try:
        write_receipt(Path(a.output), receipt)
    except (VerifyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for r in receipt["wheels"]:
        print(f"{r['status']}: {r['filename']}" + ("" if r["status"] == "verified" else f" {r['problems']}"),
              file=sys.stderr)
    return 0 if receipt["status"] == "verified" else 1


if __name__ == "__main__":
    sys.exit(main())
