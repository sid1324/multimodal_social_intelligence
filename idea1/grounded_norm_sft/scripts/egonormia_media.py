#!/usr/bin/env python3
"""Pinned EgoNormia cohort + pre-action media utility (plan A5, v1 protocol).

  freeze     derive the locked <=400-ID cohort from the pinned 1853-record final_data.json:
             schema-validity-only exclusions, order by sha256(utf8('ego_midterm20261021|'+id))
             then id, take the first 400. No media input, so availability cannot affect it.
  reconcile  coverage counts for the pinned source vs the pinned media inventory, optionally vs
             the superseded 1743-row HF parquet (historical only). No network.
  plan       re-derive and verify the frozen manifest, require pinned media for every ID (fail
             listing missing IDs; never shrink/replace), fetch source LFS sha256+size of each
             video/<id>/video_prev.mp4 at the pinned revision; write the plan only if all verify.
  download   fetch exactly the planned files into --root via .part + streamed sha256/size +
             os.replace; existing files are kept only if they verify; mismatches are quarantined.
  decode     validate receipt/plan/frozen chain, re-hash sources, build A5 eight-frame sheets
             with the pinned PyAV/FFmpeg/Pillow decoder, plus exact RGB identity and ImageHash pHash
             of each raw selected frame (label-free near-duplicate audit metadata).
  sheet-manifest  verify a complete report and its sheet bytes, then write the Ego runtime JSONL.

Protocol constants (source sha, media revision, decoder pins) have no CLI override: a different
tuple needs a new protocol version. Source hashes come only from the LFS oid/size (paths-info) or
X-Linked-Etag/X-Linked-Size (HEAD without redirects), never the CDN ETag. Gold fields are read only
for schema/type checks and historical equality counts; they are never written to any output and
never order or select IDs. Public files only: no token is read or sent; non-https redirects are
refused. Source-group identity is not derived from ID prefixes. Download/decode failures are
reported exclusions in the full denominator, never replacements or empty predictions. Every output
is written once: an existing file with different bytes is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HF = "https://huggingface.co"
REPO = "open-social-world/EgoNormia"
MEDIA_REVISION = "2937df7fa96d8515417e7b5122fbf8eaeeaeee86"
ANNOTATION_FILENAME = "final_data.json"
ANNOTATION_SHA256 = "0f19bc41374bf13b359a55fb65b4ba3e5db5a217c31727bc9ff5b1fa6d32e225"
CORRECT_FIELD, SENSIBLE_FIELD = "correct", "sensibles"     # zero-based, scorer-only
# Superseded 1743-row HF tuple: historical reconciliation only, never a production input.
HISTORICAL_HF = {"revision": "696ae37531a069b44097eacbfffab131651791d7", "path": "default/train/0000.parquet",
                 "sha256": "0dce88b77f3c0f911b015466d0efac211d5d71f71f956294de361c7b5aa97cb7",
                 "fields": ("correct_idx", "sensible_idx")}
SORT_PREFIX = "ego_midterm20261021|"
MAX_IDS, DIAG_IDS, PROFILE_IDS = 400, 32, 5
NUM_OPTIONS = 5
FROZEN_SCHEMA = "egonormia_eval_ids/v1"
MEDIA_SCHEMA = "egonormia_media/v2"
SELECTION_RULE = (
    "eligible = schema-valid records only (id safe and equal to its key; behaviors and justifications are "
    "lists of exactly 5 strings with at most one empty behavior; correct is int 0..4; sensibles is a list of "
    "int 0..4); order = ascending (sha256_hex(utf8('ego_midterm20261021|' + id)), id); take the first 400; "
    "no media-availability, decode, gold-value or outcome-based selection; no replacements")
DECODE_PROTOCOL = "egonormia_a5_sheet/v2"   # v2: adds per-selected-frame pHash audit metadata
# name -> (import module, distribution, pinned import __version__, pinned distribution version)
PINNED_PACKAGES = {"av": ("av", "av", "18.1.0", "18.1.0"), "pillow": ("PIL", "pillow", "13.0.0", "13.0.0"),
                   "imagehash": ("imagehash", "ImageHash", "4.3.2", "4.3.2"),
                   "numpy": ("numpy", "numpy", "1.26.4", "1.26.4"), "scipy": ("scipy", "scipy", "1.14.1", "1.14.1"),
                   "pywavelets": ("pywt", "PyWavelets", "1.8.0", "1.9.0")}   # upstream import/dist discrepancy
PINNED_FFMPEG = {"avutil": "60.26.102", "avcodec": "62.28.102", "avformat": "62.12.102", "avdevice": "62.3.102",
                 "avfilter": "11.14.102", "swscale": "9.5.102", "swresample": "6.3.102"}
FRAME_HASH = ("sha256(struct.pack('>II', width, height) + RGB24 bytes); identical contract to "
              "grounded_norm_sft.hashing.rgb_identity_hash")
FRAME_PHASH = ("imagehash.phash(raw selected RGB frame, hash_size=8, highfreq_factor=4), bits row-major MSB-first, "
               "'%016x'; identical to grounded_norm_sft.data.images.phash_int; computed on the original decoded "
               "frame (not the tile or contact sheet), one per sheet position including repeats")
FRAMES, TILE, SHEET_W, SHEET_H = 8, 256, 1024, 512
MAX_WORKERS = 8
CHUNK = 1 << 20
MAX_JSON_BYTES = 16 << 20
UA = "grounded-norm-sft-egonormia-media/2"
DEFAULT_FROZEN_OUT = Path(__file__).resolve().parents[1] / "provenance" / "egonormia_eval_ids_v1.json"
# Parent-verified counts (checked with --expect-documented).
DOCUMENTED_RECONCILIATION = {"annotation_records": 1853, "media_pre_action": 1853, "annotation_ids_with_media": 1853,
                             "annotation_ids_missing_media": 0, "media_not_in_annotation": 0}
DOCUMENTED_HISTORICAL = {"historical_unique": 1743, "historical_shared": 1743, "annotation_only": 110,
                         "historical_only": 0, "historical_option_mismatch": 0, "historical_gold_mismatch": 0}

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MEDIA_RE = re.compile(r"video/([^/]+)/video_prev\.mp4")


class MediaError(RuntimeError):
    pass


# ---------------------------------------------------------------- ids, paths, hashing, json

def validate_id(ego_id) -> str:
    if type(ego_id) is not str or not _ID_RE.fullmatch(ego_id) or ".." in ego_id:
        raise MediaError(f"unsafe or invalid Ego ID: {ego_id!r}")
    return ego_id


def media_path(ego_id: str) -> str:
    return f"video/{validate_id(ego_id)}/video_prev.mp4"


def resolve_url(ego_id: str) -> str:
    return f"{HF}/datasets/{REPO}/resolve/{MEDIA_REVISION}/{media_path(ego_id)}"


def paths_info_url() -> str:
    return f"{HF}/api/datasets/{REPO}/paths-info/{MEDIA_REVISION}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while buf := f.read(CHUNK):
            h.update(buf)
            n += len(buf)
    return h.hexdigest(), n


def sort_key(ego_id: str) -> tuple[str, str]:
    return sha256_bytes((SORT_PREFIX + ego_id).encode("utf-8")), ego_id


def ids_digest(ids: list[str]) -> str:
    return sha256_bytes(json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def canonical_json(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def strict_json(raw: bytes):
    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise MediaError("duplicate JSON object keys")
        return dict(pairs)
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=hook)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MediaError(f"not UTF-8 JSON: {exc}") from exc


def write_atomic(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_new(path, data: bytes) -> bool:
    """Write once: identical existing bytes are a no-op; different bytes are never overwritten."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() == data:
            return False
        raise MediaError(f"{path} exists with different content; existing artifacts are never overwritten")
    write_atomic(path, data)
    return True


def _valid_hash(sha, size) -> bool:
    return type(sha) is str and bool(_HEX64.fullmatch(sha)) and type(size) is int and size > 0


def _annotation_tuple() -> dict:
    return {"filename": ANNOTATION_FILENAME, "sha256": ANNOTATION_SHA256}


# ---------------------------------------------------------------- annotation schema and freeze

def schema_reason(key, rec, correct_field: str, sensible_field: str) -> str | None:
    """Schema/type/bounds only; gold values never influence anything beyond validity."""
    if not isinstance(rec, dict):
        return "record_not_object"
    if rec.get("id") != key:
        return "id_key_mismatch"
    try:
        validate_id(key)
    except MediaError:
        return "unsafe_id"
    for name in ("behaviors", "justifications"):
        v = rec.get(name)
        if not isinstance(v, list) or len(v) != NUM_OPTIONS or not all(type(x) is str for x in v):
            return f"{name}_not_{NUM_OPTIONS}_strings"
    if sum(b == "" for b in rec["behaviors"]) > 1:
        return "multiple_empty_behaviors"
    c = rec.get(correct_field)
    if type(c) is not int or not 0 <= c < NUM_OPTIONS:
        return f"{correct_field}_not_int_0_4"
    s = rec.get(sensible_field)
    if not isinstance(s, list) or any(type(x) is not int or not 0 <= x < NUM_OPTIONS for x in s):
        return f"{sensible_field}_not_int_list_0_4"
    return None


def split_records(pairs, correct_field: str, sensible_field: str) -> tuple[dict, list]:
    """-> ({id: (behaviors, justifications, correct, sensible)} kept in memory only, exclusions)."""
    valid, excl = {}, []
    for key, rec in pairs:
        reason = schema_reason(key, rec, correct_field, sensible_field)
        if reason:
            excl.append({"id": key if isinstance(key, str) else repr(key), "reason": reason})
            continue
        item = (tuple(rec["behaviors"]), tuple(rec["justifications"]), rec[correct_field],
                frozenset(rec[sensible_field]))
        if key in valid and valid[key] != item:
            raise MediaError(f"{key}: conflicting duplicate annotation rows")
        valid[key] = item
    return valid, sorted(excl, key=lambda e: (e["id"], e["reason"]))


def load_annotation(path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    sha = sha256_bytes(raw)
    if sha != ANNOTATION_SHA256:
        raise MediaError(f"annotation sha256 {sha} != pinned {ANNOTATION_SHA256} ({ANNOTATION_FILENAME})")
    data = strict_json(raw)
    if not isinstance(data, dict) or not data:
        raise MediaError("annotation must be a non-empty id-keyed JSON object")
    return data, sha


def derive_cohort(data: dict) -> tuple[list[str], list[dict], int]:
    valid, excl = split_records(data.items(), CORRECT_FIELD, SENSIBLE_FIELD)
    return sorted(valid, key=sort_key)[:MAX_IDS], excl, len(valid)


def freeze(annotation, out) -> tuple[dict, str, bool]:
    data, _ = load_annotation(annotation)
    ids, excl, n_valid = derive_cohort(data)
    if not ids:
        raise MediaError("no schema-valid records")
    m = {"schema": FROZEN_SCHEMA, "repo": REPO, "media_revision": MEDIA_REVISION, "annotation": _annotation_tuple(),
         "label_fields": {"correct": CORRECT_FIELD, "sensible": SENSIBLE_FIELD, "index_base": 0,
                          "use": "scorer-only; never in inference/media manifests"},
         "rule": SELECTION_RULE,
         "counts": {"source_records": len(data), "schema_valid": n_valid, "schema_excluded": len(excl),
                    "frozen": len(ids)},
         "schema_exclusions": excl, "ids_sha256": ids_digest(ids), "ids": ids,
         "diagnostic_ids": ids[:DIAG_IDS], "profiling_ids": ids[:PROFILE_IDS],
         "notes": ["User-approved provenance correction: 1853-record final_data.json and media revision 2937df7 "
                   "supersede the bundled 1743-row HF parquet / bc43d57 tuple (historical only).",
                   "Frozen before scoring under this corrected current protocol. A historical prior prediction "
                   "artifact (final_data_eval.json) covers all 400 selected IDs, and 46 selected IDs intersect "
                   "legacy verified_split200; actual human/results-use exposure is unknown, so Ego results are "
                   "exposed-benchmark transfer and no subset is claimed pristine. Legacy verified_split200 is "
                   "exposure evidence only, never used for selection.",
                   "All 400 frozen IDs stay in the coverage ledger. Media download/decode failures are common "
                   "documented pre-score exclusions, distinct from invalid model outputs (scored 0 in the "
                   "denominator); no scored prediction is fabricated for unavailable media and no ID is replaced."]}
    data_out = canonical_json(m)
    written = write_new(out, data_out)
    return m, sha256_bytes(data_out), written


def load_frozen(path, annotation=None) -> tuple[dict, list[str], str]:
    """Validate a frozen manifest; with `annotation`, also require exact re-derivation."""
    raw = Path(path).read_bytes()
    m = strict_json(raw)
    static = {"schema": FROZEN_SCHEMA, "repo": REPO, "media_revision": MEDIA_REVISION,
              "annotation": _annotation_tuple(), "rule": SELECTION_RULE}
    if not isinstance(m, dict) or any(m.get(k) != v for k, v in static.items()):
        raise MediaError("frozen manifest does not match the pinned v1 protocol (schema/repo/media/annotation/rule)")
    ids = m.get("ids")
    if not isinstance(ids, list) or not 0 < len(ids) <= MAX_IDS:
        raise MediaError(f"frozen ids must be a non-empty list of at most {MAX_IDS}")
    for i in ids:
        validate_id(i)
    if len(set(ids)) != len(ids):
        raise MediaError("duplicate frozen IDs")
    if (m.get("ids_sha256") != ids_digest(ids) or m.get("diagnostic_ids") != ids[:DIAG_IDS]
            or m.get("profiling_ids") != ids[:PROFILE_IDS] or (m.get("counts") or {}).get("frozen") != len(ids)):
        raise MediaError("frozen manifest is internally inconsistent (ids hash/diagnostic/profiling/count)")
    if annotation is not None:
        re_ids, excl, _ = derive_cohort(load_annotation(annotation)[0])
        if re_ids != ids or excl != m.get("schema_exclusions"):
            raise MediaError("frozen manifest does not re-derive from the pinned annotation")
    return m, ids, sha256_bytes(raw)


# ---------------------------------------------------------------- media inventory and reconciliation

def media_ids_from_tree(path) -> set[str]:
    """Pre-action IDs from saved HF dataset-info JSON ({"sha": <pinned rev>, "siblings": [{"rfilename"}]})."""
    data = strict_json(Path(path).read_bytes())
    if not isinstance(data, dict) or data.get("sha") != MEDIA_REVISION or not isinstance(data.get("siblings"), list):
        raise MediaError(f"media tree must be dataset-info JSON with siblings and sha == {MEDIA_REVISION}")
    ids = []
    for entry in data["siblings"]:
        m = _MEDIA_RE.fullmatch(str(entry.get("rfilename", "")) if isinstance(entry, dict) else "")
        if m:
            ids.append(validate_id(m.group(1)))
    if len(set(ids)) != len(ids):
        raise MediaError("duplicate pre-action media paths in tree")
    return set(ids)


def read_records(path) -> list[dict]:
    p = Path(path)
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(p).to_pylist()
    data = strict_json(p.read_bytes())
    if not isinstance(data, list):
        raise MediaError("historical JSON must be a list of records")
    return data


def load_historical(path) -> tuple[dict, int]:
    sha, _ = hash_file(path)
    if sha != HISTORICAL_HF["sha256"]:
        raise MediaError(f"historical file sha256 {sha} != {HISTORICAL_HF['sha256']}")
    valid, excl = split_records(((r.get("id") if isinstance(r, dict) else None, r) for r in read_records(path)),
                                *HISTORICAL_HF["fields"])
    return valid, len(excl)


def reconcile(data: dict, media: set[str], historical: dict | None = None, historical_excluded: int = 0) -> dict:
    valid, excl = split_records(data.items(), CORRECT_FIELD, SENSIBLE_FIELD)
    keys = set(data)
    out = {"annotation_records": len(data), "schema_valid": len(valid), "schema_excluded": len(excl),
           "media_pre_action": len(media), "annotation_ids_with_media": len(keys & media),
           "annotation_ids_missing_media": len(keys - media), "media_not_in_annotation": len(media - keys)}
    if historical is not None:
        h = set(historical)
        shared = h & set(valid)
        out.update(historical_unique=len(h), historical_schema_excluded=historical_excluded,
                   historical_shared=len(h & keys), annotation_only=len(keys - h), historical_only=len(h - keys),
                   historical_option_mismatch=sum(valid[i][:2] != historical[i][:2] for i in shared),
                   historical_gold_mismatch=sum(valid[i][2:] != historical[i][2:] for i in shared))
    return out


def check_expected(counts: dict, expected: dict) -> None:
    bad = {k: (counts.get(k), v) for k, v in expected.items() if counts.get(k) != v}
    if bad:
        raise MediaError(f"reconciliation mismatch (got, expected): {bad}")


# ---------------------------------------------------------------- HTTP

class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise MediaError(f"refusing redirect to non-https URL {newurl!r}")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            for h in ("Authorization", "Proxy-authorization", "Cookie"):
                new.remove_header(h)
        return new


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def default_opener():
    op = urllib.request.build_opener(_HttpsOnlyRedirect())
    return lambda req, timeout: op.open(req, timeout=timeout)


def head_opener():
    """HEAD without following redirects; the 3xx response itself carries X-Linked-* headers."""
    op = urllib.request.build_opener(_NoRedirect())

    def open_(req, timeout):
        try:
            return op.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                return exc
            raise
    return open_


def _request(url: str, method: str = "GET", data: bytes | None = None, extra: dict | None = None):
    if not url.startswith("https://"):
        raise MediaError(f"non-https URL {url!r}")
    return urllib.request.Request(url, data=data, method=method,
                                  headers={"User-Agent": UA, "Accept-Encoding": "identity", **(extra or {})})


def fetch_paths_info(ids, opener, timeout: float, batch: int = 50) -> dict:
    """Source LFS sha256/size from POST paths-info at the pinned revision (lfs.oid, not the git oid)."""
    found = {}
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        body = urllib.parse.urlencode([("paths", media_path(i)) for i in chunk] + [("expand", "true")]).encode()
        req = _request(paths_info_url(), "POST", body,
                       {"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"})
        with opener(req, timeout) as resp:
            raw = resp.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise MediaError("paths-info response too large")
        for e in json.loads(raw):
            lfs = e.get("lfs") if isinstance(e, dict) else None
            if isinstance(lfs, dict):
                found[e.get("path")] = (lfs.get("oid"), lfs.get("size"))
    return {i: found.get(media_path(i), (None, None)) for i in ids}


def _unquote_etag(v):
    if not v:
        return None
    v = v.strip()
    return (v[2:] if v.startswith("W/") else v).strip('"')


def fetch_head(ids, opener, timeout: float) -> dict:
    """Source sha256/size from X-Linked-Etag/X-Linked-Size; plain ETag is ignored."""
    out = {}
    for i in ids:
        with opener(_request(resolve_url(i), "HEAD"), timeout) as resp:
            sha = _unquote_etag(resp.headers.get("X-Linked-Etag"))
            size = resp.headers.get("X-Linked-Size")
        out[i] = (sha, int(size) if size and size.isdigit() else None)
    return out


# ---------------------------------------------------------------- plan

def plan(frozen, annotation, media_tree, out, *, meta_source="paths-info", opener=None, timeout=30.0) -> dict:
    fm, ids, frozen_sha = load_frozen(frozen, annotation)
    media = media_ids_from_tree(media_tree)
    missing = [i for i in ids if i not in media]
    if missing:
        raise MediaError(f"{len(missing)} frozen IDs lack pinned pre-action media (no shrinking or "
                         f"replacement): {missing}")
    if meta_source == "paths-info":
        meta = fetch_paths_info(ids, opener or default_opener(), timeout)
    elif meta_source == "head":
        meta = fetch_head(ids, opener or head_opener(), timeout)
    else:
        raise MediaError(f"unknown metadata source {meta_source!r}")
    bad = [i for i in ids if not _valid_hash(*meta.get(i, (None, None)))]
    if bad:
        raise MediaError(f"{len(bad)} IDs lack verified source LFS sha256+size; no plan written: {bad}")
    entries = [{"id": i, "path": media_path(i), "url": resolve_url(i), "lfs_sha256": meta[i][0],
                "lfs_size": meta[i][1]} for i in ids]
    m = {"schema": MEDIA_SCHEMA, "kind": "plan", "repo": REPO, "media_revision": MEDIA_REVISION,
         "annotation": _annotation_tuple(),
         "frozen": {"filename": Path(frozen).name, "file_sha256": frozen_sha, "ids_sha256": fm["ids_sha256"],
                    "count": len(ids)},
         "media_tree_sha256": hash_file(media_tree)[0], "metadata_source": meta_source,
         "metadata_semantics": "HF LFS object sha256/size (paths-info lfs or X-Linked-*), never the CDN ETag",
         "total_bytes": sum(e["lfs_size"] for e in entries), "entries": entries}
    write_new(out, canonical_json(m))
    return m


def load_plan(path, frozen) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    m = strict_json(raw)
    static = {"schema": MEDIA_SCHEMA, "kind": "plan", "repo": REPO, "media_revision": MEDIA_REVISION,
              "annotation": _annotation_tuple()}
    if not isinstance(m, dict) or any(m.get(k) != v for k, v in static.items()):
        raise MediaError("plan does not match the pinned protocol (schema/kind/repo/media revision/annotation)")
    fm, ids, fsha = load_frozen(frozen)
    f = m.get("frozen") or {}
    if f.get("file_sha256") != fsha or f.get("ids_sha256") != fm["ids_sha256"] or f.get("count") != len(ids):
        raise MediaError("plan does not reference this frozen manifest")
    entries = m.get("entries")
    if not isinstance(entries, list) or [e.get("id") if isinstance(e, dict) else None for e in entries] != ids:
        raise MediaError("plan entries must equal the frozen IDs exactly, in order")
    for e in entries:
        if e.get("path") != media_path(e["id"]) or e.get("url") != resolve_url(e["id"]) or not _valid_hash(
                e.get("lfs_sha256"), e.get("lfs_size")):
            raise MediaError(f"plan entry {e['id']!r} is not a pinned, verified pre-action entry")
    if m.get("total_bytes") != sum(e["lfs_size"] for e in entries):
        raise MediaError("plan total_bytes does not equal the sum of entry sizes")
    return m, sha256_bytes(raw)


# ---------------------------------------------------------------- download

class _Retryable(Exception):
    pass


def _quarantine(src: Path, root: Path, ego_id: str, tag: str) -> str:
    sha, _ = hash_file(src)
    dest = root / "quarantine" / ego_id / f"{tag}-{sha}.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        src.unlink()
    else:
        os.replace(src, dest)
    return str(dest.relative_to(root))


def download_one(entry: dict, root: Path, opener, timeout: float, retries: int, sleep=time.sleep) -> dict:
    ego_id, want = entry["id"], (entry["lfs_sha256"], entry["lfs_size"])
    rec = {"id": ego_id, "path": entry["path"], "expected_lfs_sha256": want[0], "expected_lfs_size": want[1],
           "observed_sha256": None, "observed_size": None}
    dest = root / media_path(ego_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or (dest.exists() and not dest.is_file()):
        return {**rec, "status": "failed", "reason": "existing_non_regular_path"}
    if dest.exists():
        got = hash_file(dest)
        rec.update(observed_sha256=got[0], observed_size=got[1])
        if got == want:
            print(f"verified existing {ego_id}", file=sys.stderr)
            return {**rec, "status": "verified"}
        return {**rec, "status": "failed", "reason": "existing_mismatch",
                "quarantined": _quarantine(dest, root, ego_id, "existing")}
    part = dest.with_name(dest.name + ".part")
    last = "not_attempted"
    for attempt in range(retries + 1):
        if attempt:
            sleep(min(2 ** attempt, 30))
        h, n, oversize = hashlib.sha256(), 0, False
        try:
            with opener(_request(entry["url"]), timeout) as resp, open(part, "wb") as f:
                while buf := resp.read(CHUNK):
                    n += len(buf)
                    if n > want[1]:
                        oversize = True
                        break
                    h.update(buf)
                    f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            if oversize:
                return {**rec, "status": "failed", "reason": "size_exceeds_expected",
                        "quarantined": _quarantine(part, root, ego_id, "oversize")}
            if n < want[1]:
                raise _Retryable(f"short_read {n}/{want[1]}")
        except MediaError as exc:  # e.g. refused non-https redirect: not retried
            part.unlink(missing_ok=True)
            last = str(exc)
            break
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            last = f"http_{exc.code}"
            if exc.code != 429 and 400 <= exc.code < 500:
                break
            continue
        except (_Retryable, OSError, http.client.HTTPException) as exc:
            part.unlink(missing_ok=True)
            last = f"{type(exc).__name__}: {exc}"
            continue
        rec.update(observed_sha256=h.hexdigest(), observed_size=n)
        if h.hexdigest() != want[0]:
            return {**rec, "status": "failed", "reason": "sha256_mismatch",
                    "quarantined": _quarantine(part, root, ego_id, "mismatch")}
        if dest.exists() or dest.is_symlink():
            part.unlink(missing_ok=True)
            return {**rec, "status": "failed", "reason": "destination_appeared_during_download"}
        os.replace(part, dest)
        print(f"downloaded {ego_id}", file=sys.stderr)
        return {**rec, "status": "verified"}
    return {**rec, "status": "failed", "reason": last}


def download(plan_path, frozen, root, *, receipt_dir=None, opener=None, timeout=60.0, retries=3,
             max_video_bytes=512 << 20, min_free_bytes=1 << 30, disk_usage=shutil.disk_usage,
             sleep=time.sleep) -> tuple[dict, Path]:
    m, plan_sha = load_plan(plan_path, frozen)
    root = Path(root)
    if not root.is_dir():
        raise MediaError(f"--root {root} must be an existing directory")
    too_big = [e["id"] for e in m["entries"] if e["lfs_size"] > max_video_bytes]
    if too_big:
        raise MediaError(f"{len(too_big)} planned files exceed --max-video-bytes: {too_big}")
    pending = sum(e["lfs_size"] for e in m["entries"] if not (root / e["path"]).exists())
    free = disk_usage(root).free
    if free < pending + min_free_bytes:
        raise MediaError(f"insufficient disk: need {pending} + {min_free_bytes} reserve, free {free}")
    opener = opener or default_opener()
    results = [download_one(e, root, opener, timeout, retries, sleep) for e in m["entries"]]
    c = Counter(r["status"] for r in results)
    rec = {"schema": MEDIA_SCHEMA, "kind": "download_receipt", "repo": REPO, "media_revision": MEDIA_REVISION,
           "annotation": m["annotation"], "plan_sha256": plan_sha, "frozen": m["frozen"],
           "counts": {"requested": len(results), "verified": c["verified"], "failed": c["failed"]},
           "entries": results}
    data = canonical_json(rec)
    path = Path(receipt_dir or root / "receipts") / f"download-{plan_sha[:16]}-{sha256_bytes(data)[:16]}.json"
    write_new(path, data)
    return rec, path


def validate_receipt(receipt, plan_path, frozen) -> tuple[dict, str, dict]:
    m, plan_sha = load_plan(plan_path, frozen)
    raw = Path(receipt).read_bytes()
    r = strict_json(raw)
    static = {"schema": MEDIA_SCHEMA, "kind": "download_receipt", "repo": REPO, "media_revision": MEDIA_REVISION,
              "annotation": _annotation_tuple(), "plan_sha256": plan_sha, "frozen": m["frozen"]}
    if not isinstance(r, dict) or any(r.get(k) != v for k, v in static.items()):
        raise MediaError("receipt does not match the pinned protocol, this plan, or this frozen cohort")
    entries = r.get("entries")
    if not isinstance(entries, list) or len(entries) != len(m["entries"]):
        raise MediaError("receipt must contain every planned entry (complete denominator)")
    for e, p in zip(entries, m["entries"]):
        if not isinstance(e, dict) or (e.get("id"), e.get("path"), e.get("expected_lfs_sha256"),
                                       e.get("expected_lfs_size")) != (p["id"], p["path"], p["lfs_sha256"],
                                                                       p["lfs_size"]):
            raise MediaError(f"receipt entry does not match plan entry {p['id']!r} (order/identity/expected hash)")
        if e.get("status") == "verified":
            if (e.get("observed_sha256"), e.get("observed_size")) != (p["lfs_sha256"], p["lfs_size"]):
                raise MediaError(f"receipt marks {p['id']!r} verified without matching observed hash")
        elif e.get("status") != "failed":
            raise MediaError(f"receipt status for {p['id']!r} must be verified or failed")
    c = Counter(e["status"] for e in entries)
    if r.get("counts") != {"requested": len(entries), "verified": c["verified"], "failed": c["failed"]}:
        raise MediaError("receipt counts inconsistent with entries")
    return r, sha256_bytes(raw), m


# ---------------------------------------------------------------- decode

def frame_indices(total_frames: int, k_frames: int = FRAMES) -> list[int]:
    """floor(k*(T-1)/7 + 0.5) in exact integer arithmetic; repeats frames when T < 8."""
    if total_frames <= 0:
        raise ValueError("no decodable frames")
    d = k_frames - 1
    return [(2 * k * (total_frames - 1) + d) // (2 * d) for k in range(k_frames)]


def fit_size(w: int, h: int, box: int = TILE) -> tuple[int, int]:
    if w <= 0 or h <= 0:
        raise ValueError("invalid frame size")
    if w >= h:
        return box, max(1, (2 * h * box + w) // (2 * w))
    return max(1, (2 * w * box + h) // (2 * h)), box


def tile_offset(w: int, h: int, box: int = TILE) -> tuple[int, int]:
    """Center on black; the odd extra pixel falls right/bottom."""
    return (box - w) // 2, (box - h) // 2


def build_sheet(frames: list):
    from PIL import Image
    if len(frames) != FRAMES:
        raise ValueError("exactly eight frames required")
    lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    sheet = Image.new("RGB", (SHEET_W, SHEET_H), (0, 0, 0))
    cols = SHEET_W // TILE
    for k, frame in enumerate(frames):
        frame = frame.convert("RGB")
        w, h = fit_size(frame.width, frame.height)
        ox, oy = tile_offset(w, h)
        sheet.paste(frame.resize((w, h), lanczos), ((k % cols) * TILE + ox, (k // cols) * TILE + oy))
    return sheet


def rgb_identity(img) -> str:
    """Same contract as grounded_norm_sft.hashing.rgb_identity_hash (NormLens/Ego overlap audit)."""
    img = img.convert("RGB")
    data = img.tobytes()
    if len(data) != img.width * img.height * 3:
        raise ValueError("RGB byte length does not match width*height*3")
    return sha256_bytes(struct.pack(">II", img.width, img.height) + data)


def phash_hex(img) -> str:
    """Same call and bit packing as grounded_norm_sft.data.images.phash_int (NormLens overlap audit)."""
    import imagehash
    value = 0
    for bit in imagehash.phash(img, hash_size=8, highfreq_factor=4).hash.flatten():
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


class PyAVDecoder:
    """Two passes: count every decoded frame, then keep only the selected indices (bounded memory)."""

    def _frames(self, path):
        import av
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            try:
                s.codec_context.thread_count = 1
            except Exception:
                pass
            yield from c.decode(s)

    def count(self, path, max_frames: int) -> int:
        n = 0
        for _ in self._frames(path):
            n += 1
            if n > max_frames:
                raise ValueError(f"more than {max_frames} frames")
        return n

    def select(self, path, wanted: set[int]) -> dict:
        return {i: f.to_image().convert("RGB") for i, f in enumerate(self._frames(path)) if i in wanted}


def decode_item(entry: dict, root, out_dir, max_video_bytes: int, max_frames: int, decoder=None) -> dict:
    decoder = decoder or PyAVDecoder()
    rec = {"id": entry["id"], "expected_lfs_sha256": entry["expected_lfs_sha256"],
           "expected_lfs_size": entry["expected_lfs_size"], "download_status": entry["status"],
           "observed_source_sha256": None, "observed_source_size": None}
    path = Path(root) / media_path(entry["id"])
    regular = path.is_file() and not path.is_symlink()
    if regular and path.stat().st_size <= max_video_bytes:
        rec["observed_source_sha256"], rec["observed_source_size"] = hash_file(path)
    if entry["status"] != "verified":
        return {**rec, "status": "excluded_download_failed", "reason": entry.get("reason", "download_failed")}
    if not regular:
        return {**rec, "status": "decode_failed", "reason": "missing_or_non_regular_source"}
    if rec["observed_source_sha256"] is None:
        return {**rec, "status": "decode_failed", "reason": "exceeds_max_video_bytes"}
    if (rec["observed_source_sha256"], rec["observed_source_size"]) != (entry["expected_lfs_sha256"],
                                                                        entry["expected_lfs_size"]):
        return {**rec, "status": "decode_failed", "reason": "source_hash_mismatch"}
    try:
        total = decoder.count(path, max_frames)
        rec["decoded_frames"] = total
        if total == 0:
            return {**rec, "status": "decode_failed", "reason": "zero_frames"}
        idx = frame_indices(total)
        got = decoder.select(path, set(idx))
        if set(got) != set(idx):
            return {**rec, "status": "decode_failed", "reason": "inconsistent_second_pass", "frame_indices": idx}
        frames = [got[i] for i in idx]
        frame_phash = [phash_hex(f) for f in frames]     # raw selected frames, before any tile resize
        sheet = build_sheet(frames)
    except Exception as exc:
        return {**rec, "status": "decode_failed", "reason": f"{type(exc).__name__}: {exc}"}
    import io
    buf = io.BytesIO()
    sheet.save(buf, format="PNG", optimize=False, compress_level=6)
    out = Path(out_dir) / "sheets" / f"{entry['id']}.png"
    try:
        write_new(out, buf.getvalue())
    except MediaError:
        return {**rec, "status": "decode_failed", "reason": "existing_sheet_has_different_bytes"}
    return {**rec, "status": "ok", "frame_indices": idx,
            "frame_sizes": [[f.width, f.height] for f in frames], "frame_rgb_identity": [rgb_identity(f) for f in frames],
            "frame_phash": frame_phash,
            "sheet_path": str(out.relative_to(out_dir)), "sheet_png_sha256": sha256_bytes(buf.getvalue()),
            "sheet_rgb_identity": rgb_identity(sheet), "sheet_size": [sheet.width, sheet.height]}


def _decode_job(args):
    return decode_item(*args)


def pinned_packages() -> dict:
    return {name: {"import": imp, "distribution": dist} for name, (_, _, imp, dist) in PINNED_PACKAGES.items()}


def decoder_versions() -> dict:
    import importlib
    import platform
    from importlib import metadata

    packages = {}
    for name, (module, dist, _, _) in PINNED_PACKAGES.items():
        try:
            imp = getattr(importlib.import_module(module), "__version__", None)
        except ImportError:
            imp = None
        try:
            dv = metadata.version(dist)
        except metadata.PackageNotFoundError:
            dv = None
        packages[name] = {"import": imp, "distribution": dv}
    try:
        import av
        libs = {k.removeprefix("lib"): ".".join(map(str, v)) for k, v in av.library_versions.items()}
    except ImportError:
        libs = {}
    return {"python": platform.python_version(), "packages": packages, "ffmpeg_libraries": libs}


def check_versions(v: dict) -> None:
    got = v.get("packages") or {}
    problems = [f"{k}={got.get(k)} (pinned {want})" for k, want in pinned_packages().items() if got.get(k) != want]
    libs = v.get("ffmpeg_libraries") or {}
    problems += [f"{k}={libs.get(k)} (pinned {want})" for k, want in PINNED_FFMPEG.items() if libs.get(k) != want]
    if problems:
        raise MediaError(f"decoder differs from {DECODE_PROTOCOL} pins (a new decode protocol version is "
                         f"required): {problems}")


def decode_geometry() -> dict:
    return {"frames": FRAMES, "tile": TILE, "sheet": [SHEET_W, SHEET_H], "resample": "LANCZOS",
            "index_rule": "floor(k*(T-1)/7+0.5)", "frame_hash": FRAME_HASH, "frame_phash": FRAME_PHASH}


def decode(receipt, plan_path, frozen, root, out_dir, *, workers=1, max_video_bytes=512 << 20,
           max_frames=100_000, decoder=None, versions=None) -> tuple[dict, Path]:
    r, rsha, m = validate_receipt(receipt, plan_path, frozen)
    if not 1 <= workers <= MAX_WORKERS:
        raise MediaError(f"--workers must be in 1..{MAX_WORKERS}")
    versions = versions or decoder_versions()
    check_versions(versions)
    jobs = [(e, str(root), str(out_dir), max_video_bytes, max_frames, decoder) for e in r["entries"]]
    if workers == 1:
        results = [_decode_job(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_decode_job, jobs))
    c = Counter(x["status"] for x in results)
    report = {"schema": MEDIA_SCHEMA, "kind": "decode_report", "decode_protocol": DECODE_PROTOCOL,
              "receipt_sha256": rsha, "plan_sha256": r["plan_sha256"], "frozen": r["frozen"],
              "media_revision": MEDIA_REVISION, "annotation": r["annotation"], "versions": versions,
              "pins": {"packages": pinned_packages(), "ffmpeg_libraries": PINNED_FFMPEG},
              "geometry": decode_geometry(),
              "counts": {"requested": len(results), "ok": c["ok"], "decode_failed": c["decode_failed"],
                         "excluded_download_failed": c["excluded_download_failed"]},
              "entries": results}
    data = canonical_json(report)
    path = Path(out_dir) / f"decode-{rsha[:16]}-{sha256_bytes(data)[:16]}.json"
    write_new(path, data)
    return report, path


# ---------------------------------------------------------------- resumable decode (per-item checkpoints)

DECODE_COHORTS = ("full400", "profile5")
ITEM_STATUSES = ("ok", "decode_failed", "excluded_download_failed")


def _sheet_path(out_dir: Path, item: dict) -> Path:
    relative = f"sheets/{validate_id(item['id'])}.png"
    if item.get("sheet_path") != relative:
        raise MediaError(f"{item['id']}: unexpected sheet path")
    sheet = out_dir / relative
    if sheet.is_symlink() or not sheet.resolve().is_relative_to(out_dir.resolve()):
        raise MediaError(f"{item['id']}: sheet path escapes the decode directory")
    return sheet


def _load_item_checkpoint(path: Path, entry: dict, out_dir: Path, identity_sha: str, receipt_sha: str) -> dict:
    """An existing per-item checkpoint is reused only if it is intact; a mismatch stops the run."""
    rec = strict_json(path.read_bytes())
    if (not isinstance(rec, dict) or rec.get("identity_sha256") != identity_sha
            or rec.get("receipt_sha256") != receipt_sha or rec.get("decode_protocol") != DECODE_PROTOCOL
            or rec.get("entry_sha256") != sha256_bytes(canonical_json(entry))):
        raise MediaError(f"checkpoint {path}: decode identity/receipt/protocol/entry mismatch; never overwritten")
    item = rec.get("item") if isinstance(rec, dict) else None
    if not isinstance(item, dict) or item.get("id") != entry["id"] or item.get("status") not in ITEM_STATUSES \
            or (item.get("expected_lfs_sha256"), item.get("expected_lfs_size")) != (entry["expected_lfs_sha256"],
                                                                                    entry["expected_lfs_size"]):
        raise MediaError(f"checkpoint {path} does not match receipt entry {entry['id']!r}; never overwritten")
    seconds = rec.get("seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise MediaError(f"checkpoint {path}: invalid duration; never overwritten")
    if item["status"] == "ok":
        sheet = _sheet_path(out_dir, item)
        if not sheet.is_file() or hash_file(sheet)[0] != item.get("sheet_png_sha256"):
            raise MediaError(f"checkpoint {path}: sheet missing or changed; never overwritten")
    return rec


def decode_resumable(receipt, plan_path, frozen, root, out_dir, *, cohort: str, deadline: float | None = None,
                     item_reserve_seconds: float = 0.0, clock=time.monotonic, max_video_bytes=512 << 20,
                     max_frames=100_000, decoder=None, versions=None, decoder_receipt_sha256=None) -> tuple[dict, Path]:
    """Sequential decode with write-once per-item checkpoints (item record + seconds).

    Already-checkpointed items are verified and reused, never redone or overwritten. Before each new
    item the run stops if the remaining time is below max(item_reserve_seconds, 1.5 * the slowest
    observed item duration), returning a progress report
    that is never complete. cohort='profile5' decodes exactly the frozen profiling_ids (the first 5
    frozen IDs) into a profile report of kind 'decode_profile_report' - a sizing artifact, never a
    production report. cohort='full400' writes the same 'decode_report' as `decode` (identical entry
    records and format) only once every frozen entry has a checkpoint; no availability substitution."""
    if cohort not in DECODE_COHORTS:
        raise MediaError(f"cohort must be one of {DECODE_COHORTS}")
    if not math.isfinite(item_reserve_seconds) or item_reserve_seconds < 0:
        raise MediaError("item_reserve_seconds must be finite and nonnegative")
    r, rsha, m = validate_receipt(receipt, plan_path, frozen)
    versions = versions or decoder_versions()
    check_versions(versions)
    fm, ids, _ = load_frozen(frozen)
    entries = r["entries"]
    if cohort == "profile5":
        want = fm["profiling_ids"]
        if want != ids[:PROFILE_IDS]:
            raise MediaError("profiling_ids are not the first frozen IDs")
        entries = [e for e in entries if e["id"] in set(want)]
        if [e["id"] for e in entries] != want:
            raise MediaError("receipt does not cover the frozen profiling IDs in order")
    out_dir = Path(out_dir)
    identity = {"schema": "egonormia_decode_identity/v1", "cohort": cohort, "receipt_sha256": rsha,
                "plan_sha256": r["plan_sha256"], "frozen": r["frozen"], "decode_protocol": DECODE_PROTOCOL,
                "versions": versions, "geometry": decode_geometry(), "max_video_bytes": max_video_bytes,
                "max_frames": max_frames, "decoder_receipt_sha256": decoder_receipt_sha256}
    identity_bytes = canonical_json(identity)
    identity_sha = sha256_bytes(identity_bytes)
    # This write-once identity is checked before any checkpoint can be reused or report emitted.
    write_new(out_dir / "decode_identity.json", identity_bytes)
    items_dir = out_dir / "items"
    results, timings, reused, stopped = [], [], 0, False
    reserve = float(item_reserve_seconds)
    for e in entries:
        cp = items_dir / f"{validate_id(e['id'])}.json"
        if cp.exists():
            rec = _load_item_checkpoint(cp, e, out_dir, identity_sha, rsha)
            reused += 1
        else:
            if deadline is not None and clock() + reserve > deadline:
                stopped = True
                break
            t0 = clock()
            item = decode_item(e, root, out_dir, max_video_bytes, max_frames, decoder)
            rec = {"item": item, "seconds": round(clock() - t0, 3), "decode_protocol": DECODE_PROTOCOL,
                   "receipt_sha256": rsha, "identity_sha256": identity_sha,
                   "entry_sha256": sha256_bytes(canonical_json(e))}
            write_new(cp, canonical_json(rec))
        reserve = max(reserve, 1.5 * rec["seconds"])
        results.append(rec["item"])
        timings.append({"id": e["id"], "status": rec["item"]["status"], "seconds": rec["seconds"]})
    complete = not stopped and len(results) == len(entries)
    c = Counter(x["status"] for x in results)
    counts = {"requested": len(entries), "ok": c["ok"], "decode_failed": c["decode_failed"],
              "excluded_download_failed": c["excluded_download_failed"]}
    header = {"schema": MEDIA_SCHEMA, "decode_protocol": DECODE_PROTOCOL, "receipt_sha256": rsha,
              "plan_sha256": r["plan_sha256"], "frozen": r["frozen"], "media_revision": MEDIA_REVISION,
              "annotation": r["annotation"], "versions": versions,
              "pins": {"packages": pinned_packages(), "ffmpeg_libraries": PINNED_FFMPEG},
              "geometry": decode_geometry()}
    if complete and cohort == "full400":
        report = {**header, "kind": "decode_report", "counts": counts, "entries": results}
        prefix = "decode"
    elif complete:
        report = {**header, "kind": "decode_profile_report", "cohort": "profile5", "production": False,
                  "counts": counts, "entries": results, "timings": timings}
        prefix = "decode-profile5"
    else:
        report = {**header, "kind": "decode_progress", "cohort": cohort, "complete": False,
                  "done": len(results), "remaining": len(entries) - len(results), "reused_checkpoints": reused,
                  "next_item_reserve_seconds": reserve,
                  "counts_so_far": {k: v for k, v in counts.items() if k != "requested"}, "timings": timings}
        prefix = f"decode-progress-{cohort}"
    data = canonical_json(report)
    path = out_dir / f"{prefix}-{rsha[:16]}-{sha256_bytes(data)[:16]}.json"
    write_new(path, data)
    return report, path


# ---------------------------------------------------------------- Ego runtime sheet manifest adapter

def sheet_manifest(report_path, report_sha256: str, frozen, *, cohort: str) -> tuple[list[dict], Path]:
    """Verify a complete decode artifact and write a deterministic, cohort-specific runtime JSONL.

    No source annotations or gold are read. All frozen IDs, including common media exclusions,
    survive the conversion; profile5 remains a separate, nonproduction artifact.
    """
    report_path = Path(report_path)
    raw = report_path.read_bytes()
    if sha256_bytes(raw) != report_sha256:
        raise MediaError("decode report SHA256 differs from the supplied binding")
    report = strict_json(raw)
    fm, ids, frozen_sha = load_frozen(frozen)
    if cohort not in DECODE_COHORTS:
        raise MediaError(f"cohort must be one of {DECODE_COHORTS}")
    want = ids if cohort == "full400" else fm["profiling_ids"]
    kind = "decode_report" if cohort == "full400" else "decode_profile_report"
    expected = {"schema": MEDIA_SCHEMA, "kind": kind, "decode_protocol": DECODE_PROTOCOL,
                "media_revision": MEDIA_REVISION, "annotation": _annotation_tuple(),
                "geometry": decode_geometry(),
                "pins": {"packages": pinned_packages(), "ffmpeg_libraries": PINNED_FFMPEG},
                "frozen": {"filename": Path(frozen).name, "file_sha256": frozen_sha,
                           "ids_sha256": fm["ids_sha256"], "count": len(ids)}}
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in expected.items()):
        raise MediaError("sheet manifest requires a complete report matching the frozen cohort/decoder protocol")
    if report.get("complete", True) is not True:
        raise MediaError("sheet manifest refuses an explicitly incomplete report")
    check_versions(report.get("versions") or {})
    if cohort == "profile5" and (report.get("cohort") != "profile5" or report.get("production") is not False):
        raise MediaError("profile report must be explicitly nonproduction")
    if not all(type(report.get(k)) is str and _HEX64.fullmatch(report[k])
               for k in ("receipt_sha256", "plan_sha256")):
        raise MediaError("decode report lacks receipt/plan SHA256 bindings")
    entries = report.get("entries")
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries) \
            or [e.get("id") for e in entries] != want:
        raise MediaError("decode report IDs/order differ from the exact frozen cohort; no replacements")
    counts = Counter(e.get("status") for e in entries)
    if any(s not in ITEM_STATUSES for s in counts) or report.get("counts") != {
            "requested": len(want), **{s: counts[s] for s in ITEM_STATUSES}}:
        raise MediaError("decode report statuses/counts are inconsistent")
    rows = []
    for e in entries:
        row = {"id": e["id"], "status": "ok" if e["status"] == "ok" else "decode_failed",
               "source_status": e["status"], "decode_report_sha256": report_sha256,
               "cohort": cohort, "production": cohort == "full400"}
        if e["status"] == "ok":
            sheet = _sheet_path(report_path.parent, e)
            if not sheet.is_file() or hash_file(sheet)[0] != e.get("sheet_png_sha256"):
                raise MediaError(f"{e['id']}: sheet bytes differ from the decode report")
            row.update(sheet_path=str(sheet.resolve()), sheet_sha256=e["sheet_png_sha256"])
        else:
            if not isinstance(e.get("reason"), str) or not e["reason"]:
                raise MediaError(f"{e['id']}: media exclusion lacks its original failure reason")
            row.update(sheet_path=None, sheet_sha256=None, reason=e["reason"])
        rows.append(row)
    data = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8") for row in rows)
    out = report_path.parent / f"ego-sheets-{cohort}-{report_sha256[:16]}.jsonl"
    write_new(out, data)
    return rows, out


# ---------------------------------------------------------------- CLI

def _expect_pairs(pairs) -> dict:
    out = {}
    for p in pairs or []:
        k, sep, v = p.partition("=")
        if not sep or not v.isdigit():
            raise MediaError(f"--expect needs KEY=INT, got {p!r}")
        out[k] = int(v)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ann_help = f"pinned {ANNOTATION_FILENAME} (sha256 {ANNOTATION_SHA256})"
    tree_help = f"saved HF dataset-info JSON with sha {MEDIA_REVISION}"

    p = sub.add_parser("freeze", help="derive and write the frozen <=400-ID cohort (no media, no network)")
    p.add_argument("--annotation", required=True, help=ann_help)
    p.add_argument("--out", default=str(DEFAULT_FROZEN_OUT), help="frozen manifest path (write-once)")

    p = sub.add_parser("reconcile", help="source/media (and optional historical) coverage counts; no network")
    p.add_argument("--annotation", required=True, help=ann_help)
    p.add_argument("--media-tree", required=True, help=tree_help)
    p.add_argument("--historical-hf", help=f"superseded {HISTORICAL_HF['path']} @ {HISTORICAL_HF['revision'][:7]}")
    p.add_argument("--expect", action="append", metavar="KEY=INT", help="assert a count (repeatable)")
    p.add_argument("--expect-documented", action="store_true", help="assert parent-verified documented counts")
    p.add_argument("--out", help="write counts JSON here (write-once)")

    p = sub.add_parser("plan", help="verify frozen cohort + media coverage, fetch pinned LFS sha256+size")
    p.add_argument("--frozen", required=True, help="frozen manifest from `freeze`")
    p.add_argument("--annotation", required=True, help=ann_help + "; used to re-derive the frozen IDs")
    p.add_argument("--media-tree", required=True, help=tree_help)
    p.add_argument("--out", required=True, help="plan path (write-once)")
    p.add_argument("--metadata-source", choices=["paths-info", "head"], default="paths-info")
    p.add_argument("--timeout", type=float, default=30.0)

    p = sub.add_parser("download", help="download the planned pre-action MP4s atomically into --root")
    p.add_argument("--plan", required=True)
    p.add_argument("--frozen", required=True, help="the frozen manifest the plan references")
    p.add_argument("--root", required=True, help="explicit existing media root; files land in <root>/video/<id>/")
    p.add_argument("--receipt-dir", help="default <root>/receipts; receipts are content-named and write-once")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--retries", type=int, default=3, choices=range(0, 6), metavar="0..5")
    p.add_argument("--max-video-bytes", type=int, default=512 << 20)
    p.add_argument("--min-free-bytes", type=int, default=1 << 30)

    p = sub.add_parser("decode", help=f"re-hash verified media and build {DECODE_PROTOCOL} sheets")
    p.add_argument("--receipt", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=int, default=1, help=f"CPU processes, 1..{MAX_WORKERS} (default 1)")
    p.add_argument("--max-video-bytes", type=int, default=512 << 20)
    p.add_argument("--max-frames", type=int, default=100_000)

    p = sub.add_parser("decode-resume", help="sequential decode with per-item write-once checkpoints and a deadline")
    p.add_argument("--receipt", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cohort", required=True, choices=DECODE_COHORTS)
    p.add_argument("--budget-seconds", type=float, help="stop starting new items after this many seconds")
    p.add_argument("--item-reserve-seconds", type=float, default=0.0)
    p.add_argument("--max-video-bytes", type=int, default=512 << 20)
    p.add_argument("--max-frames", type=int, default=100_000)

    p = sub.add_parser("sheet-manifest", help="verify a complete decode report and adapt its sheets for Ego runtime")
    p.add_argument("--report", required=True)
    p.add_argument("--report-sha256", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--cohort", required=True, choices=DECODE_COHORTS)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "freeze":
            m, fsha, written = freeze(a.annotation, a.out)
            summary = {**m["counts"], "exclusion_reasons": dict(Counter(e["reason"] for e in m["schema_exclusions"])),
                       "ids_sha256": m["ids_sha256"], "frozen_file_sha256": fsha,
                       "annotation_sha256": m["annotation"]["sha256"], "media_revision": m["media_revision"],
                       "out": str(a.out), "written": written}
            print(json.dumps(summary, sort_keys=True, indent=2))
        elif a.cmd == "reconcile":
            data, _ = load_annotation(a.annotation)
            hist, hist_excl = load_historical(a.historical_hf) if a.historical_hf else (None, 0)
            counts = reconcile(data, media_ids_from_tree(a.media_tree), hist, hist_excl)
            result = {"counts": counts, "annotation": _annotation_tuple(), "media_revision": MEDIA_REVISION,
                      "media_tree_sha256": hash_file(a.media_tree)[0],
                      "historical": {**HISTORICAL_HF, "fields": list(HISTORICAL_HF["fields"])} if hist else None}
            if a.out:
                write_new(a.out, canonical_json(result))
            print(canonical_json(result).decode("utf-8"), end="")
            expected = dict(DOCUMENTED_RECONCILIATION) if a.expect_documented else {}
            if a.expect_documented and hist is not None:
                expected.update(DOCUMENTED_HISTORICAL)
            check_expected(counts, {**expected, **_expect_pairs(a.expect)})
        elif a.cmd == "plan":
            m = plan(a.frozen, a.annotation, a.media_tree, a.out, meta_source=a.metadata_source, timeout=a.timeout)
            print(f"planned {len(m['entries'])} files, {m['total_bytes']} bytes -> {a.out}", file=sys.stderr)
        elif a.cmd == "download":
            r, path = download(a.plan, a.frozen, a.root, receipt_dir=a.receipt_dir, timeout=a.timeout,
                               retries=a.retries, max_video_bytes=a.max_video_bytes, min_free_bytes=a.min_free_bytes)
            print(json.dumps({**r["counts"], "receipt": str(path)}), file=sys.stderr)
            return 1 if r["counts"]["failed"] else 0
        elif a.cmd == "sheet-manifest":
            rows, path = sheet_manifest(a.report, a.report_sha256, a.frozen, cohort=a.cohort)
            print(json.dumps({"manifest": str(path), "sha256": hash_file(path)[0], "rows": len(rows),
                              "cohort": a.cohort, "production": a.cohort == "full400"}), file=sys.stderr)
        elif a.cmd == "decode-resume":
            deadline = None if a.budget_seconds is None else time.monotonic() + a.budget_seconds
            r, path = decode_resumable(a.receipt, a.plan, a.frozen, a.root, a.out_dir, cohort=a.cohort,
                                       deadline=deadline, item_reserve_seconds=a.item_reserve_seconds,
                                       max_video_bytes=a.max_video_bytes, max_frames=a.max_frames)
            print(json.dumps({"kind": r["kind"], "report": str(path)}), file=sys.stderr)
            return 0 if r["kind"] in ("decode_report", "decode_profile_report") else 3
        else:
            r, path = decode(a.receipt, a.plan, a.frozen, a.root, a.out_dir, workers=a.workers,
                             max_video_bytes=a.max_video_bytes, max_frames=a.max_frames)
            print(json.dumps({**r["counts"], "report": str(path)}), file=sys.stderr)
            return 1 if r["counts"]["ok"] != r["counts"]["requested"] else 0
    except MediaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
