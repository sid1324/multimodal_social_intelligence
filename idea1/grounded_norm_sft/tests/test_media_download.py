"""Unit tests for scripts/egonormia_media.py. All HTTP is mocked; nothing is downloaded, no real media
is decoded, and no model/GPU work runs. Protocol constants are monkeypatched only to point at
synthetic annotation fixtures (the CLI offers no override)."""

import hashlib
import http.client
import importlib.util
import io
import json
import random
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "egonormia_media.py"
_spec = importlib.util.spec_from_file_location("egonormia_media", SCRIPT)
em = importlib.util.module_from_spec(_spec)
sys.modules["egonormia_media"] = em
_spec.loader.exec_module(em)

REV = em.MEDIA_REVISION
OLD_REV = "bc43d57b09af2ee694cb99a555e101ef197cfa83"
LABEL_TEXT = ("BEHAVIOR_TEXT", "JUST_TEXT", "DESC_TEXT", "TAXO_TEXT")
VERS = {"python": "3.11.6", "packages": em.pinned_packages(), "ffmpeg_libraries": dict(em.PINNED_FFMPEG)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


class FakeResp:
    def __init__(self, body=b"", headers=None):
        self._b = io.BytesIO(body)
        self.headers = http.client.HTTPMessage()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """url -> list of per-attempt outcomes (bytes body, FakeResp, or Exception)."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def __call__(self, req, timeout):
        self.calls.append((req.get_method(), req.full_url, timeout, dict(req.header_items()), req.data))
        out = self.script[req.full_url].pop(0)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, FakeResp) else FakeResp(out)


def rec(i, correct=0, sensible=(0, 1), cf="correct", sf="sensibles", beh=None):
    return {"id": i, "behaviors": beh or [f"BEHAVIOR_TEXT_{i}_{k}" for k in range(4)] + [""],
            "justifications": [f"JUST_TEXT_{k}" for k in range(4)] + [""], cf: correct, sf: list(sensible),
            "taxonomy": {"0": ["TAXO_TEXT"]}, "desc": "DESC_TEXT"}


def write_ann(tmp, monkeypatch, records: dict, raw: bytes | None = None):
    p = tmp / "final_data.json"
    p.write_bytes(raw if raw is not None else json.dumps(records).encode())
    monkeypatch.setattr(em, "ANNOTATION_SHA256", sha(p.read_bytes()))
    return p


def tree(ids, sha_=REV, extra=()):
    sib = [{"rfilename": f"video/{i}/video_prev.mp4"} for i in list(ids) + list(extra)]
    if ids:
        sib.append({"rfilename": f"video/{ids[0]}/video.mp4"})
    sib.append({"rfilename": "train-norm-updated.parquet"})
    return {"id": em.REPO, "sha": sha_, "siblings": sib}


def paths_info_body(ids, data):
    return json.dumps([{"type": "file", "path": em.media_path(i), "oid": "1" * 40, "size": 134,
                        "lfs": {"oid": sha(data[i]), "size": len(data[i]), "pointerSize": 134}}
                       for i in ids]).encode()


@pytest.fixture
def chain(tmp_path, monkeypatch):
    ids = [f"vid{n:02d}-ab_1-2" for n in range(6)]
    recs = {i: rec(i) for i in ids}
    recs["bad-x"] = rec("bad-x", correct=9)
    ann = write_ann(tmp_path, monkeypatch, recs)
    frozen = tmp_path / "frozen.json"
    order = em.freeze(ann, frozen)[0]["ids"]
    mt = tmp_path / "tree.json"
    mt.write_text(json.dumps(tree(ids)))
    data = {i: f"MP4-{i}".encode() for i in ids}
    plan = tmp_path / "plan.json"
    em.plan(frozen, ann, mt, plan, opener=FakeOpener({em.paths_info_url(): [paths_info_body(order, data)]}))
    return SimpleNamespace(ids=order, ann=ann, frozen=frozen, tree=mt, data=data, plan=plan, tmp=tmp_path)


def ok_script(c, **override):
    return {em.resolve_url(i): override.get(i, [c.data[i]]) for i in c.ids}


def run_dl(c, op, **kw):
    root = c.tmp / "root"
    root.mkdir(exist_ok=True)
    kw.setdefault("disk_usage", lambda _: SimpleNamespace(free=10 << 30))
    r, path = em.download(c.plan, c.frozen, root, opener=op, sleep=lambda s: None, timeout=7, retries=2, **kw)
    return r, path, root


def by_id(r):
    return {e["id"]: e for e in r["entries"]}


# ------------------------------------------------------------------ IDs and pinned paths

@pytest.mark.parametrize("bad", ["", ".", "..", "../x", "a/b", "a\\b", "a\x00b", "a\nb", " a", "-a", "a..b",
                                 "a b", 7, None, "x" * 200, "é"])
def test_unsafe_ids_rejected(bad):
    with pytest.raises(em.MediaError):
        em.validate_id(bad)


def test_pinned_paths_use_corrected_revision():
    i = "51364391-163c-484c-8de5-122abb5898de_1359-23"
    assert REV == "2937df7fa96d8515417e7b5122fbf8eaeeaeee86"
    assert em.ANNOTATION_SHA256 == "0f19bc41374bf13b359a55fb65b4ba3e5db5a217c31727bc9ff5b1fa6d32e225"
    assert em.resolve_url(i) == (f"https://huggingface.co/datasets/open-social-world/EgoNormia/resolve/{REV}/"
                                 f"video/{i}/video_prev.mp4")
    assert em.paths_info_url().endswith(f"/paths-info/{REV}")
    assert OLD_REV not in SCRIPT.read_text()


# ------------------------------------------------------------------ freeze

def _mixed_records(n_valid=450):
    recs = {f"v{n:04d}-x_{n}-1": rec(f"v{n:04d}-x_{n}-1", correct=n % 5, sensible=[] if n % 7 == 0 else [n % 5])
            for n in range(n_valid)}
    bad = {"keymismatch": rec("other"), "four": rec("four", beh=["a", "b", "c", "d"]),
           "boolc": rec("boolc", correct=True), "c5": rec("c5", correct=5), "sneg": rec("sneg", sensible=[-1]),
           "twoempty": rec("twoempty", beh=["a", "", "", "d", "e"]), "../evil": rec("../evil"), "notobj": 5}
    bad["sstr"] = {**rec("sstr"), "sensibles": "1"}
    return recs, bad


def test_freeze_schema_only_hash_order_first_400(tmp_path, monkeypatch):
    valid, bad = _mixed_records()
    ann = write_ann(tmp_path, monkeypatch, {**valid, **bad})
    m, fsha, written = em.freeze(ann, tmp_path / "f.json")
    assert written and fsha == sha((tmp_path / "f.json").read_bytes())
    expected = sorted(valid, key=lambda i: (sha(("ego_midterm20261021|" + i).encode()), i))[:400]
    assert m["ids"] == expected and m["ids_sha256"] == em.ids_digest(expected)
    assert m["diagnostic_ids"] == expected[:32] and m["profiling_ids"] == expected[:5]
    assert m["counts"] == {"source_records": 459, "schema_valid": 450, "schema_excluded": 9, "frozen": 400}
    reasons = {e["id"]: e["reason"] for e in m["schema_exclusions"]}
    assert reasons == {"keymismatch": "id_key_mismatch", "four": "behaviors_not_5_strings",
                       "boolc": "correct_not_int_0_4", "c5": "correct_not_int_0_4",
                       "sneg": "sensibles_not_int_list_0_4", "sstr": "sensibles_not_int_list_0_4",
                       "twoempty": "multiple_empty_behaviors", "../evil": "unsafe_id", "notobj": "record_not_object"}
    assert m["media_revision"] == REV and m["annotation"]["sha256"] == em.ANNOTATION_SHA256
    text = (tmp_path / "f.json").read_text()
    assert not any(t in text for t in LABEL_TEXT)


def test_freeze_matches_package_locked_subset(tmp_path, monkeypatch):
    pkg = pytest.importorskip("grounded_norm_sft.data.egonormia")
    const = pytest.importorskip("grounded_norm_sft.constants")
    assert const.EGO_SORT_PREFIX == em.SORT_PREFIX and const.EGO_MAX_ITEMS == em.MAX_IDS
    assert const.EGO_DIAG_COHORT == em.DIAG_IDS
    valid, _ = _mixed_records()
    m, _, _ = em.freeze(write_ann(tmp_path, monkeypatch, valid), tmp_path / "f.json")
    assert m["ids"] == pkg.locked_subset(list(valid))


def test_freeze_independent_of_record_order_and_gold_values(tmp_path, monkeypatch):
    valid, bad = _mixed_records(60)
    a = write_ann(tmp_path, monkeypatch, {**valid, **bad})
    out1 = em.freeze(a, tmp_path / "a.json")[0]
    items = list({**valid, **bad}.items())
    random.Random(3).shuffle(items)
    regolded = {k: ({**v, "correct": (v["correct"] + 1) % 5, "sensibles": [4]} if k in valid else v)
                for k, v in items}
    b = write_ann(tmp_path, monkeypatch, regolded)
    out2 = em.freeze(b, tmp_path / "b.json")[0]
    assert out1["ids"] == out2["ids"] and out1["schema_exclusions"] == out2["schema_exclusions"]


def test_freeze_requires_pinned_sha_and_rejects_duplicate_keys(tmp_path, monkeypatch):
    p = tmp_path / "final_data.json"
    p.write_text(json.dumps({"a1": rec("a1")}))
    with pytest.raises(em.MediaError, match="pinned"):
        em.freeze(p, tmp_path / "f.json")
    raw = b'{"a1": ' + json.dumps(rec("a1")).encode() + b', "a1": ' + json.dumps(rec("a1")).encode() + b"}"
    ann = write_ann(tmp_path, monkeypatch, {}, raw=raw)
    with pytest.raises(em.MediaError, match="duplicate JSON"):
        em.freeze(ann, tmp_path / "f.json")
    assert not (tmp_path / "f.json").exists()


def test_freeze_write_once(tmp_path, monkeypatch):
    ann = write_ann(tmp_path, monkeypatch, {"a1": rec("a1"), "b2": rec("b2")})
    out = tmp_path / "f.json"
    assert em.freeze(ann, out)[2] is True
    assert em.freeze(ann, out)[2] is False
    out.write_text(out.read_text().replace('"a1"', '"a1" ', 1))
    with pytest.raises(em.MediaError, match="never overwritten"):
        em.freeze(ann, out)


def test_freeze_cli_concise_no_labels(tmp_path, monkeypatch, capsys):
    valid, bad = _mixed_records(20)
    ann = write_ann(tmp_path, monkeypatch, {**valid, **bad})
    assert em.main(["freeze", "--annotation", str(ann), "--out", str(tmp_path / "f.json")]) == 0
    s = json.loads(capsys.readouterr().out)
    assert s["frozen"] == 20 and s["schema_excluded"] == 9 and s["media_revision"] == REV
    assert s["frozen_file_sha256"] == sha((tmp_path / "f.json").read_bytes()) and "ids" not in s
    assert not any(t in json.dumps(s) for t in LABEL_TEXT)


# ------------------------------------------------------------------ frozen manifest validation

def _rewrite(path, mutate, name):
    m = json.loads(Path(path).read_text())
    mutate(m)
    out = Path(path).with_name(name)
    out.write_text(json.dumps(m))
    return out


def _consistent(m, ids):
    m.update(ids=ids, ids_sha256=em.ids_digest(ids), diagnostic_ids=ids[:32], profiling_ids=ids[:5])
    m["counts"]["frozen"] = len(ids)


@pytest.mark.parametrize("mutate", [
    lambda m: m.update(media_revision=OLD_REV),
    lambda m: m["annotation"].update(sha256="0" * 64),
    lambda m: m.update(rule="something else"),
    lambda m: m.update(ids=m["ids"][::-1]),                               # ids hash mismatch
    lambda m: _consistent(m, []),
    lambda m: _consistent(m, [m["ids"][0], m["ids"][0]]),
    lambda m: _consistent(m, m["ids"][:-1] + ["../x"]),
    lambda m: m.update(profiling_ids=m["ids"][1:6]),
])
def test_frozen_tamper_rejected(chain, mutate):
    with pytest.raises(em.MediaError):
        em.load_frozen(_rewrite(chain.frozen, mutate, "t.json"))


def test_frozen_must_rederive_from_annotation(chain):
    swapped = _rewrite(chain.frozen, lambda m: _consistent(m, m["ids"][::-1]), "swap.json")
    em.load_frozen(swapped)                                           # internally consistent ...
    with pytest.raises(em.MediaError, match="re-derive"):
        em.load_frozen(swapped, chain.ann)                            # ... but not the locked order
    shrunk = _rewrite(chain.frozen, lambda m: _consistent(m, m["ids"][:-1]), "shrunk.json")
    with pytest.raises(em.MediaError, match="re-derive"):
        em.load_frozen(shrunk, chain.ann)


# ------------------------------------------------------------------ media tree and reconcile

def test_media_tree_pinned_and_exact_pre_action(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(tree(["a1", "b2"])))
    assert em.media_ids_from_tree(p) == {"a1", "b2"}
    p.write_text(json.dumps(tree(["a1"], sha_=OLD_REV)))
    with pytest.raises(em.MediaError):
        em.media_ids_from_tree(p)
    p.write_text(json.dumps({"sha": REV, "siblings": [{"rfilename": "video/../video_prev.mp4"}]}))
    with pytest.raises(em.MediaError):
        em.media_ids_from_tree(p)


def test_reconcile_counts_with_historical(tmp_path, monkeypatch):
    ids = [f"h{n}" for n in range(6)] + ["l0", "l1"]
    recs = {i: rec(i) for i in ids}
    recs["l1"]["correct"] = 9                                           # schema-invalid but still an annotation ID
    hist_rows = [rec(i, cf="correct_idx", sf="sensible_idx") for i in ids[:6]]
    hist_rows[0]["sensible_idx"] = [3]                                  # gold integrity mismatch
    hist_rows[1]["behaviors"] = list(hist_rows[1]["behaviors"])
    hist_rows[1]["behaviors"][0] = "changed"                            # option mismatch
    hp = tmp_path / "hist.json"
    hp.write_text(json.dumps(hist_rows))
    monkeypatch.setitem(em.HISTORICAL_HF, "sha256", sha(hp.read_bytes()))
    hist, hexcl = em.load_historical(hp)
    c = em.reconcile(recs, set(ids[:7]) | {"x1"}, hist, hexcl)
    assert c == {"annotation_records": 8, "schema_valid": 7, "schema_excluded": 1, "media_pre_action": 8,
                 "annotation_ids_with_media": 7, "annotation_ids_missing_media": 1, "media_not_in_annotation": 1,
                 "historical_unique": 6, "historical_schema_excluded": 0, "historical_shared": 6,
                 "annotation_only": 2, "historical_only": 0, "historical_option_mismatch": 1,
                 "historical_gold_mismatch": 1}
    assert set(em.DOCUMENTED_RECONCILIATION) | set(em.DOCUMENTED_HISTORICAL) <= set(c)
    with pytest.raises(em.MediaError):
        em.check_expected(c, em.DOCUMENTED_HISTORICAL)


def test_reconcile_cli(chain, capsys):
    args = ["reconcile", "--annotation", str(chain.ann), "--media-tree", str(chain.tree)]
    assert em.main(args + ["--expect", "annotation_ids_with_media=6", "--expect", "schema_excluded=1"]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["counts"]["annotation_ids_missing_media"] == 1   # 'bad-x' has no media
    assert not any(t in out for t in LABEL_TEXT)
    assert em.main(args + ["--expect-documented"]) == 2


# ------------------------------------------------------------------ plan / source metadata

def test_plan_lfs_order_post_and_no_gold(chain):
    m = json.loads(chain.plan.read_text())
    assert [e["id"] for e in m["entries"]] == chain.ids
    assert all(e["lfs_sha256"] == sha(chain.data[e["id"]]) and e["lfs_size"] == len(chain.data[e["id"]])
               for e in m["entries"])
    assert m["frozen"]["file_sha256"] == sha(chain.frozen.read_bytes()) and m["media_revision"] == REV
    assert m["total_bytes"] == sum(len(d) for d in chain.data.values())
    text = chain.plan.read_text()
    assert not any(t in text for t in LABEL_TEXT) and "sensibles" not in text and '"correct"' not in text
    op = FakeOpener({em.paths_info_url(): [paths_info_body(chain.ids, chain.data)]})
    em.plan(chain.frozen, chain.ann, chain.tree, chain.tmp / "p2.json", opener=op)
    method, url, _, headers, body = op.calls[0]
    assert method == "POST" and REV in url and not any(k.lower() == "authorization" for k in headers)
    sent = urllib.parse.parse_qs(body.decode())
    assert sent["paths"] == [em.media_path(i) for i in chain.ids] and sent["expand"] == ["true"]
    assert (chain.tmp / "p2.json").read_bytes() == chain.plan.read_bytes()


def test_plan_missing_media_fails_listing_ids_no_shrink(chain):
    chain.tree.write_text(json.dumps(tree(chain.ids[1:])))
    out = chain.tmp / "p3.json"
    with pytest.raises(em.MediaError) as exc:
        em.plan(chain.frozen, chain.ann, chain.tree, out, opener=FakeOpener({}))
    assert chain.ids[0] in str(exc.value) and "no shrinking" in str(exc.value)
    assert not out.exists()


def test_plan_old_revision_tree_rejected(chain):
    chain.tree.write_text(json.dumps(tree(chain.ids, sha_=OLD_REV)))
    with pytest.raises(em.MediaError):
        em.plan(chain.frozen, chain.ann, chain.tree, chain.tmp / "p4.json", opener=FakeOpener({}))


def test_plan_fails_when_any_lfs_missing(chain):
    body = json.loads(paths_info_body(chain.ids, chain.data))
    body[2].pop("lfs")                                               # git oid alone is not a source hash
    out = chain.tmp / "p5.json"
    with pytest.raises(em.MediaError, match="no plan written"):
        em.plan(chain.frozen, chain.ann, chain.tree, out,
                opener=FakeOpener({em.paths_info_url(): [json.dumps(body).encode()]}))
    assert not out.exists()


def test_head_uses_x_linked_not_cdn_etag():
    i, src = "a1", "a" * 64
    op = FakeOpener({em.resolve_url(i): [FakeResp(headers={"ETag": '"cdn-differs"', "X-Linked-Etag": f'"{src}"',
                                                           "X-Linked-Size": "1234"})]})
    assert em.fetch_head([i], op, 5)[i] == (src, 1234) and op.calls[0][0] == "HEAD"
    op = FakeOpener({em.resolve_url(i): [FakeResp(headers={"ETag": f'"{src}"', "Content-Length": "1234"})]})
    assert not em._valid_hash(*em.fetch_head([i], op, 5)[i])


def test_redirect_refuses_non_https_and_strips_auth():
    h = em._HttpsOnlyRedirect()
    req = urllib.request.Request("https://huggingface.co/x", headers={"Authorization": "Bearer t", "Cookie": "c"})
    with pytest.raises(em.MediaError):
        h.redirect_request(req, None, 302, "Found", {}, "http://cdn.example/x")
    new = h.redirect_request(req, None, 302, "Found", {}, "https://cdn.example/x")
    assert not new.has_header("Authorization") and not new.has_header("Cookie")


@pytest.mark.parametrize("mutate", [
    lambda m: m.update(media_revision=OLD_REV),
    lambda m: m["annotation"].update(sha256="1" * 64),
    lambda m: m.update(repo="someone/else"),
    lambda m: m.update(entries=[]),
    lambda m: m["entries"].__setitem__(1, dict(m["entries"][0])),        # duplicate entry
    lambda m: m.update(entries=m["entries"][:-1]),                        # missing entry
    lambda m: m.update(entries=m["entries"][::-1]),                       # reordered
    lambda m: m.update(total_bytes=m["total_bytes"] + 1),
    lambda m: m["entries"][0].update(lfs_sha256="X"),
    lambda m: m["entries"][0].update(url=m["entries"][0]["url"].replace(REV, OLD_REV)),
    lambda m: m["entries"][0].update(path="video/x/video.mp4"),
    lambda m: m["frozen"].update(ids_sha256="0" * 64),
])
def test_plan_tamper_rejected(chain, mutate):
    with pytest.raises(em.MediaError):
        em.load_plan(_rewrite(chain.plan, mutate, "pt.json"), chain.frozen)


def test_plan_requires_its_frozen_file(chain):
    other = chain.tmp / "frozen2.json"
    other.write_bytes(chain.frozen.read_bytes() + b"\n")
    with pytest.raises(em.MediaError, match="frozen"):
        em.load_plan(chain.plan, other)


# ------------------------------------------------------------------ download

def test_download_atomic_verified_resume_and_write_once_receipts(chain):
    op = FakeOpener(ok_script(chain))
    r, path, root = run_dl(chain, op)
    assert r["counts"] == {"requested": 6, "verified": 6, "failed": 0}
    for i, d in chain.data.items():
        assert (root / em.media_path(i)).read_bytes() == d
        assert not (root / (em.media_path(i) + ".part")).exists()
    assert all(c[2] == 7 and c[0] == "GET" for c in op.calls)
    assert [c[1] for c in op.calls] == [em.resolve_url(i) for i in chain.ids]
    first = path.read_bytes()
    text = first.decode()
    assert not any(t in text for t in LABEL_TEXT)
    op2 = FakeOpener({})                                             # resume: verified files are not re-fetched
    r2, path2, _ = run_dl(chain, op2)
    assert op2.calls == [] and path2 == path and path.read_bytes() == first
    (root / em.media_path(chain.ids[0])).unlink()                    # a different outcome -> a new receipt
    err = urllib.error.HTTPError(em.resolve_url(chain.ids[0]), 404, "nf", http.client.HTTPMessage(), None)
    r3, path3, _ = run_dl(chain, FakeOpener({em.resolve_url(chain.ids[0]): [err]}))
    assert path3 != path and path.read_bytes() == first and r3["counts"]["failed"] == 1


def test_hash_mismatch_quarantined_not_finalized(chain):
    bad = chain.ids[0]
    evil = b"E" * len(chain.data[bad])                               # same length, wrong bytes
    assert evil != chain.data[bad]
    r, _, root = run_dl(chain, FakeOpener(ok_script(chain, **{bad: [evil]})))
    e = by_id(r)[bad]
    assert e["status"] == "failed" and e["reason"] == "sha256_mismatch"
    assert (e["observed_sha256"], e["observed_size"]) == (sha(evil), len(evil))
    assert not (root / em.media_path(bad)).exists()
    assert (root / e["quarantined"]).read_bytes() == evil
    assert r["counts"] == {"requested": 6, "verified": 5, "failed": 1}


def test_existing_mismatch_never_silently_overwritten(chain):
    bad = chain.ids[1]
    root = chain.tmp / "root"
    dest = root / em.media_path(bad)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"stale")
    script = ok_script(chain)
    script.pop(em.resolve_url(bad))
    r, _, _ = run_dl(chain, FakeOpener(script))
    e = by_id(r)[bad]
    assert e["reason"] == "existing_mismatch" and e["observed_sha256"] == sha(b"stale")
    assert (root / e["quarantined"]).read_bytes() == b"stale" and not dest.exists()


def test_retry_short_read_then_success_bounded(chain):
    i, j = chain.ids[0], chain.ids[1]
    op = FakeOpener(ok_script(chain, **{i: [chain.data[i][:3], urllib.error.URLError("reset"), chain.data[i]],
                                        j: [b"x"] * 3}))
    r, _, root = run_dl(chain, op)
    assert by_id(r)[i]["status"] == "verified"
    assert by_id(r)[j]["status"] == "failed" and by_id(r)[j]["observed_sha256"] is None
    assert sum(c[1] == em.resolve_url(j) for c in op.calls) == 3      # retries=2 -> 3 attempts
    assert not (root / (em.media_path(j) + ".part")).exists()


def test_404_not_retried_and_oversize_aborts(chain):
    i, j = chain.ids[0], chain.ids[1]
    err = urllib.error.HTTPError(em.resolve_url(i), 404, "nf", http.client.HTTPMessage(), None)
    op = FakeOpener(ok_script(chain, **{i: [err], j: [chain.data[j] + b"extra"]}))
    r, _, root = run_dl(chain, op)
    assert by_id(r)[i]["reason"] == "http_404" and sum(c[1] == em.resolve_url(i) for c in op.calls) == 1
    assert by_id(r)[j]["reason"] == "size_exceeds_expected" and not (root / em.media_path(j)).exists()


def test_disk_and_size_limits_checked_before_any_fetch(chain):
    op = FakeOpener({})
    total = sum(len(d) for d in chain.data.values())
    with pytest.raises(em.MediaError, match="disk"):                 # free < pending bytes, zero reserve
        run_dl(chain, op, disk_usage=lambda _: SimpleNamespace(free=total - 1), min_free_bytes=0)
    with pytest.raises(em.MediaError, match="disk"):                 # enough for files, not for the reserve
        run_dl(chain, op, disk_usage=lambda _: SimpleNamespace(free=total + 10), min_free_bytes=11)
    with pytest.raises(em.MediaError, match="max-video-bytes"):
        run_dl(chain, op, max_video_bytes=3)
    assert op.calls == []


# ------------------------------------------------------------------ frame sampling, geometry, identity hash

@pytest.mark.parametrize("T,expected", [
    (1, [0] * 8), (2, [0, 0, 0, 0, 1, 1, 1, 1]), (3, [0, 0, 1, 1, 1, 1, 2, 2]),
    (8, list(range(8))), (15, [0, 2, 4, 6, 8, 10, 12, 14]), (100, [0, 14, 28, 42, 57, 71, 85, 99]),
])
def test_frame_indices(T, expected):
    import math
    assert em.frame_indices(T) == expected
    assert expected == [math.floor(k * (T - 1) / 7 + 0.5) for k in range(8)]


def test_zero_frames_raises():
    with pytest.raises(ValueError):
        em.frame_indices(0)


def test_matches_package_helpers():
    pkg = pytest.importorskip("grounded_norm_sft.data.egonormia")
    for T in range(1, 300):
        assert em.frame_indices(T) == pkg.frame_indices(T)
    for w, h in [(1920, 1080), (1080, 1920), (255, 100), (3, 1000), (256, 256)]:
        assert em.fit_size(w, h) == pkg.fit_size(w, h)


def test_rgb_identity_matches_normlens_contract():
    Image = pytest.importorskip("PIL.Image")
    hashing = pytest.importorskip("grounded_norm_sft.hashing")
    img = Image.frombytes("RGB", (3, 2), bytes(range(18)))
    assert em.rgb_identity(img) == hashing.rgb_identity_hash(3, 2, img.tobytes())
    assert em.rgb_identity(img) == sha(b"\x00\x00\x00\x03\x00\x00\x00\x02" + bytes(range(18)))
    assert "struct.pack('>II'" in em.FRAME_HASH


def test_fit_and_offset_odd_extra_right_bottom():
    assert em.fit_size(1920, 1081) == (256, 144)
    assert em.tile_offset(255, 100) == (0, 78)
    assert em.tile_offset(101, 256) == (77, 0)


def test_build_sheet_geometry():
    Image = pytest.importorskip("PIL.Image")
    frames = [Image.new("RGB", (64, 32), (255, 255, 255)) for _ in range(8)]
    sheet = em.build_sheet(frames)
    assert sheet.size == (1024, 512)
    assert sheet.getpixel((0, 0)) == (0, 0, 0) and sheet.getpixel((128, 128)) == (255, 255, 255)
    assert sheet.getpixel((1023, 511)) == (0, 0, 0) and sheet.getpixel((896, 384)) == (255, 255, 255)
    with pytest.raises(ValueError):
        em.build_sheet(frames[:7])


# ------------------------------------------------------------------ decode (fake decoder, no real media)

def pattern_frame(i, size=(40, 30)):
    """Deterministic textured RGB frame whose pHash differs by index."""
    from PIL import Image
    w, h = size
    data = bytes(((x * (i + 1) * 7 + y * (i + 2) * 13 + c * 50 + (x * y * i) % 97) % 256)
                 for y in range(h) for x in range(w) for c in range(3))
    return Image.frombytes("RGB", size, data)


class FakeDecoder:
    def __init__(self, n, size=(40, 30)):
        self.n, self.size = n, size

    def count(self, path, max_frames):
        return self.n

    def select(self, path, wanted):
        return {i: pattern_frame(i, self.size) for i in wanted}


def _decode(c, receipt, n=1, **kw):
    kw.setdefault("versions", VERS)
    return em.decode(receipt, c.plan, c.frozen, c.tmp / "root", c.tmp / "out", decoder=FakeDecoder(n), **kw)


@pytest.mark.parametrize("n,idx", [(1, [0] * 8), (5, [0, 1, 1, 2, 2, 3, 3, 4])])
def test_decode_short_clips_repeat_and_report(chain, n, idx):
    pytest.importorskip("PIL")
    pytest.importorskip("imagehash")
    _, receipt, _ = run_dl(chain, FakeOpener(ok_script(chain)))
    rep, path = _decode(chain, receipt, n)
    assert [e["id"] for e in rep["entries"]] == chain.ids and rep["counts"]["ok"] == 6
    e = rep["entries"][0]
    assert e["frame_indices"] == idx and e["decoded_frames"] == n
    assert e["observed_source_sha256"] == e["expected_lfs_sha256"] == sha(chain.data[e["id"]])
    assert e["sheet_png_sha256"] == sha((chain.tmp / "out" / e["sheet_path"]).read_bytes())
    assert e["sheet_size"] == [1024, 512] and len(e["frame_rgb_identity"]) == 8
    assert e["frame_phash"] == [em.phash_hex(pattern_frame(i)) for i in idx]
    assert rep["geometry"]["frame_hash"] == em.FRAME_HASH and rep["decode_protocol"] == em.DECODE_PROTOCOL
    assert rep["geometry"]["frame_phash"] == em.FRAME_PHASH and rep["pins"]["packages"] == em.pinned_packages()
    assert rep["versions"]["ffmpeg_libraries"] == em.PINNED_FFMPEG
    assert not any(t in path.read_text() for t in LABEL_TEXT)
    assert _decode(chain, receipt, n)[1] == path                       # deterministic, write-once


def test_decode_failures_counted_full_denominator(chain):
    pytest.importorskip("PIL")
    failed, tampered = chain.ids[0], chain.ids[1]
    err = urllib.error.HTTPError(em.resolve_url(failed), 404, "nf", http.client.HTTPMessage(), None)
    _, receipt, root = run_dl(chain, FakeOpener(ok_script(chain, **{failed: [err]})))
    (root / em.media_path(tampered)).write_bytes(b"changed!")          # reread hash must catch this
    rep, _ = _decode(chain, receipt, n=0)
    by = by_id(rep)
    assert [e["id"] for e in rep["entries"]] == chain.ids
    assert by[failed]["status"] == "excluded_download_failed" and by[failed]["observed_source_sha256"] is None
    assert by[tampered]["reason"] == "source_hash_mismatch" and by[tampered]["observed_source_sha256"] == sha(b"changed!")
    assert all(by[i]["reason"] == "zero_frames" for i in chain.ids[2:])
    assert rep["counts"] == {"requested": 6, "ok": 0, "decode_failed": 5, "excluded_download_failed": 1}
    assert not (chain.tmp / "out" / "sheets").exists()


@pytest.mark.parametrize("mutate", [
    lambda r: r["entries"][0].update(observed_sha256="0" * 64),       # verified without matching observed
    lambda r: r["entries"][0].update(status="ok"),
    lambda r: r.update(entries=r["entries"][1:]),
    lambda r: r.update(entries=r["entries"][::-1]),
    lambda r: r.update(plan_sha256="0" * 64),
    lambda r: r.update(media_revision=OLD_REV),
    lambda r: r["counts"].update(verified=1),
    lambda r: r["entries"][0].update(expected_lfs_sha256="0" * 64),
])
def test_decode_rejects_tampered_receipt(chain, mutate):
    _, receipt, _ = run_dl(chain, FakeOpener(ok_script(chain)))
    with pytest.raises(em.MediaError):
        _decode(chain, _rewrite(receipt, mutate, "rt.json"))


def _pkg(name, **kv):
    return {**VERS, "packages": {**VERS["packages"], name: {**VERS["packages"][name], **kv}}}


@pytest.mark.parametrize("bad", [
    _pkg("av", **{"import": "18.0.0"}), _pkg("av", distribution="18.1.1"), _pkg("pillow", **{"import": "12.1.0"}),
    _pkg("pillow", distribution=None), _pkg("imagehash", **{"import": "4.3.1"}), _pkg("numpy", **{"import": "2.0.0"}),
    _pkg("scipy", distribution="1.14.0"), _pkg("pywavelets", **{"import": "1.9.0"}),   # import must stay 1.8.0
    _pkg("pywavelets", distribution="1.8.0"),
    {**VERS, "packages": {k: v for k, v in VERS["packages"].items() if k != "imagehash"}},
    {**VERS, "ffmpeg_libraries": {**em.PINNED_FFMPEG, "avcodec": "62.28.101"}},
    {**VERS, "ffmpeg_libraries": {k: v for k, v in em.PINNED_FFMPEG.items() if k != "swscale"}},
])
def test_decoder_pins_enforced(chain, bad):
    em.check_versions(VERS)
    with pytest.raises(em.MediaError, match="new decode protocol"):
        em.check_versions(bad)
    _, receipt, _ = run_dl(chain, FakeOpener(ok_script(chain)))
    with pytest.raises(em.MediaError):
        _decode(chain, receipt, versions=bad)


def test_pinned_audit_versions():
    assert em.pinned_packages() == {
        "av": {"import": "18.1.0", "distribution": "18.1.0"}, "pillow": {"import": "13.0.0", "distribution": "13.0.0"},
        "imagehash": {"import": "4.3.2", "distribution": "4.3.2"},
        "numpy": {"import": "1.26.4", "distribution": "1.26.4"}, "scipy": {"import": "1.14.1", "distribution": "1.14.1"},
        "pywavelets": {"import": "1.8.0", "distribution": "1.9.0"}}
    assert em.DECODE_PROTOCOL == "egonormia_a5_sheet/v2" and em.MEDIA_SCHEMA == "egonormia_media/v2"


def test_phash_matches_shared_implementation():
    pytest.importorskip("imagehash")
    images = pytest.importorskip("grounded_norm_sft.data.images")
    from PIL import Image
    frames = [pattern_frame(i, s) for i, s in ((0, (40, 30)), (3, (64, 48)), (7, (17, 91)))]
    frames.append(Image.new("RGB", (32, 32), (0, 0, 0)))
    for f in frames:
        h = em.phash_hex(f)
        assert len(h) == 16 and int(h, 16) == images.phash_int(f) and h == f"{images.phash_int(f):016x}"


def test_frame_phash_order_repeats_and_raw_frame_not_sheet(chain):
    pytest.importorskip("imagehash")
    _, receipt, _ = run_dl(chain, FakeOpener(ok_script(chain)))
    rep, _ = _decode(chain, receipt, n=3)
    e = rep["entries"][0]
    idx = e["frame_indices"]
    assert idx == [0, 0, 1, 1, 1, 1, 2, 2]
    raw = {i: em.phash_hex(pattern_frame(i)) for i in set(idx)}
    assert e["frame_phash"] == [raw[i] for i in idx]                 # ordered, repeats kept
    assert e["frame_rgb_identity"] == [em.rgb_identity(pattern_frame(i)) for i in idx]
    assert e["frame_sizes"] == [[40, 30]] * 8                        # raw frame, not the 256 tile
    from PIL import Image
    tile = pattern_frame(0).resize(em.fit_size(40, 30), Image.Resampling.LANCZOS)
    assert em.rgb_identity(tile) not in e["frame_rgb_identity"]


def test_decode_worker_bounds_and_max_bytes(chain):
    _, receipt, _ = run_dl(chain, FakeOpener(ok_script(chain)))
    for w in (0, em.MAX_WORKERS + 1):
        with pytest.raises(em.MediaError):
            _decode(chain, receipt, workers=w)
    rep, _ = _decode(chain, receipt, max_video_bytes=3)
    assert {e["reason"] for e in rep["entries"]} == {"exceeds_max_video_bytes"}


# ------------------------------------------------------------------ CLI

def test_help_has_no_side_effects_or_heavy_imports(tmp_path):
    import subprocess
    code = ("import runpy, sys\n"
            "for argv in (['--help'], ['freeze', '--help'], ['plan', '--help'], ['download', '--help'],"
            " ['decode', '--help'], ['reconcile', '--help']):\n"
            "    sys.argv = ['egonormia_media.py', *argv]\n"
            "    try:\n"
            f"        runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
            "    except SystemExit as e:\n"
            "        assert e.code == 0, e.code\n"
            "print('HEAVY', sorted({'av', 'PIL', 'pyarrow', 'numpy', 'torch'} & set(sys.modules)))\n")
    res = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "frozen" in res.stdout and "HEAVY []" in res.stdout
    assert list(tmp_path.iterdir()) == []


def test_no_cli_override_of_protocol_constants():
    helps = em.build_parser().format_help()
    for flag in ("--annotation-sha256", "--media-revision", "--expect-av-version"):
        assert flag not in helps
    for sub in ("freeze", "reconcile", "plan", "download", "decode"):
        with pytest.raises(SystemExit):
            em.build_parser().parse_args([sub, "--media-revision", OLD_REV])
