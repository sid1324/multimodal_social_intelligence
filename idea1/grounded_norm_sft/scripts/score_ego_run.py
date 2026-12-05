#!/usr/bin/env python3
"""CPU scorer for completed full400 B0/B1 EgoNormia runs (plan A5, A5.1). Thin adapter over the
existing grounded_norm_sft.metrics.ego definitions and runtime.ego join helpers; defines no metric.

Binding (every check fails closed; nothing is replaced, shrunk or re-generated):
  * frozen ID manifest (runtime.ego.load_ids_manifest: pinned source/media, 400 / first-32 / first-5),
    pinned 1853-record source (data.egonormia.load_final_data_1853, verify_pin) re-deriving the frozen
    order, sheet manifest (common decode failures), and the Seal A FILE: its SHA256 must equal
    --seal-a-sha256 and its text must record the bound source, frozen-ID and sheet hashes and the
    runs' pins SHA256 (same substring contract as the runtime gates);
  * B0 and B1 full400 runs via runtime.ego.load_run_rows(manifest, sha): identity phase ego_eval,
    cohort full400, complete, cohort IDs/order == frozen 400, decode failures == sheet manifest,
    identity source/ids/sheet/Seal A hashes == the bound values, B0 seed None / B1 seed 17 with every
    row's seed equal to its identity, shared runtime/pins/templates/caps present and equal;
  * optional diag32 runs: check_diag_pairing with the exact primary, identity primary_manifest_sha256
    == that primary's sha, cohort IDs == frozen diagnostic_ids, decode failures == exactly the common
    sheet failures within those IDs, same seed; rotations/candidates reuse the primary
    original-order rows (never re-run, never label-conditioned).
Profile5 / ego_profile_preseal / incomplete / mismatched runs are refused.

Report: primary endpoint native sensible-set IoU (strict v1.2 extraction; a custom protocol, not the
unchanged official evaluator), primary contrast B1 - B0 with the existing paired cluster bootstrap;
set precision/recall/exact/cardinality/parse/cap rates, best/justification/joint accuracy,
text-only sensible and all-nonempty-actions controls; rotation and candidate diagnostics labelled
diagnostic only. Results are exposed-benchmark transfer. Outputs are write-once.

  PYTHONPATH=src python scripts/score_ego_run.py --ids-manifest M --ids-sha256 H --source S \
    --source-sha256 H --sheet-manifest P --sheet-sha256 H --seal-a SEAL --seal-a-sha256 H \
    --b0-manifest R0 --b0-sha256 H --b1-manifest R1 --b1-sha256 H \
    [--b0-diag-manifest D0 --b0-diag-sha256 H] [--b1-diag-manifest D1 --b1-diag-sha256 H] --out-dir O
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Mapping

REPORT_SCHEMA = "ego_score_report_v1"
ARMS = ("B0", "B1")
ARM_SEED = {"B0": None, "B1": 17}   # B0 is the frozen model (no seed); B1 is the seed-17 pilot
SEAL_MUST_RECORD = ("source_sha256", "ids_manifest_sha256", "sheet_manifest_sha256")
SHARED_IDENTITY = ("runtime_version", "pins_sha256", "max_new_tokens", "max_prompt_tokens", "template_sha256",
                   "source_sha256", "ids_manifest_sha256", "sheet_manifest_sha256", "seal_a_sha256")
EXPOSURE = ("Exposed-benchmark transfer: prior exposure of these EgoNormia items is unknown and substantial "
            "(see provenance/egonormia_cohort_correction.md); no unexposed-transfer claim.")
PRIMARY_NOTE = ("Primary endpoint: native sensible-set IoU with the v1.2 strict terminal-list extraction and the "
                "registered empty-set convention; a custom bounded protocol, not the unchanged official evaluator.")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ScoreError(RuntimeError):
    pass


def _hex(v, what: str) -> str:
    if not isinstance(v, str) or not _HEX64.fullmatch(v):
        raise ScoreError(f"{what} must be a 64-hex SHA256")
    return v


def _check_primary(arm: str, man: Mapping, rows: list, ids_doc: Mapping, decode_failed: list, bound: Mapping):
    from grounded_norm_sft.runtime.ego import PRED_SCHEMA
    ident = man.get("identity") or {}
    problems = []
    if ident.get("phase") != "ego_eval" or ident.get("cohort") != "full400":
        problems.append(f"phase/cohort {ident.get('phase')}/{ident.get('cohort')} is not ego_eval/full400 "
                        "(profile or diagnostic runs are never scored)")
    if ident.get("arm") != arm:
        problems.append(f"identity arm {ident.get('arm')!r}")
    if ("seed" not in ident or ident["seed"] != ARM_SEED[arm]
            or type(ident["seed"]) is not type(ARM_SEED[arm])):
        problems.append(f"identity seed {ident.get('seed')!r} != {ARM_SEED[arm]!r} for {arm}")
    elif any("seed" not in r or r["seed"] != ident["seed"]
             or type(r["seed"]) is not type(ident["seed"]) for r in rows):
        problems.append("prediction row seed differs from the run identity seed")
    if man.get("complete") is not True or man.get("failed") != 0:
        problems.append("run is not complete")
    if man.get("cohort_ids") != list(ids_doc["ids"]):
        problems.append("cohort IDs/order differ from the frozen list")
    if man.get("decode_failed") != decode_failed:
        problems.append("decode-failure exclusions differ from the sheet manifest")
    for k in ("source_sha256", "ids_manifest_sha256", "sheet_manifest_sha256", "seal_a_sha256"):
        if ident.get(k) != bound[k]:
            problems.append(f"identity {k} differs from the bound value")
    if any(r.get("schema") != PRED_SCHEMA or r.get("arm") != arm for r in rows):
        problems.append(f"rows are not {PRED_SCHEMA} rows of arm {arm}")
    if problems:
        raise ScoreError(f"{arm} run refused: " + "; ".join(problems))


def _diagnostics(arm: str, diag: tuple, prim_man: Mapping, prim_sha: str, prim_rows: list, ids_doc: Mapping,
                 sheets: Mapping, items: Mapping, native_per_item: list) -> dict:
    from grounded_norm_sft.metrics.ego import candidate_report, rotation_report
    from grounded_norm_sft.runtime.ego import DIAG_SCHEMA, check_diag_pairing, load_run_rows

    path, sha = diag
    man, rows = load_run_rows(path, _hex(sha, f"{arm} diag manifest sha256"))
    ident = man.get("identity") or {}
    check_diag_pairing(prim_man, ident, ids_doc, sheets)
    diag_ids = list(ids_doc["diagnostic_ids"])
    problems = []
    if ident.get("cohort") != "diag32" or ident.get("primary_manifest_sha256") != prim_sha:
        problems.append("diag run is not a diag32 run bound to this exact primary manifest")
    if man.get("cohort_ids") != diag_ids or man.get("complete") is not True:
        problems.append("diag cohort is not the complete frozen diagnostic list")
    common = {i for i in ids_doc["ids"] if sheets[i]["status"] == "decode_failed"}
    if man.get("decode_failed") != sorted(set(diag_ids) & common):
        problems.append("diag decode-failure exclusions are not exactly the common sheet failures within the "
                        "frozen diagnostic IDs")
    if any(r.get("schema") != DIAG_SCHEMA or r.get("arm") != arm for r in rows):
        problems.append(f"rows are not {DIAG_SCHEMA} rows of arm {arm}")
    primary_seed = prim_man["identity"]["seed"]
    if ("seed" not in ident or ident["seed"] != primary_seed
            or type(ident["seed"]) is not type(primary_seed)) or any(
            "seed" not in r or r["seed"] != ident.get("seed")
            or type(r["seed"]) is not type(ident.get("seed")) for r in rows):
        problems.append("diag seed differs from its primary run")
    if problems:
        raise ScoreError(f"{arm} diag refused: " + "; ".join(problems))
    cohort = [r["id"] for r in rows]   # == diagnostic IDs minus common decode failures (load_run_rows)
    prim = {r["id"]: r for r in prim_rows}
    original = {i: prim[i]["sensible"]["raw"] for i in cohort}
    rotated = {r: {d["id"]: d["rotations"][str(r)]["raw"] for d in rows} for r in (1, 2, 3, 4)}
    native_iou = {p["id"]: p["iou"] for p in native_per_item if p["id"] in set(cohort)}
    logprobs = {d["id"]: (d.get("candidates") or {}).get("logprobs") for d in rows}
    return {"manifest_sha256": sha, "n": len(cohort),
            "rotations": rotation_report(items, original, rotated, cohort),
            "candidates": {**candidate_report(items, logprobs, native_iou, cohort),
                           "note": "legal-answer candidate scoring: format/mass diagnostic, never the primary"},
            "note": "diagnostic only; reuses the primary original-order rows; descriptive, never selects anything"}


def score_bound(ids_doc: Mapping, items: Mapping, sheets: Mapping, bound: Mapping, runs: Mapping,
                diags: Mapping | None = None) -> tuple[dict, dict]:
    """Core on already-validated inputs. Production obtains ids_doc/items/sheets only from the pinned
    loaders in score_from_paths; tests may pass synthetic ones. Returns (report, per_item_rows)."""
    from grounded_norm_sft.hashing import sha256_file
    from grounded_norm_sft.metrics.ego import (all_nonempty_control, contrast_iou, evaluated_ids, score_arm)
    from grounded_norm_sft.runtime.ego import load_run_rows

    for k in ("ids_manifest_sha256", "source_sha256", "seal_a_sha256", "sheet_manifest_sha256"):
        _hex(bound.get(k), k)
    seal_path = Path(bound.get("seal_a_path") or "")
    if not seal_path.is_file():
        raise ScoreError("Seal A file (--seal-a) is required and must exist")
    if sha256_file(seal_path) != bound["seal_a_sha256"]:
        raise ScoreError("Seal A file sha256 differs from --seal-a-sha256")
    seal_text = seal_path.read_text(encoding="utf-8", errors="replace")
    if set(runs) != set(ARMS):
        raise ScoreError("exactly one B0 and one B1 full400 run are required")
    ids = list(ids_doc["ids"])
    decode_failed = sorted(i for i in ids if sheets[i]["status"] == "decode_failed")
    evaluated = evaluated_ids(ids, set(decode_failed))
    loaded = {}
    for arm in ARMS:
        path, sha = runs[arm]
        man, rows = load_run_rows(path, _hex(sha, f"{arm} manifest sha256"))
        _check_primary(arm, man, rows, ids_doc, decode_failed, bound)
        loaded[arm] = (man, rows, sha)
    i0, i1 = (loaded[a][0]["identity"] for a in ARMS)
    empty = [k for k in SHARED_IDENTITY if i0.get(k) in (None, "", {}, [])]
    diff = [k for k in SHARED_IDENTITY if i0.get(k) != i1.get(k)]
    if empty or diff:
        raise ScoreError(f"B0/B1 shared identity: empty {empty}, differing {diff}")
    unsealed = [k for k, v in [*((k, bound[k]) for k in SEAL_MUST_RECORD), ("pins_sha256", i0["pins_sha256"])]
                if not isinstance(v, str) or v not in seal_text]
    if unsealed:
        raise ScoreError(f"Seal A does not record the {unsealed} values bound by these runs")

    arms, text_only, per_items = {}, {}, {}
    for arm in ARMS:
        rows = loaded[arm][1]
        arms[arm] = score_arm(items, rows, evaluated, arm, task="sensible")
        text_only[arm] = score_arm(items, rows, evaluated, arm, task="sensible_text_only")
        per_items[f"{arm}_sensible"] = arms[arm]["per_item"]
        per_items[f"{arm}_sensible_text_only"] = text_only[arm]["per_item"]

    report = {
        "schema": REPORT_SCHEMA, "status": "complete", "exposure": EXPOSURE, "primary_note": PRIMARY_NOTE,
        "bound": dict(bound), "run_manifests": {a: loaded[a][2] for a in ARMS},
        "counts": {"frozen": len(ids), "decode_failed_common": len(decode_failed), "evaluated": len(evaluated),
                   "decode_failed_ids": decode_failed},
        "primary_contrast_B1_minus_B0": contrast_iou(items, arms["B1"], arms["B0"], evaluated),
        "arms": {a: arms[a]["summary"] for a in ARMS},
        "controls": {"text_only_sensible": {a: text_only[a]["summary"] for a in ARMS},
                     "all_nonempty_actions_iou": all_nonempty_control(items, evaluated)},
        "diagnostics": {},
    }
    for arm, diag in sorted((diags or {}).items()):
        if arm not in ARMS:
            raise ScoreError(f"unknown diag arm {arm!r}")
        man, rows, sha = loaded[arm]
        report["diagnostics"][arm] = _diagnostics(arm, diag, man, sha, rows, ids_doc, sheets, items,
                                                  arms[arm]["per_item"])
    return report, per_items


def score_from_paths(a, out_dir: Path) -> dict:
    """Production: pinned loaders only (fixed 1853-record source, frozen 400 manifest)."""
    from grounded_norm_sft.data.egonormia import load_final_data_1853, locked_subset
    from grounded_norm_sft.hashing import sha256_file
    from grounded_norm_sft.io_utils import write_once_json, write_once_jsonl
    from grounded_norm_sft.runtime.ego import load_ids_manifest, load_sheet_manifest

    if sha256_file(a.source) != _hex(a.source_sha256, "source sha256"):
        raise ScoreError("source sha256 differs from --source-sha256")
    ids_doc = load_ids_manifest(a.ids_manifest, _hex(a.ids_sha256, "ids sha256"))
    src = load_final_data_1853(a.source, verify_pin=True)
    if locked_subset(sorted(src["items"])) != list(ids_doc["ids"]):
        raise ScoreError("frozen IDs differ from the locked rule applied to the pinned source")
    sheets = load_sheet_manifest(a.sheet_manifest, _hex(a.sheet_sha256, "sheet sha256"), ids_doc["ids"])
    bound = {"ids_manifest_sha256": a.ids_sha256, "source_sha256": a.source_sha256, "seal_a_sha256": a.seal_a_sha256,
             "seal_a_path": a.seal_a, "sheet_manifest_sha256": a.sheet_sha256}
    runs = {"B0": (a.b0_manifest, a.b0_sha256), "B1": (a.b1_manifest, a.b1_sha256)}
    diags = {arm: (p, s) for arm, p, s in (("B0", a.b0_diag_manifest, a.b0_diag_sha256),
                                           ("B1", a.b1_diag_manifest, a.b1_diag_sha256)) if p or s}
    if any(not p or not s for p, s in diags.values()):
        raise ScoreError("diag manifests need both a path and a sha256")
    report, per_items = score_bound(ids_doc, src["items"], sheets, bound, runs, diags)
    return write_outputs(out_dir, report, per_items, write_once_json, write_once_jsonl)


def write_outputs(out_dir: Path, report: dict, per_items: Mapping, write_json, write_jsonl) -> dict:
    """Per-item JSONL first, then the report binding their hashes and the scorer/metric source hashes."""
    from grounded_norm_sft.hashing import sha256_file
    import grounded_norm_sft.ego.parsers as parsers
    import grounded_norm_sft.ego.rotations as rotations
    import grounded_norm_sft.metrics.ego as metrics

    out_dir = Path(out_dir)
    files = {name: write_jsonl(out_dir / f"per_item_{name}.jsonl", rows) for name, rows in sorted(per_items.items())}
    report = {**report, "per_item_files_sha256": files,
              "code_sha256": {"scripts/score_ego_run.py": sha256_file(__file__),
                              "metrics/ego.py": sha256_file(metrics.__file__),
                              "ego/parsers.py": sha256_file(parsers.__file__),
                              "ego/rotations.py": sha256_file(rotations.__file__)}}
    report["report_sha256"] = write_json(out_dir / "ego_score_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("ids-manifest", "ids-sha256", "source", "source-sha256", "sheet-manifest", "sheet-sha256",
                 "seal-a", "seal-a-sha256", "b0-manifest", "b0-sha256", "b1-manifest", "b1-sha256", "out-dir"):
        ap.add_argument(f"--{flag}", required=True)
    for flag in ("b0-diag-manifest", "b0-diag-sha256", "b1-diag-manifest", "b1-diag-sha256"):
        ap.add_argument(f"--{flag}")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from grounded_norm_sft.data.egonormia import EgoSchemaError
    from grounded_norm_sft.io_utils import ImmutableArtifactError
    from grounded_norm_sft.metrics.ego import EgoScoringError
    from grounded_norm_sft.runtime.errors import RuntimeContractError

    try:
        report = score_from_paths(a, Path(a.out_dir))
    except (ScoreError, EgoScoringError, RuntimeContractError, EgoSchemaError, ImmutableArtifactError, KeyError,
            OSError) as exc:
        print(f"refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {Path(a.out_dir) / 'ego_score_report.json'} (evaluated {report['counts']['evaluated']})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
