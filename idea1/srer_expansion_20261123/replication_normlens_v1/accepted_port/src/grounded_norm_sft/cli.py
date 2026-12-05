"""Command-line interface (CPU data/metrics milestone). Model/GPU commands are NOT implemented yet.

Exit codes: 0 ok, 2 usage error, 3 blocked by a fail-closed gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMPLEMENTED = ("verify-templates", "compare-legacy", "prepare-normlens", "contact-sheets", "ego-overlap",
               "build-eval-manifests",
               "prepare-normbank",
               "build-schedule",
               "calibrate-b0", "score-normlens", "status")
NOT_IMPLEMENTED = ("serializer checks, native B0/B1 evaluation, B1/H training, export verification, SRER "
                   "operator, Ego generation, launch manifest/budget gate and Slurm rendering")


def _labels(manifest: str, split: str) -> dict:
    from .io_utils import read_jsonl

    rows = [r for r in read_jsonl(manifest, verify=True) if r["split"] == split]
    if not rows:
        raise SystemExit(f"no examples in split {split!r}")
    return {r["example_id"]: r for r in rows}


def cmd_verify_templates(args) -> int:
    from .prompts import template_hashes, verify_ego_template_hashes

    verify_ego_template_hashes()
    print(json.dumps(template_hashes(), indent=2))
    return 0


def cmd_compare_legacy(args) -> int:
    from .data.prepare import compare_legacy

    rep = compare_legacy(args.dataset_dir, args.legacy_manifest, args.out, args.expected_images)
    print(json.dumps({"rgb": rep["rgb"]["status"], "examples": rep["examples"]["status"],
                      "blocked": rep["blocked"]}, indent=2))
    return 3 if rep["blocked"] else 0


def cmd_prepare_normlens(args) -> int:
    from .data.prepare import prepare_normlens

    summary = prepare_normlens(args.dataset_dir, args.out, args.legacy_manifest, args.expected_images)
    print(json.dumps({"splits": summary["splits"], "components": {
        k: summary["components"][k] for k in ("num_images", "num_groups", "num_phash_edges", "largest_component")},
        "manifest_sha256": summary["manifest_sha256"]}, indent=2))
    return 0


def cmd_contact_sheets(args) -> int:
    from .data.prepare import contact_sheets_from_prepared

    meta = contact_sheets_from_prepared(args.dataset_dir, args.prepared_dir, args.out)
    print(json.dumps({"groups": meta["num_multi_image_groups"], "metadata_sha256": meta["metadata_sha256"]},
                     indent=2))
    return 0


def cmd_ego_overlap(args) -> int:
    from .data.overlap import run_overlap

    s = run_overlap(args.prepared_dir, args.frozen, args.plan, args.receipt, args.decode_report, args.out,
                    phash_field=args.phash_field)
    print(json.dumps({"status": s["status"], "coverage": s["coverage"], "matches": s["matches"]["by_reason"],
                      "excluded": s["excluded"], "counts_after": s["counts_after"],
                      "summary_sha256": s["summary_sha256"]}, indent=2))
    return 0


def cmd_build_eval_manifests(args) -> int:
    from .data.eval_manifests import build_eval_manifests

    s = build_eval_manifests(args.normlens_manifest, args.normlens_sha256, args.normbank_manifest,
                             args.normbank_sha256, args.out)
    print(json.dumps({"status": s["status"], "counts": s["counts"], "outputs": s["outputs"],
                      "summary_sha256": s["summary_sha256"]}, indent=2))
    return 0


def cmd_prepare_normbank(args) -> int:
    from .data.prepare import prepare_normbank

    s = prepare_normbank(args.csv, args.out)
    print(json.dumps({k: s[k] for k in ("raw_rows", "exact_duplicate_rows", "canonical_inputs", "by_split",
                                        "cross_split_quarantined_copies", "manifest_sha256")}, indent=2))
    return 0


def cmd_build_schedule(args) -> int:
    from .arms import require_trainable_arm
    from .io_utils import read_jsonl, write_once_json
    from .schedules import build_training_schedule, schedule_counts

    require_trainable_arm(args.arm)
    nl = [r["example_id"] for r in read_jsonl(args.normlens_manifest, verify=True) if r["split"] == "train"]
    nb = [r["example_id"] for r in read_jsonl(args.normbank_manifest, verify=True) if r["split"] == "train"]
    sched = build_training_schedule(nl, nb, args.seed, args.epochs, args.arm)
    sched["counts"] = schedule_counts(sched)
    digest = write_once_json(args.out, sched)
    print(json.dumps({"total_updates": sched["total_updates"], "window_sizes_tail": sched["window_sizes"][-2:],
                      "counts": sched["counts"], "sha256": digest}, indent=2))
    return 0


def _image_rows_unique(path) -> dict:
    """Image-condition prediction rows by example_id; a duplicate ID stops (never overwritten)."""
    from .io_utils import read_jsonl

    out = {}
    for r in read_jsonl(path, verify=True):
        if r.get("condition", "image") != "image":
            continue
        if r["example_id"] in out:
            raise SystemExit(f"duplicate image prediction row for {r['example_id']} in {path}; refusing")
        out[r["example_id"]] = r
    return out


def _ids_sha256(ids) -> str:
    from .hashing import compact_json_bytes, sha256_bytes

    return sha256_bytes(compact_json_bytes(sorted(ids)))


def cmd_calibrate_b0(args) -> int:
    import numpy as np

    from .hashing import sha256_file
    from .io_utils import write_once_json
    from .metrics.calibration import fit_bias
    from .metrics.normlens import validate_full_logprobs

    labels = _labels(args.manifest, "dev")
    rows = _image_rows_unique(args.predictions)
    if set(rows) != set(labels):
        raise SystemExit("B0 dev predictions must cover exactly the dev split")
    ids = sorted(labels)
    cond = []
    for i in ids:
        if rows[i].get("seed") is not None:
            raise SystemExit("B0 predictions must be the frozen seed-less run")
        lp, log_mass = validate_full_logprobs(rows[i]["full_logprobs"], i)
        cond.append(lp - log_mass)
    fit = fit_bias(np.array(cond), [labels[i]["vote_probs"] for i in ids])
    fit["predictions"] = str(args.predictions)
    fit["manifest"] = str(args.manifest)
    # Bind the fit to the exact input bytes (verified again whenever the fit is used).
    fit["split"] = "dev"
    fit["predictions_sha256"] = sha256_file(args.predictions)
    fit["manifest_sha256"] = sha256_file(args.manifest)
    fit["dev_ids_sha256"] = _ids_sha256(ids)
    print(json.dumps({"bias": fit["bias"], "grad_inf_norm": fit["grad_inf_norm"],
                      "sha256": write_once_json(args.out, fit)}, indent=2))
    return 0


def _verified_calibration(args) -> dict:
    """The B0-cal fit must be a dev-only fit bound to this exact manifest and to the exact dev B0
    prediction bytes it was fit on (re-hashed and re-checked here); never a test fit."""
    from .hashing import sha256_file
    from .io_utils import read_json

    fit = read_json(args.calibration, verify=True)
    need = ("bias", "split", "predictions_sha256", "manifest_sha256", "dev_ids_sha256")
    if any(k not in fit for k in need) or fit["split"] != "dev":
        raise SystemExit("calibration fit lacks dev-split input bindings (re-fit with this calibrate-b0)")
    if sha256_file(args.manifest) != fit["manifest_sha256"]:
        raise SystemExit("calibration was fit against a different NormLens manifest")
    if not args.calibration_dev_predictions:
        raise SystemExit("--calibration requires --calibration-dev-predictions (the dev B0 file it was fit on)")
    if sha256_file(args.calibration_dev_predictions) != fit["predictions_sha256"]:
        raise SystemExit("--calibration-dev-predictions bytes differ from the predictions the fit was bound to")
    dev_ids = sorted(_labels(args.manifest, "dev"))
    if set(_image_rows_unique(args.calibration_dev_predictions)) != set(dev_ids) or \
            _ids_sha256(dev_ids) != fit["dev_ids_sha256"]:
        raise SystemExit("calibration dev predictions/IDs do not match the manifest's dev split")
    return fit


def _verified_seal(args, calibration_sha256) -> dict:
    """Test scoring needs the actual Seal A file: its SHA256 must match, and it must record the
    manifest SHA256 and (if B0-cal is reported) the calibration fit SHA256 (same substring rule as
    the runtime launch gates). A bare flag is not evidence of a seal."""
    from pathlib import Path as _P

    from .hashing import sha256_file

    if not args.seal_a or not args.seal_a_sha256:
        raise SystemExit("test scoring requires --seal-a PATH and --seal-a-sha256 (the frozen Seal A file)")
    if not _P(args.seal_a).is_file() or sha256_file(args.seal_a) != args.seal_a_sha256:
        raise SystemExit("Seal A file missing or its SHA256 differs from --seal-a-sha256")
    text = _P(args.seal_a).read_text(encoding="utf-8", errors="replace")
    needed = {"manifest": sha256_file(args.manifest)}
    if calibration_sha256:
        needed["B0-cal fit"] = calibration_sha256
    missing = [k for k, v in needed.items() if v not in text]
    if missing:
        raise SystemExit(f"Seal A does not record the {missing} SHA256; refusing test scoring")
    return {"seal_a_sha256": args.seal_a_sha256, **{f"{k}_sha256": v for k, v in needed.items()}}


def cmd_score_normlens(args) -> int:
    from .hashing import sha256_file
    from .io_utils import read_jsonl, write_once_json
    from .metrics.calibration import calibrated_rows
    from .metrics.normlens import FROZEN_COMPARATORS, contrast, score_model, wrong_okay_subset

    fit = _verified_calibration(args) if args.calibration else None
    cal_sha = sha256_file(args.calibration) if args.calibration else None
    seal = _verified_seal(args, cal_sha) if args.split == "test" else None
    labels = _labels(args.manifest, args.split)
    ids = sorted(labels)
    models, inputs = {}, {"manifest": sha256_file(args.manifest)}
    for spec in args.model:
        name, path = spec.split("=", 1)
        models[name] = read_jsonl(path, verify=True)
        inputs[name] = sha256_file(path)
    if fit is not None:
        models["B0-cal"] = calibrated_rows(models[args.calibrate_from], fit["bias"])
        inputs.update({"B0-cal fit": cal_sha, "B0-cal dev predictions": fit["predictions_sha256"]})
    report = {"split": args.split, "n": len(ids), "models": {}, "contrasts": {}, "inputs_sha256": inputs,
              "seal_a": seal}
    for name, rows in models.items():
        report["models"][name] = score_model(rows, labels, ids)
    for spec in args.contrast or []:
        a, b = spec.split(":", 1)
        frozen = b in FROZEN_COMPARATORS  # only B0/B0-cal may be broadcast across seeds
        report["contrasts"][spec] = {
            "b_frozen_comparator": frozen,
            "all_examples": contrast(models[a], models[b], labels, ids, b_frozen=frozen),
            "wrong_okay_subset": contrast(models[a], models[b], labels, ids, subset=wrong_okay_subset,
                                          b_frozen=frozen)}
    print(json.dumps({"sha256": write_once_json(args.out, report)}, indent=2))
    return 0


def cmd_status(args) -> int:
    print("implemented:", ", ".join(IMPLEMENTED))
    print("NOT implemented in this milestone:", NOT_IMPLEMENTED)
    print("see STATUS.md for gates and pending runtime checks")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gnsft", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-templates").set_defaults(fn=cmd_verify_templates)

    s = sub.add_parser("compare-legacy", help="exact-RGB/identity reaudit vs provisional manifest")
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--legacy-manifest", required=True)
    s.add_argument("--out", required=True, help="new/empty private output directory")
    s.add_argument("--expected-images", type=int, default=1742)
    s.set_defaults(fn=cmd_compare_legacy)

    s = sub.add_parser("prepare-normlens")
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--out", required=True, help="new/empty private output directory")
    s.add_argument("--legacy-manifest", help="blocking exact-RGB comparison (recommended)")
    s.add_argument("--expected-images", type=int, default=1742)
    s.set_defaults(fn=cmd_prepare_normlens)

    s = sub.add_parser("contact-sheets", help="pHash audit sheets for an existing prepared dir (new out dir)")
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--prepared-dir", required=True)
    s.add_argument("--out", required=True, help="new/empty private output directory")
    s.set_defaults(fn=cmd_contact_sheets)

    s = sub.add_parser("ego-overlap", help="plan A2.7: post-Ego-overlap NormLens manifest (new out dir)")
    s.add_argument("--prepared-dir", required=True, help="prepared NormLens dir (read-only)")
    s.add_argument("--frozen", required=True, help="provenance/egonormia_eval_ids_v1.json (pinned SHA256)")
    s.add_argument("--plan", required=True)
    s.add_argument("--receipt", required=True, help="download receipt")
    s.add_argument("--decode-report", required=True)
    s.add_argument("--phash-field", default="frame_phash", help="decode-report per-frame pHash field name")
    s.add_argument("--out", required=True, help="new/empty private output directory")
    s.set_defaults(fn=cmd_ego_overlap)

    s = sub.add_parser("build-eval-manifests", help="plan A4 shuffle maps + NormBank retention IDs (new out dir)")
    s.add_argument("--normlens-manifest", required=True, help="prepared or post-Ego-overlap NormLens manifest")
    s.add_argument("--normlens-sha256", required=True)
    s.add_argument("--normbank-manifest", required=True)
    s.add_argument("--normbank-sha256", required=True)
    s.add_argument("--out", required=True, help="new/empty private output directory")
    s.set_defaults(fn=cmd_build_eval_manifests)

    s = sub.add_parser("prepare-normbank")
    s.add_argument("--csv", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_prepare_normbank)

    s = sub.add_parser("build-schedule")
    s.add_argument("--normlens-manifest", required=True)
    s.add_argument("--normbank-manifest", required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--epochs", type=int, choices=(1, 3), required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_build_schedule)

    s = sub.add_parser("calibrate-b0", help="fit B0-cal on dev B0 predictions only")
    s.add_argument("--manifest", required=True)
    s.add_argument("--predictions", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_calibrate_b0)

    s = sub.add_parser("score-normlens")
    s.add_argument("--manifest", required=True)
    s.add_argument("--split", choices=("dev", "test"), required=True)
    s.add_argument("--model", action="append", required=True, help="NAME=predictions.jsonl")
    s.add_argument("--calibration", help="B0-cal fit JSON (adds model 'B0-cal')")
    s.add_argument("--calibration-dev-predictions", help="dev B0 predictions the fit is bound to (re-hashed)")
    s.add_argument("--calibrate-from", default="B0")
    s.add_argument("--contrast", action="append", help="A:B, e.g. B1:B0-cal (primary) or B1:B0")
    s.add_argument("--seal-a", help="frozen Seal A file (required for test scoring)")
    s.add_argument("--seal-a-sha256", help="expected SHA256 of the Seal A file")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_score_normlens)

    sub.add_parser("status").set_defaults(fn=cmd_status)
    return p


def main(argv=None) -> int:
    from .arms import ArmNotExecutable
    from .data.eval_manifests import EvalManifestError
    from .data.overlap import OverlapError
    from .data.prepare import PreparationBlocked
    from .prompts import TemplateHashError

    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (PreparationBlocked, ArmNotExecutable, TemplateHashError, OverlapError, EvalManifestError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
