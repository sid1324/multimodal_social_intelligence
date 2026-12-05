#!/usr/bin/env python3
"""CPU-only, sealed test diagnostic using the existing NormLens metrics unchanged.

Condition arguments name predictions.jsonl; sibling manifest/identity/failures are required.
Each invocation reports one native baseline or hybrid seed, preserving every input row's condition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from grounded_norm_sft.cli import _verified_seal
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import read_json, read_jsonl, verify_sidecar, write_once_json
from grounded_norm_sft.report_provenance import HYBRID_ARMS, INFERENCE_LIMITATION, validate_hybrid_identity
from grounded_norm_sft.metrics.normlens import image_dependence, score_model


def require(ok, message):
    if not ok:
        raise ValueError(message)


def input_provenance(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": verify_sidecar(path),
            "sidecar_sha256": sha256_file(path.with_name(path.name + ".sha256"))}


def report(args):
    provenance = {"manifest": input_provenance(args.manifest)}
    seal_provenance = input_provenance(args.seal_a)
    seal = _verified_seal(args, None)
    examples = read_jsonl(args.manifest, verify=True)
    selected = [r for r in examples if r["split"] == "test"]
    ids = sorted(r["example_id"] for r in selected)
    require(ids and len(ids) == len(set(ids)), "test cohort empty or duplicate IDs")
    labels = {r["example_id"]: r for r in selected}
    rows, identities = {}, {}
    image_only = getattr(args, 'image_only', False)
    conditions = [("image", args.image)]
    if image_only:
        require(not getattr(args, 'text_only', None) and not getattr(args, 'shuffle', None),
                '--image-only cannot ignore supplied control artifacts')
    else:
        require(getattr(args, 'text_only', None) and getattr(args, 'shuffle', None),
                'complete condition report requires text-only and shuffle; use --image-only for an image artifact diagnostic')
        conditions += [("text_only", args.text_only), ("shuffle", args.shuffle)]
    for condition, filename in conditions:
        path = Path(filename)
        artifacts = {"predictions": path, **{k: path.parent / (k + ".json") for k in ("manifest", "identity")},
                     "failures": path.parent / "failures.jsonl"}
        provenance[condition] = {k: input_provenance(p) for k, p in artifacts.items()}
        manifest = read_json(artifacts["manifest"], verify=True)
        identity = read_json(artifacts["identity"], verify=True)
        pred = read_jsonl(path, verify=True)
        failures = read_jsonl(artifacts["failures"], verify=True)
        require(manifest.get("schema") == "gn_native_eval_v2_resumable" and
                manifest.get("prediction_schema") == "normlens_pred_v1", "unsupported native schema")
        require(manifest.get("identity") == identity, "identity file differs from manifest identity")
        required = {"runtime_version", "phase", "arm", "seed", "task", "split", "condition", "pins_sha256",
                    "seal_a_sha256", "data_manifest_sha256", "shuffle_map_sha256",
                    "adapter_export_report_sha256", "answer_letters", "expected_ids_sha256"}
        if args.arm in HYBRID_ARMS:
            provenance['export_report'] = validate_hybrid_identity(identity, arm=args.arm, task='normlens',
                condition=condition, export_report=getattr(args, 'export_report', None),
                scoring_seal_sha256=args.seal_a_sha256)
            require(not provenance['export_report']['inference_adapter_identity_unverified'] or
                image_only or getattr(args, 'artifact_diagnostic', False),
                'hybrid inference adapter identity unverified; scientific-complete report refused; use --artifact-diagnostic for stored artifacts')
        else:
            require(required <= identity.keys(), "incomplete provenance identity")
        require(identity["arm"] == args.arm and identity["split"] == "test" and
                identity["task"] == "normlens" and identity["condition"] == condition,
                "condition/arm/task/split identity mismatch")
        require(identity["data_manifest_sha256"] == provenance["manifest"]["sha256"], "data manifest binding mismatch")
        require(identity["answer_letters"] == ["A", "B", "C"], "answer identity mismatch")
        if args.arm not in HYBRID_ARMS:
            require((identity["seed"] is None and identity["adapter_export_report_sha256"] is None) if args.arm == "B0"
                else (type(identity["seed"]) is int and bool(identity["adapter_export_report_sha256"])),
                "seed/checkpoint identity mismatch")
        require(bool(identity["shuffle_map_sha256"]) if condition == "shuffle" else
                identity["shuffle_map_sha256"] is None, "shuffle provenance mismatch")
        expected = manifest.get("expected_ids", [])
        digest = hashlib.sha256(json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        require(sorted(expected) == ids and len(expected) == len(ids) and digest == identity["expected_ids_sha256"],
                "cohort identity mismatch")
        require(manifest.get("complete") is True and manifest.get("expected") == len(ids) and
                manifest.get("predicted") == len(ids) and manifest.get("failed") == 0 and
                manifest.get("unaccounted") == [] and not failures, "incomplete evaluation")
        require(manifest["predictions_sha256"] == provenance[condition]["predictions"]["sha256"] and
                manifest["failures_sha256"] == provenance[condition]["failures"]["sha256"], "artifact binding mismatch")
        require(len(pred) == len(ids) and sorted(r["example_id"] for r in pred) == ids, "prediction cohort mismatch")
        require(all(r.get("condition") == condition and r.get("arm") == args.arm and
                    "seed" in r and r["seed"] == identity["seed"] and r.get("task") == "normlens" and
                    r.get("schema") == "normlens_pred_v1" and "full_logprobs" in r and
                    not r.get("calibrated", False) for r in pred), "prediction condition/arm/seed/schema mismatch")
        rows[condition], identities[condition] = pred, identity
    invariant = lambda x: {k: v for k, v in x.items() if k not in ("condition", "shuffle_map_sha256")}
    require(all(invariant(x) == invariant(identities["image"]) for x in identities.values()),
            "cross-condition provenance identity mismatch")
    source_root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), *[source_root / "src/grounded_norm_sft" / p for p in
               ("metrics/normlens.py", "metrics/bootstrap.py", "constants.py", "io_utils.py", "hashing.py", "cli.py", "report_provenance.py")]]
    result = {"schema": "normlens_condition_diagnostic_v1", "arm": args.arm, "split": "test", "n": len(ids),
              "summaries": {c: score_model(r, labels, ids, condition=c) for c, r in rows.items()},
              "image_dependence": None if image_only else image_dependence(rows["image"], rows["shuffle"], labels, ids),
              "identities": identities, "inputs": provenance,
              "seal": {**seal, **seal_provenance},
              "sources": {str(p.relative_to(source_root)): sha256_file(p) for p in sources}}
    if image_only:
        result.update(schema='normlens_image_artifact_diagnostic_v1', mode='image_only',
                      interpretation='Single-condition artifact summary; no image-dependence estimate or cross-model contrast.')
    if args.arm in HYBRID_ARMS and provenance['export_report']['inference_adapter_identity_unverified']:
        result['limitations'] = [INFERENCE_LIMITATION]
    write_once_json(args.out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "image", "seal-a", "seal-a-sha256", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--text-only")
    parser.add_argument("--shuffle")
    parser.add_argument("--artifact-diagnostic", action="store_true", help="hybrid saved-artifact diagnostic only; inference adapter identity remains unverified")
    parser.add_argument("--image-only", action="store_true", help="single-condition artifact diagnostic; no controls inferred")
    parser.add_argument("--arm", choices=("B0", "B1", *HYBRID_ARMS), required=True)
    parser.add_argument("--export-report", help="required for hybrid arms; exact report from native export")
    args = parser.parse_args()
    report(args)


if __name__ == "__main__":
    main()
