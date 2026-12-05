#!/usr/bin/env python3
"""CPU-only exploratory official-test NormBank retention report for one native baseline or hybrid run.

D/E/F mean taboo/normal/expected. No calibration or cross-task class semantics.
The frozen protocol seal must bind both the canonical manifest and retention-ID artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from grounded_norm_sft.constants import NORMBANK_CLASS_NAMES, NORMBANK_LETTERS, RETENTION_MAX
from grounded_norm_sft.data.normbank import retention_subset
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import read_json, read_jsonl, verify_sidecar, write_once_json
from grounded_norm_sft.report_provenance import HYBRID_ARMS, INFERENCE_LIMITATION, validate_hybrid_identity
from grounded_norm_sft.metrics.normlens import classification_report, per_example, validate_vote_q


def require(ok, message):
    if not ok:
        raise ValueError(message)


def input_provenance(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": verify_sidecar(path),
            "sidecar_sha256": sha256_file(path.with_name(path.name + ".sha256"))}


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def summarize(rows, labels):
    # Reuse the validated generic probability math only, with a transient scoring view.
    per = []
    for row in rows:
        q = validate_vote_q(labels[row["example_id"]]["label_probs"], row["example_id"])
        modes = np.flatnonzero(q == q.max())
        per.append(per_example(row, {"vote_probs": q, "unique_mode": int(modes[0]) if len(modes) == 1 else None}))
    hard = [r for r in per if r["gold"] is not None]
    rep = classification_report([r["gold"] for r in hard], [r["pred"] for r in hard], (0, 1, 2))
    return {"n": len(per), **{k: float(np.mean([r[k] for r in per])) for k in
            ("cond_nll", "full_nll", "brier", "valid_mass")},
            "n_unique_mode": len(hard), "n_tied_mode_omitted": len(per) - len(hard),
            "modal_accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "per_class": rep["per_class"],
            "confusion_gold_by_pred": [[sum(r["gold"] == t and r["pred"] == p for r in hard)
                                        for p in range(3)] for t in range(3)]}


def report(args):
    inputs = {k: input_provenance(getattr(args, k)) for k in ("manifest", "retention_ids", "protocol_seal")}
    seal_sha = inputs["protocol_seal"]["sha256"]
    require(seal_sha == args.protocol_seal_sha256, "protocol seal hash mismatch")
    seal_text = Path(args.protocol_seal).read_text(encoding="utf-8")
    require(all(inputs[k]["sha256"] in seal_text for k in ("manifest", "retention_ids")),
            "protocol seal does not bind manifest and retention IDs")
    examples = read_jsonl(args.manifest, verify=True)
    require(len(examples) == len({e["example_id"] for e in examples}), "duplicate canonical example IDs")
    cohort = read_json(args.retention_ids, verify=True)
    ids = cohort["ids"]
    require(len(ids) == RETENTION_MAX and len(set(ids)) == len(ids) and cohort["count"] == len(ids),
            "retention cohort must contain exactly 2000 unique IDs")
    require(ids == retention_subset(examples) and cohort["ids_sha256"] == ids_digest(ids),
            "retention cohort differs from canonical official-test selection")
    wanted = set(ids)
    labels = {e["example_id"]: e for e in examples if e["example_id"] in wanted}
    require(all(labels[i]["split"] == "test" for i in ids), "retention labels must be official test")
    path = Path(args.predictions)
    artifacts = {"predictions": path, **{k: path.parent / (k + ".json") for k in ("manifest", "identity")},
                 "failures": path.parent / "failures.jsonl"}
    inputs["run"] = {k: input_provenance(p) for k, p in artifacts.items()}
    manifest = read_json(artifacts["manifest"], verify=True)
    identity = read_json(artifacts["identity"], verify=True)
    rows = read_jsonl(path, verify=True)
    failures = read_jsonl(artifacts["failures"], verify=True)
    require(manifest.get("schema") == "gn_native_eval_v2_resumable" and
            manifest.get("prediction_schema") == "normlens_pred_v1", "unsupported native schema")
    require(manifest.get("identity") == identity, "manifest/identity mismatch")
    required = {"runtime_version", "phase", "arm", "seed", "task", "split", "condition", "pins_sha256",
                "seal_a_sha256", "data_manifest_sha256", "shuffle_map_sha256",
                "adapter_export_report_sha256", "answer_letters", "expected_ids_sha256"}
    hybrid = args.arm in HYBRID_ARMS
    if hybrid:
        scoring_path = getattr(args, 'scoring_seal', None)
        require(scoring_path is not None, 'hybrid retention requires --scoring-seal')
        inputs['scoring_seal'] = input_provenance(scoring_path)
        inputs['export_report'] = validate_hybrid_identity(identity, arm=args.arm, task='normbank_retention',
            condition='normbank_retention', export_report=args.export_report,
            scoring_seal_sha256=inputs['scoring_seal']['sha256'])
        require(not inputs['export_report']['inference_adapter_identity_unverified'] or
            getattr(args, 'artifact_diagnostic', False),
            'hybrid inference adapter identity unverified; scientific-complete report refused; use --artifact-diagnostic for stored artifacts')
        require(identity['seal_a_sha256'] == seal_sha, 'runtime protocol binding mismatch')
    else:
        require(required <= identity.keys(), "incomplete provenance identity")
        require(identity["runtime_version"] == "baseline_runtime_v1" and identity["phase"] in ("b0_eval", "b1_eval") and
                identity["arm"] == args.arm and identity["task"] == "normbank_retention" and
                identity["condition"] == "normbank_retention" and identity["split"] == "test", "run identity mismatch")
        require(identity["phase"] == args.arm.lower() + "_eval", "arm/phase mismatch")
        require(identity["seal_a_sha256"] == seal_sha and identity["pins_sha256"] in seal_text,
                "runtime protocol/pins binding mismatch")
    require(identity["data_manifest_sha256"] == inputs["manifest"]["sha256"] and
            identity["answer_letters"] == list(NORMBANK_LETTERS) and identity["shuffle_map_sha256"] is None,
            "data/answer/shuffle binding mismatch")
    if args.arm == "B0":
        require(identity["seed"] is None and identity["adapter_export_report_sha256"] is None and
                args.export_report is None, "B0 seed/export mismatch")
    elif not hybrid:
        require(type(identity["seed"]) is int and args.export_report is not None, "B1 requires seed and export report")
        inputs["export_report"] = input_provenance(args.export_report)
        export = read_json(args.export_report, verify=True)
        require(identity["adapter_export_report_sha256"] == inputs["export_report"]["sha256"] and
                export.get("passed") is True and export["identity"]["arm"] == args.arm and
                export["identity"]["seed"] == identity["seed"] and
                export["provenance"]["seal_a_sha256"] == seal_sha and
                export["provenance"]["pins_sha256"] == identity["pins_sha256"], "B1 export binding mismatch")
    require(manifest.get("expected_ids") == ids and identity["expected_ids_sha256"] == ids_digest(ids),
            "prediction manifest cohort mismatch")
    require(manifest.get("complete") is True and manifest.get("expected") == len(ids) and
            manifest.get("predicted") == len(ids) and manifest.get("failed") == 0 and
            manifest.get("unaccounted") == [] and not failures, "incomplete evaluation")
    require(all(manifest.get(k + "_sha256") == inputs["run"][k]["sha256"] for k in ("predictions", "failures")),
            "artifact binding mismatch")
    require(len(rows) == len(ids) and sorted(r["example_id"] for r in rows) == sorted(ids), "prediction cohort mismatch")
    require(all(r.get("schema") == "normlens_pred_v1" and r.get("task") == "normbank_retention" and
                r.get("condition") == "normbank_retention" and r.get("arm") == args.arm and
                "seed" in r and r["seed"] == identity["seed"] and r.get("answer_letters") == list(NORMBANK_LETTERS) and
                "full_logprobs" in r and not r.get("calibrated", False) for r in rows), "prediction identity mismatch")
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), *[root / "src/grounded_norm_sft" / p for p in
               ("metrics/normlens.py", "metrics/bootstrap.py", "data/normbank.py", "constants.py", "io_utils.py", "hashing.py", "report_provenance.py")]]
    result = {"schema": "normbank_retention_exploratory_v1", "interpretation": "exploratory retention; not a primary task outcome",
              "arm": args.arm, "seed": identity["seed"], "split": "test", "condition": "normbank_retention",
              "class_names": list(NORMBANK_CLASS_NAMES), "answer_letters": list(NORMBANK_LETTERS),
              "prediction_tie_rule": "smallest class index", "summary": summarize(rows, labels),
              "identity": identity, "inputs": inputs,
              "sources": {str(p.relative_to(root)): sha256_file(p) for p in sources}}
    if hybrid and inputs['export_report']['inference_adapter_identity_unverified']:
        result['limitations'] = [INFERENCE_LIMITATION]
    write_once_json(args.out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "retention-ids", "predictions", "protocol-seal", "protocol-seal-sha256", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--arm", choices=("B0", "B1", *HYBRID_ARMS), required=True)
    parser.add_argument("--export-report")
    parser.add_argument("--artifact-diagnostic", action="store_true", help="hybrid saved-artifact diagnostic only; inference adapter identity remains unverified")
    parser.add_argument("--scoring-seal", help="required for hybrid arms, separate from the protocol seal")
    report(parser.parse_args())


if __name__ == "__main__":
    main()
