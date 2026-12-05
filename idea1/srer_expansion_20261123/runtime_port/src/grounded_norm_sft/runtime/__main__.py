"""python -m grounded_norm_sft.runtime COMMAND (independent of the package-level CLI).

CPU / no-model commands (no authorization needed):
  gates             --launch L [--no-env] [--no-files]   dry-run the launch gates for its phase
  pins              [--model-dir D] [--processor-dir P]  verify installed runtime and local files
  lora-expectation                                       LoRA count derived from the pinned config
  verify-processor  --processor-dir D --image I --action A --example-id ID [--out F]
                    [--allow-unpinned-transformers]      processor-only boundary check, no weights
Launcher / ledger commands (never submit Slurm jobs):
  approval-instantiate --template T --out A              write the immutable v2 envelope (records the user
                                                         approval receipt sha256; write-once)
  render-job        --template T --out-dir D [--approval A]             reserve SU in the approval envelope's ledger,
                                                         write final launch + sbatch script (unsubmitted)
  reconcile         --approval A --reservation R --job-id J --elapsed-seconds S --alloc-gpus G --source S
                                                         settle from scheduler accounting (sacct ElapsedRaw)
  settle            --approval A --reservation R --consumed-su X --source S
  ledger-summary    --approval A
Media decode (CPU decoder on the compute node of one approved H100 reservation; no model):
  media-decode      --launch L          resumable profile5/full400 decode; exit 4 if stopped before done
GPU inventory (minimal gates: approval, reservation, Slurm identity; NOT model pins; no model stack):
  inventory         --launch L          driver/device/torch/CUDA receipt; never writes pins
GPU commands (gates are evaluated first; refusal happens before any model load):
  profile           --launch L          pre-seal synthetic/train-only complete-update profiling
  train             --launch L [--resume]
  evaluate          --launch L          B0 or B1 native evaluation (B1 needs a verified export)
  export-verify     --launch L          export selected adapters + two fresh-reload checks
  ego               --launch L          EgoNormia native generation (ego_profile_preseal: first 5, no
                                        accuracy; ego_eval: sealed B0/B1 full400 or diag32); resumable
  ego-generation-diagnostic --launch L    explicit ego_eval/diag32 frozen protocol; reuses primary256,
                                        adds cap512-only + concise256-only; diagnostic schema only
Exit codes: 0 ok, 2 gate/arm refusal, 3 paused at time cap (resume), 4 incomplete eval/profile,
5 inventory recorded an incompatibility, 1 other.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def cmd_gates(a) -> int:
    from .gates import check_launch, load_launch
    from .pins import load_pins

    pins, pins_sha = load_pins()
    launch, _ = load_launch(a.launch)
    _print(check_launch(launch, launch.get("phase"), pins, pins_sha, env=None if a.no_env else os.environ,
                        check_files=not a.no_files, require_reservation=not a.no_reservation))
    return 0


def cmd_pins(a) -> int:
    from .pins import load_pins, open_pin_gates, verify_model_dir, verify_processor_dir, verify_transformers

    pins, pins_sha = load_pins()
    out: dict = {"pins_sha256": pins_sha, "open_pin_gates": open_pin_gates(pins)}
    try:
        out["transformers"] = verify_transformers(pins)
    except Exception as exc:  # report every check, then fail
        out["transformers_error"] = str(exc)
    if a.model_dir:
        try:
            out["model_dir"] = verify_model_dir(pins, a.model_dir)
        except Exception as exc:
            out["model_dir_error"] = str(exc)
    if a.processor_dir:
        try:
            out["processor_dir"] = verify_processor_dir(pins, a.processor_dir, require_pin=False)
        except Exception as exc:
            out["processor_dir_error"] = str(exc)
    _print(out)
    return 1 if any(k.endswith("_error") for k in out) else 0


def cmd_lora(a) -> int:
    from .lora import expected_target_names, production_expectation
    from .pins import load_pins, receipt_config

    pins, _ = load_pins()
    counts = production_expectation(receipt_config(pins))
    _print({**counts, "target_modules": len(expected_target_names()), "note": "derived from the pinned config; "
            "the loaded-model inventory is asserted separately at runtime"})
    return 0


def cmd_verify_processor(a) -> int:
    from ..io_utils import write_once_json
    from .pins import load_pins
    from .processor_check import verify_processor

    pins, _ = load_pins()
    report = verify_processor(a.processor_dir, a.image, a.action, a.example_id, pins,
                              allow_unpinned_transformers=a.allow_unpinned_transformers)
    if a.out:
        write_once_json(a.out, report)
    _print(report)
    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m grounded_norm_sft.runtime", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gates")
    g.add_argument("--launch", required=True)
    g.add_argument("--no-env", action="store_true", help="skip Slurm environment checks (pre-flight only)")
    g.add_argument("--no-files", action="store_true", help="skip file existence/hash checks (pre-flight only)")
    g.add_argument("--no-reservation", action="store_true", help="template pre-flight before render-job reserves")
    pp = sub.add_parser("pins")
    pp.add_argument("--model-dir")
    pp.add_argument("--processor-dir")
    sub.add_parser("lora-expectation")
    vp = sub.add_parser("verify-processor")
    vp.add_argument("--processor-dir", required=True)
    vp.add_argument("--image", required=True)
    vp.add_argument("--action", required=True)
    vp.add_argument("--example-id", required=True)
    vp.add_argument("--out")
    vp.add_argument("--allow-unpinned-transformers", action="store_true")
    rj = sub.add_parser("render-job")
    rj.add_argument("--template", required=True)
    rj.add_argument("--out-dir", required=True)
    rj.add_argument("--approval", help="bind the existing approval envelope path and derived SHA256")
    rj.add_argument("--after-job", help="recorded Slurm chain tail; render afterany dependency")
    rj.add_argument("--code-root", help="verified immutable approvedroot/releases/<archive SHA256>")
    rs = sub.add_parser("record-submission")
    rs.add_argument("--approval", required=True)
    rs.add_argument("--reservation", required=True)
    rs.add_argument("--job-id", required=True)
    se = sub.add_parser("settle")
    se.add_argument("--approval", required=True)
    se.add_argument("--reservation", required=True)
    se.add_argument("--consumed-su", required=True, type=float)
    se.add_argument("--source", required=True)
    ls = sub.add_parser("ledger-summary")
    ls.add_argument("--approval", required=True)
    ai = sub.add_parser("approval-instantiate")
    ai.add_argument("--template", required=True)
    ai.add_argument("--out", required=True)
    rc = sub.add_parser("reconcile")
    rc.add_argument("--approval", required=True)
    rc.add_argument("--reservation", required=True)
    rc.add_argument("--job-id", required=True)
    rc.add_argument("--elapsed-seconds", required=True, type=int, help="sacct ElapsedRaw")
    rc.add_argument("--alloc-gpus", required=True, type=int, help="allocated GPUs from sacct AllocTRES (0 or 1)")
    rc.add_argument("--source", required=True, help="the sacct command/output reference used")
    for name in ("inventory", "media-decode", "profile", "train", "evaluate", "export-verify", "ego", "ego-generation-diagnostic"):
        sp = sub.add_parser(name)
        sp.add_argument("--launch", required=True)
        if name == "train":
            sp.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)

    from .errors import GateError

    try:
        if a.cmd == "gates":
            return cmd_gates(a)
        if a.cmd == "pins":
            return cmd_pins(a)
        if a.cmd == "lora-expectation":
            return cmd_lora(a)
        if a.cmd == "verify-processor":
            return cmd_verify_processor(a)
        if a.cmd == "render-job":
            from .launcher import render_job

            _print(render_job(a.template, a.out_dir, a.approval, a.after_job, a.code_root))
            return 0
        if a.cmd == "approval-instantiate":
            from .gates import PHASES
            from .ledger import instantiate_approval

            env, sha = instantiate_approval(a.template, a.out, PHASES)
            _print({"approval_path": a.out, "approval_sha256": sha, "approval_id": env["approval_id"],
                    "total_su": env["total_su"], "source_approval": env["source_approval"]})
            return 0
        if a.cmd in ("settle", "ledger-summary", "reconcile", "record-submission"):
            from ..hashing import sha256_file
            from .gates import PHASES
            from .ledger import ledger_accounting, load_approval, reconcile, settle, record_submission
            from .pins import load_pins

            pins, _ = load_pins()
            sha = sha256_file(a.approval)
            approval = load_approval(a.approval, sha, PHASES, pins["psc"].get("approved_su_budget"))
            if a.cmd == "record-submission":
                _print(record_submission(approval, sha, a.reservation, a.job_id))
            elif a.cmd == "settle":
                _print(settle(approval, sha, a.reservation, a.consumed_su, a.source))
            elif a.cmd == "reconcile":
                _print(reconcile(approval, sha, a.reservation, a.job_id, a.elapsed_seconds, a.alloc_gpus, a.source))
            else:
                acct = ledger_accounting(approval, sha)
                _print({"approval_id": approval["approval_id"], "approval_sha256": sha, "total_su": approval["total_su"],
                        "committed_total": acct["committed_total"],
                        "remaining_su": approval["total_su"] - acct["committed_total"],
                        "committed_by_phase": acct["committed_by_phase"], "reservations": len(acct["reservations"]),
                        "open_reservations": acct["open_reservations"], "over_reservation": acct["over_reservation"]})
            return 0
        if a.cmd == "inventory":
            from .inventory import inventory

            res = inventory(a.launch)
            _print(res)
            return 0 if res["status"] == "complete" else 5
        if a.cmd == "media-decode":
            from .media import media_decode

            res = media_decode(a.launch)
            _print(res)
            return 0 if res["status"] == "complete" else 4
        from . import runner

        if a.cmd == "profile":
            res = runner.profile(a.launch)
        elif a.cmd == "train":
            res = runner.train(a.launch, resume=a.resume)
        elif a.cmd == "evaluate":
            res = runner.evaluate(a.launch)
        elif a.cmd == "ego-generation-diagnostic":
            from .ego_generation_diagnostic import ego_generation_diagnostic

            res = ego_generation_diagnostic(a.launch)
        elif a.cmd == "ego":
            from .ego import ego

            res = ego(a.launch)
        else:
            res = runner.export_verify(a.launch)
        _print(res)
        return {"paused": 3, "incomplete": 4}.get(res.get("status"), 0)
    except GateError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
