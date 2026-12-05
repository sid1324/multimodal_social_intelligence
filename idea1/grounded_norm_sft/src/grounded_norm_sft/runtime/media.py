"""media_decode phase: guarded, resumable EgoNormia pre-action decode on an approved compute node.

Runs inside a Slurm job that holds one approved H100 reservation (the decode itself is CPU work;
no model is loaded). Gates run first (gates._check_media), then the reservation is marked used and
`scripts/egonormia_media.py decode_resumable` is called in-process (imported by file path; no shell
strings). Items already checkpointed are reused; the run stops starting new items before the job
deadline and reports `incomplete` without ever declaring the cohort complete.

cohort profile5: exactly the frozen profiling IDs -> a sizing/profile artifact, never production.
cohort full400: the fixed frozen 400; the production decode report is written only when every item
has a checkpoint (download/decode failures stay explicit entries; no substitution).
"""

from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path
from typing import Mapping

MEDIA_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "egonormia_media.py"


def load_media_module(path: Path = MEDIA_SCRIPT):
    """Import the media script as a module (no subprocess/shell)."""
    from ..hashing import sha256_file

    spec = importlib.util.spec_from_file_location("gn_egonormia_media", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sha256_file(path)


def media_decode(launch_path: str, env: Mapping[str, str] | None = None, clock=time.monotonic,
                 media_module=None, decoder=None, versions=None) -> dict:
    """Returns {"status": "complete" | "incomplete", ...}. `media_module`, `decoder` and `versions`
    are injection points for CPU tests only."""
    from ..io_utils import write_once_json
    from .gates import MEDIA_PHASE, PHASES, check_launch, deadline_seconds, load_launch
    from .ledger import load_approval, mark_started
    from .pins import load_pins

    env = os.environ if env is None else env
    t0 = clock()
    pins, pins_sha = load_pins()
    launch, launch_sha = load_launch(launch_path)
    gate = check_launch(launch, MEDIA_PHASE, pins, pins_sha, env=env)
    auth = launch["authorization"]
    approval = load_approval(auth["approval_path"], auth["approval_sha256"], PHASES,
                             pins["psc"].get("approved_su_budget"))
    started = mark_started(approval, auth["approval_sha256"], auth["reservation_id"], MEDIA_PHASE,
                           launch["job"]["time_limit_minutes"], env["SLURM_JOB_ID"])
    deadline = t0 + deadline_seconds(launch)
    if launch["media"].get("operation") == "normlens_rgb_reaudit":
        return _rgb_reaudit(launch, launch_sha, pins_sha, gate, started, env, t0, deadline, clock)
    if media_module is None:
        media_module, module_sha = load_media_module()
    else:
        module_sha = None
    m = launch["media"]
    report, report_path = media_module.decode_resumable(
        m["receipt_path"], m["plan_path"], m["frozen_path"], m["media_root"], m["out_dir"], cohort=m["cohort"],
        deadline=deadline, item_reserve_seconds=float(m["item_reserve_seconds"]), clock=clock, decoder=decoder,
        versions=versions, decoder_receipt_sha256=m["decoder_receipt_sha256"])
    complete = report["kind"] in ("decode_report", "decode_profile_report")
    run = {"phase": MEDIA_PHASE, "cohort": m["cohort"], "status": "complete" if complete else "incomplete",
           "report_kind": report["kind"], "report_path": str(report_path), "launch_sha256": launch_sha,
           "pins_sha256": pins_sha, "media_script_sha256": module_sha, "gate": gate, "reservation": started,
           "slurm_job_id": env.get("SLURM_JOB_ID"), "elapsed_seconds": round(clock() - t0, 3),
           "production": report["kind"] == "decode_report",
           "note": "profile5 is a sizing artifact; only a complete full400 decode_report feeds the A2.7 overlap"}
    out = Path(m["out_dir"]) / f"media_decode_run_{auth['reservation_id'][:12]}.json"
    write_once_json(out, run)
    return {**run, "run_receipt": str(out)}


def _rgb_reaudit(launch, launch_sha, pins_sha, gate, started, env, t0, deadline, clock):
    """Run the existing read-only RGB comparison, bounded by the usable job time."""
    import signal
    from ..data.prepare import compare_legacy, PreparationBlocked
    from ..io_utils import write_once_json
    from .gates import rgb_decoder_identity

    m = launch["media"]
    identity = rgb_decoder_identity(m["decoder_receipt_path"])
    run = {"phase": "media_decode", "operation": "normlens_rgb_reaudit", "status": "incomplete",
           "launch_sha256": launch_sha, "pins_sha256": pins_sha, "gate": gate, "reservation": started,
           "slurm_job_id": env.get("SLURM_JOB_ID"), "decoder": identity,
           "decoder_receipt_sha256": m["decoder_receipt_sha256"], "production": False}

    def timed_out(signum, frame):
        raise TimeoutError("RGB reaudit reached the usable time cap")

    previous = signal.signal(signal.SIGALRM, timed_out)
    try:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError("RGB reaudit reached the usable time cap")
        signal.setitimer(signal.ITIMER_REAL, remaining)
        report = compare_legacy(m["dataset_dir"], m["legacy_path"], m["out_dir"], 1742)
        run.update(report_path=str(Path(m["out_dir"]) / "legacy_comparison.json"),
                   blocked=report["blocked"], report_decoder=report["decoder"])
        if report["decoder"] != identity:
            run["reason"] = "comparison decoder identity differs from launch gate"
        elif report["blocked"]:
            run["reason"] = "legacy RGB/example identity comparison blocked"
        else:
            run["status"] = "complete"
    except (TimeoutError, PreparationBlocked) as exc:
        run["reason"] = str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    run["elapsed_seconds"] = round(clock() - t0, 3)
    out = Path(m["out_dir"]).parent / ("normlens_rgb_reaudit_run_" +
          launch["authorization"]["reservation_id"][:12] + ".json")
    write_once_json(out, run)
    return {**run, "run_receipt": str(out)}
