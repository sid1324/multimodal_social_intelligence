"""Launcher: reserve SU in the ledger for one job attempt and render a guarded sbatch script.

Never submits anything to Slurm. Flow: gate-check the launch template (everything except the
reservation) -> atomic ledger reservation within the user's approval envelope -> write the final
write-once launch file carrying the reservation id -> full gate re-check -> write-once script.
If the re-check fails the reservation is settled at 0 SU so it cannot be reused.
"""

from __future__ import annotations

import copy
import shlex
from pathlib import Path

from ..hashing import sha256_file
from ..io_utils import write_once_bytes, write_once_json
from .errors import GateError
from .gates import check_launch, is_placeholder, load_launch
from .ledger import is_v3, load_approval, reserve, settle
from .pins import load_pins

PHASE_COMMAND = {"gpu_inventory": "inventory", "media_decode": "media-decode", "gpu_profile_preseal": "profile",
                 "b0_eval": "evaluate", "b1_eval": "evaluate", "b1_train": "train", "export_verify": "export-verify",
                 "ego_profile_preseal": "ego", "ego_eval": "ego"}


def render_script(launch: dict, launch_path: str) -> str:
    j, paths = launch["job"], launch["paths"]
    minutes = int(j["time_limit_minutes"])
    aggregate = launch.get("queue_policy") == "held_afterok_root_release"
    command = ("ego-generation-diagnostic" if launch.get("ego", {}).get("diagnostic_protocol") is not None
               else PHASE_COMMAND[launch["phase"]])
    cmd = [paths["python"], "-m", "grounded_norm_sft.runtime", command, "--launch", launch_path]
    if launch["phase"] == "b1_train" and launch.get("resume") is True:
        cmd.append("--resume")
    return "\n".join([
        "#!/bin/bash",
        f"#SBATCH --account={j['account']}",
        f"#SBATCH --partition={j['partition']}",
        f"#SBATCH --gres={j['gres']}",
        f"#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00",
        f"#SBATCH --job-name=gn-{launch['phase']}",
        *(["#SBATCH --hold"] if aggregate else []),
        *([f"#SBATCH --dependency={'afterok' if aggregate else 'afterany'}:{launch['authorization']['after_job']}"] if launch["authorization"].get("after_job") else []),
        "set -euo pipefail",
        f"cd {shlex.quote(j['remote_root'])}",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=" + shlex.quote(str(Path(paths["code_root"]) / "src") if paths.get("code_root") else "src"),
        " ".join(shlex.quote(x) for x in cmd),
        "",
    ])


def render_job(template_path: str, out_dir: str, approval_path: str | None = None, after_job: str | None = None, code_root: str | None = None) -> dict:
    pins, pins_sha = load_pins()
    template, _ = load_launch(template_path)
    if approval_path is not None:
        path = Path(approval_path).resolve()
        if not path.is_file():
            raise GateError([f"GATE approval: {path} does not exist"])
        sha = sha256_file(path)
        auth = template.get("authorization")
        if not isinstance(auth, dict):
            raise GateError(["GATE authorization: approval binding requires authorization"])
        existing_sha = auth.get("approval_sha256")
        if not is_placeholder(existing_sha):
            existing_path = auth.get("approval_path")
            if existing_sha != sha or not isinstance(existing_path, str) or Path(existing_path).resolve() != path:
                raise GateError(["GATE approval: explicit approval differs from existing template binding"])
        auth["approval_path"] = str(path)
        auth["approval_sha256"] = sha
    if after_job is not None:
        template.setdefault("authorization", {})["after_job"] = after_job
    if code_root is not None:
        from .source_snapshot import verify_source_snapshot

        template["authorization"]["source_snapshot_sha256"] = verify_source_snapshot(code_root)
        template["paths"]["code_root"] = code_root
        template["authorization"]["source_manifest_sha256"] = sha256_file(Path(code_root) / "SHA256SUMS")
    phase = template.get("phase")
    if is_placeholder((template.get("paths") or {}).get("python")):
        raise GateError(["GATE paths: python (interpreter of the pinned runtime environment) missing"])
    check_launch(template, phase, pins, pins_sha, env=None, require_reservation=False)
    auth = template["authorization"]
    approval = load_approval(auth["approval_path"], auth["approval_sha256"], tuple(PHASE_COMMAND),
                             pins["psc"].get("approved_su_budget"))
    if is_v3(approval):
        template["queue_policy"] = "held_afterok_root_release"
    event = reserve(approval, auth["approval_sha256"], phase, template["job"]["time_limit_minutes"],
                    note=f"template {template_path}", after_job=auth.get("after_job"))
    rid = event["reservation_id"]
    launch = copy.deepcopy(template)
    launch["authorization"]["reservation_id"] = rid
    out = Path(out_dir)
    launch_path = out / f"launch_{phase}_{rid[:12]}.json"
    write_once_json(launch_path, launch)
    try:
        final, _ = load_launch(launch_path)
        check_launch(final, phase, pins, pins_sha, env=None)
    except GateError:
        settle(approval, auth["approval_sha256"], rid, 0.0, "render re-check failed; never submitted")
        raise
    script_path = out / f"job_{phase}_{rid[:12]}.sbatch"
    write_once_bytes(script_path, render_script(final, str(launch_path)).encode())
    return {"launch": str(launch_path), "script": str(script_path), "reservation": event, "submitted": False,
            "note": "rendered only; submission is a separate human/root action"}
