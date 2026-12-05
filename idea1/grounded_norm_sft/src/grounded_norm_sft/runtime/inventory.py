"""Inventory-only GPU phase (`gpu_inventory`): records the allocated node's driver/device and the
installed torch/CUDA stack, so the parent can review driver/CUDA compatibility and close the
`gpu_driver`/`cuda` pins BEFORE any model phase is launched.

Separate from the model phases: it needs the approval envelope, a single-use ledger reservation and
the Slurm identity (minimal gates in gates.check_inventory_launch), but NOT the model/runtime pins,
which it exists to inform. It never imports Transformers/PEFT, never touches model weights, data,
training or inference, and never writes pins. The installed torch is used exactly as installed:
a version mismatch or failed CUDA probe is recorded as status "incompatible" (no substitution).
Output: one write-once JSON receipt (+ SHA256 sidecar).
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from typing import Callable

NVIDIA_SMI_QUERY = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,uuid,compute_cap,pci.bus_id",
                    "--format=csv,noheader"]
FORBIDDEN_MODULES = ("transformers", "peft", "accelerate")


def _run(cmd: list[str]) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        return {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"cmd": cmd, "returncode": None, "error": f"{type(exc).__name__}: {exc}"}


def collect(expected_torch_version: str, run: Callable[[list[str]], dict] = _run) -> dict:
    """Driver/device/torch facts and a basic CUDA context probe. Never raises on incompatibility."""
    import torch

    rec: dict = {"nvidia_smi_query": run(NVIDIA_SMI_QUERY), "nvidia_smi": run(["nvidia-smi"])}
    try:
        dist_torch = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        dist_torch = None
    rec["torch"] = {"__version__": torch.__version__, "distribution_version": dist_torch,
                    "version_cuda": torch.version.cuda, "expected_version": expected_torch_version,
                    "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                    "python": sys.version}
    problems = []
    if torch.__version__ != expected_torch_version:
        problems.append(f"installed torch {torch.__version__} != expected {expected_torch_version} (no substitution)")
    if rec["nvidia_smi_query"].get("returncode") != 0:
        problems.append("nvidia-smi query failed")
    avail = bool(torch.cuda.is_available())
    rec["cuda"] = {"is_available": avail, "device_count": torch.cuda.device_count() if avail else 0}
    if not avail:
        problems.append("torch.cuda.is_available() is False")
    else:
        devs = []
        for i in range(torch.cuda.device_count()):
            pr = torch.cuda.get_device_properties(i)
            devs.append({"index": i, "name": pr.name, "total_memory": pr.total_memory,
                         "capability": list(torch.cuda.get_device_capability(i)),
                         "multi_processor_count": pr.multi_processor_count})
        rec["cuda"]["devices"] = devs
        try:  # basic context probe: allocation, kernel launch, BF16 matmul, synchronize
            x = torch.ones(1024, device="cuda")
            s = float((x * 2).sum().item())
            a = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)
            m = float((a @ a).float().mean().item())
            torch.cuda.synchronize()
            rec["cuda"]["context_probe"] = {"sum": s, "bf16_matmul_mean": m, "ok": s == 2048.0 and m == 64.0}
            if not rec["cuda"]["context_probe"]["ok"]:
                problems.append("CUDA context probe returned unexpected values")
        except Exception as exc:  # recorded as incompatibility evidence, then reported
            rec["cuda"]["context_probe"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            problems.append("CUDA context probe raised")
        if len(devs) != 1 or "H100" not in devs[0]["name"]:
            problems.append(f"expected exactly one H100, saw {[d['name'] for d in devs]}")
    loaded = [m for m in FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        problems.append(f"model-stack modules were imported during inventory: {loaded}")
    rec["model_stack_modules_imported"] = loaded
    rec["problems"] = problems
    rec["status"] = "complete" if not problems else "incompatible"
    rec["note"] = ("Inventory only: no model weights, Transformers, data, training or inference. Pins are NOT "
                   "written; the parent reviews this receipt and pins gpu_driver/cuda separately.")
    return rec


def inventory(launch_path: str) -> dict:
    from ..io_utils import write_once_json
    from ..hashing import sha256_file
    from .gates import PHASES, check_launch, load_launch
    from .ledger import load_approval, mark_started
    from .model import prepare_process_env
    from .pins import load_pins

    prepare_process_env()
    pins, pins_sha = load_pins()
    launch, launch_sha = load_launch(launch_path)
    gate = check_launch(launch, "gpu_inventory", pins, pins_sha, env=os.environ)
    auth = launch["authorization"]
    approval = load_approval(auth["approval_path"], auth["approval_sha256"], PHASES,
                             pins["psc"].get("approved_su_budget"))
    started = mark_started(approval, auth["approval_sha256"], auth["reservation_id"], "gpu_inventory",
                           launch["job"]["time_limit_minutes"], os.environ["SLURM_JOB_ID"])
    rec = collect(launch["inventory"]["expected_torch_version"])
    out = os.path.join(launch["paths"]["output_root"], f"gpu_inventory_{auth['reservation_id'][:12]}", "inventory.json")
    write_once_json(out, {**rec, "launch_sha256": launch_sha, "pins_sha256": pins_sha, "gate": gate,
                          "reservation": started, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                          "slurm_job_partition": os.environ.get("SLURM_JOB_PARTITION")})
    return {"status": rec["status"], "receipt": out, "receipt_sha256": sha256_file(out), "problems": rec["problems"]}
