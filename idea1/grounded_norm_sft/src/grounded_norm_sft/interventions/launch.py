"""Hybrid-only rendering and accounting; never submits jobs or creates approvals.

Run ``python -m grounded_norm_sft.interventions.launch --help``. Existing immutable
approval identities and their cumulative ledger remain authoritative.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shlex
import sys

from ..hashing import sha256_file
from ..io_utils import write_once_bytes, write_once_json
from ..runtime import ledger
from ..runtime.errors import GateError
from ..runtime.gates import PHASES as BASELINE_PHASES, is_placeholder, load_launch
from ..runtime.pins import load_pins
from ..runtime.source_snapshot import verify_source_snapshot
from .gates import PHASES, check_launch
from . import approval as hybrid_approval

PHASE_COMMAND = dict(hybrid_cache='cache', hybrid_potency='potency', hybrid_train='train',
                     hybrid_c2='c2', hybrid_export='export', hybrid_eval='eval', hybrid_profile_preseal='profile-preseal')


def read_approval(path, expected_sha256=None):
    """Read the same envelope/ledger used by baseline jobs; never reset or fork it."""
    pins, _ = load_pins()
    sha = expected_sha256 or sha256_file(path)
    approval = hybrid_approval.load_approval(path, sha, BASELINE_PHASES + PHASES,
                                    pins['psc'].get('approved_su_budget'))
    if not (ledger.is_v2(approval) or ledger.is_v3(approval)):
        raise GateError(['GATE approval: hybrid compute requires v2/v3 single-GPU/six-hour enforcement'])
    return approval, sha


def render_script(launch, launch_path):
    job, paths, auth = launch['job'], launch['paths'], launch['authorization']
    from .export_lineage import execution_root
    if launch['phase']=='hybrid_eval':
        from .eval_lineage import execution_root
    command = [paths['python'], '-m', 'grounded_norm_sft.interventions',
               PHASE_COMMAND[launch['phase']], '--launch', str(launch_path)]
    if launch['phase'] in ('hybrid_train', 'hybrid_c2') and launch.get('resume') is True:
        command.append('--resume')
    minutes = job['time_limit_minutes']
    aggregate = launch.get('queue_policy') == 'held_afterok_root_release'
    return '\n'.join([
        '#!/bin/bash', f"#SBATCH --account={job['account']}",
        f"#SBATCH --partition={job['partition']}", f"#SBATCH --gres={job['gres']}",
        f'#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00',
        f"#SBATCH --job-name=gn-{launch['phase']}",
        *(['#SBATCH --hold'] if aggregate else []),
        *([f"#SBATCH --dependency={'afterok' if aggregate else 'afterany'}:{auth['after_job']}"] if auth.get('after_job') else []),
        'set -euo pipefail', f"cd {shlex.quote(job['remote_root'])}",
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH='
        + shlex.quote(str(Path(execution_root(launch)) / 'src')),
        ' '.join(shlex.quote(str(arg)) for arg in command), '',
    ])


def render_job(template_path, out_dir, approval_path=None, after_job=None, code_root=None):
    template, _ = load_launch(template_path)
    phase = template.get('phase')
    if phase not in PHASE_COMMAND:
        raise GateError(['GATE phase: explicit supported hybrid phase required'])
    auth, paths = template.get('authorization'), template.get('paths')
    if not isinstance(auth, dict) or not isinstance(paths, dict):
        raise GateError(['GATE launch: authorization and paths objects required'])
    if not is_placeholder(auth.get('reservation_id')):
        raise GateError(['GATE reservation: use an unreserved template for every attempt'])
    if approval_path is not None:
        path = Path(approval_path).resolve()
        sha = sha256_file(path)
        if not is_placeholder(auth.get('approval_sha256')):
            if auth['approval_sha256'] != sha or Path(auth.get('approval_path', '')).resolve() != path:
                raise GateError(['GATE approval: explicit approval differs from existing template binding'])
        auth.update(approval_path=str(path), approval_sha256=sha)
    if is_placeholder(auth.get('approval_path')) or is_placeholder(auth.get('approval_sha256')):
        raise GateError(['GATE approval: existing explicitly approved hybrid envelope path/SHA256 required'])
    if after_job is not None:
        if auth.get('after_job') not in (None, after_job):
            raise GateError(['GATE queue: explicit predecessor differs from template binding'])
        auth['after_job'] = after_job
    if code_root is not None:
        digest = verify_source_snapshot(code_root)
        manifest_sha = sha256_file(Path(code_root) / 'SHA256SUMS')
        for existing, proposed in ((paths.get('code_root'), code_root),
                                   (auth.get('source_snapshot_sha256'), digest),
                                   (auth.get('source_manifest_sha256'), manifest_sha)):
            if not is_placeholder(existing) and existing != proposed:
                raise GateError(['GATE source snapshot: explicit release differs from template binding'])
        paths['code_root'] = code_root
        auth.update(source_snapshot_sha256=digest, source_manifest_sha256=manifest_sha)
    if is_placeholder(paths.get('python')) or not Path(paths['python']).is_absolute():
        raise GateError(['GATE paths: absolute pinned-environment python interpreter required'])
    check_launch(template, phase, env=None, require_reservation=False)
    approval, sha = read_approval(auth['approval_path'], auth['approval_sha256'])
    event = hybrid_approval.reserve(approval, sha, phase, template['job']['time_limit_minutes'],
                           note=f'hybrid template {template_path}', after_job=auth.get('after_job'))
    rid = event['reservation_id']
    launch = copy.deepcopy(template)
    if ledger.is_v3(approval):
        launch['queue_policy'] = 'held_afterok_root_release'
    launch['authorization']['reservation_id'] = rid
    out = Path(out_dir).resolve()
    launch_path = out / f'launch_{phase}_{rid[:12]}.json'
    script_path = out / f'job_{phase}_{rid[:12]}.sbatch'
    try:
        write_once_json(launch_path, launch)
        final, _ = load_launch(launch_path)
        check_launch(final, phase, env=None)
        write_once_bytes(script_path, render_script(final, launch_path).encode())
    except Exception:
        ledger.settle(approval, sha, rid, 0.0, 'hybrid rendering failed; never submitted')
        raise
    return dict(launch=str(launch_path), script=str(script_path), reservation=event, submitted=False,
                note='rendered only; submission is a separate human/root action')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    render = commands.add_parser('render-job')
    render.add_argument('--template', required=True)
    render.add_argument('--out-dir', required=True)
    render.add_argument('--approval')
    render.add_argument('--after-job')
    render.add_argument('--code-root')
    for name in ('approval', 'ledger-summary', 'record-submission', 'reconcile', 'settle'):
        command = commands.add_parser(name)
        command.add_argument('--approval', required=True)
        if name in ('record-submission', 'reconcile', 'settle'):
            command.add_argument('--reservation', required=True)
        if name in ('record-submission', 'reconcile'):
            command.add_argument('--job-id', required=True)
        if name == 'reconcile':
            command.add_argument('--elapsed-seconds', required=True, type=int)
            command.add_argument('--alloc-gpus', required=True, type=int)
        if name == 'settle':
            command.add_argument('--consumed-su', required=True, type=float)
        if name in ('reconcile', 'settle'):
            command.add_argument('--source', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'render-job':
            result = render_job(args.template, args.out_dir, args.approval, args.after_job, args.code_root)
        else:
            approval, sha = read_approval(args.approval)
            if args.command == 'approval':
                result = dict(approval=approval, approval_sha256=sha)
            elif args.command == 'ledger-summary':
                result = hybrid_approval.cumulative_accounting(approval, sha)
                result.update(approval_id=approval['approval_id'], approval_sha256=sha,
                              total_su=approval['total_su'], remaining_su=approval['total_su']-result['committed_total'])
            elif args.command == 'record-submission':
                result = ledger.record_submission(approval, sha, args.reservation, args.job_id)
            elif args.command == 'reconcile':
                result = ledger.reconcile(approval, sha, args.reservation, args.job_id,
                                          args.elapsed_seconds, args.alloc_gpus, args.source)
            else:
                result = ledger.settle(approval, sha, args.reservation, args.consumed_su, args.source)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (GateError, OSError, ValueError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
