"""Isolated hybrid CLI; importing help never loads pretrained weights."""
import argparse
import json
import sys
from ..runtime.errors import GateError


def main(argv=None):
    parser = argparse.ArgumentParser(description='Frozen hybrid cache, potency, training and C2; no approval is implied.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'check-launch', 'cache', 'potency'):
        p = commands.add_parser(name)
        p.add_argument('--launch', required=True)
    p = commands.add_parser('profile-preseal', help='bounded train-only update measurements; explicit hybrid_profile_preseal authority, no Seal B')
    p.add_argument('--launch', required=True)
    p = commands.add_parser('tiny-fixture', help='CPU random tiny native cache/resume/cohort-DEFER, no pretrained weights')
    p.add_argument('--output', required=True)
    p.add_argument('--fixture-mode', action='store_true', required=True)
    p = commands.add_parser('tiny-training-fixture', help='CPU random native train/resume+C2; no production authority')
    p.add_argument('--output', required=True)
    p.add_argument('--fixture-mode', action='store_true', required=True)
    for name in ('train', 'c2', 'export', 'eval'):
        p = commands.add_parser(name, help='requires explicit hybrid phase and evidence-bound Seal B')
        p.add_argument('--launch', required=True)
        if name in ('train', 'c2'):
            p.add_argument('--resume', action='store_true')
    p = commands.add_parser('tiny-profile-fixture', help='CPU complete-update preseal profile; no production authority')
    p.add_argument('--output', required=True)
    p.add_argument('--fixture-mode', action='store_true', required=True)
    p = commands.add_parser('tiny-export-fixture', help='CPU random train/resume+C2 and two isolated native exports')
    p.add_argument('--output', required=True)
    p.add_argument('--fixture-mode', action='store_true', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'tiny-profile-fixture':
            from .profiling import run_fixture
            result = run_fixture(args.output)
        elif args.command == 'tiny-export-fixture':
            from .export_fixture import run
            result = run(args.output)
        elif args.command == 'inspect':
            from ..runtime.gates import load_launch
            launch, sha = load_launch(args.launch)
            result = dict(launch_sha256=sha, phase=launch.get('phase'), schema=launch.get('schema'),
                          authorization_checked=False, intervention_training_allowed=False)
        elif args.command == 'tiny-training-fixture':
            from .fixture import run_training
            result = run_training(args.output)
        elif args.command == 'tiny-fixture':
            from .fixture import run
            result = run(args.output)
        else:
            from .pipeline import execute
            result = execute(args.launch, args.command, resume=getattr(args, 'resume', False))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except GateError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        from .pipeline import BudgetExpired
        if not isinstance(exc, BudgetExpired):
            raise
        print(json.dumps(dict(status='INCOMPLETE', reason=str(exc), intervention_training_allowed=False)), file=sys.stderr)
        return 4
    except (GateError, ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
