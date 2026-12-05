"""Freeze four measured roles before any new comparison training."""
import json
from pathlib import Path
from paired_parallel_run_v2 import S, O, sha, save, validate_plan, remaining_budget, job_state


def main():
    if (O / 'plan.json').exists():
        raise ValueError('Comparison already frozen')
    for job in ['24516125', '24516940', '24443179']:
        state = job_state(job)
        if state is None or state[1:3] != ['COMPLETED', '0:0']:
            raise ValueError('Profile job not successfully terminal: ' + job)
    profile_root = S/'runs/paired_integration_native_acceptance_a10040_24439997/seed17/profiles'
    definitions = [('B1', 'B1', 'paired_train_matched', profile_root, '24516940'),
        ('HT_paired', 'H-T', 'paired_train_matched', profile_root, '24516125'),
        ('HR_paired', 'H-R', 'paired_train_matched', profile_root, '24516940'),
        ('HT_original', 'H-T', 'train_matched',
         S/'runs/matched_native_acceptance_a10040_24439997/seed17/profiles', '24443179')]
    roles = []
    for name, arm, runner, root, job in definitions:
        candidates = list(root.glob(arm+'_*/profile.json'))
        if len(candidates) != 1:
            raise ValueError('Ambiguous/missing completed profile: ' + name)
        path = candidates[0]
        measurement = json.loads(path.read_text())
        if measurement['training_runner_sha256'] != sha(S/'scripts'/(runner+'.py')):
            raise ValueError('Measured runner changed')
        if runner == 'paired_train_matched':
            config_path = S/'runs/paired_profile_configs'/('native_acceptance_a10040_24439997_'+arm+'_'+job+'.json')
            config = json.loads(config_path.read_text())
            if measurement['paired_grounding'] != config['paired_grounding']:
                raise ValueError('Profile auxiliary differs from launch')
        destination = O/'role_profiles'/(name+'.json')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as f:
            f.write(path.read_bytes())
        roles.append({'name':name, 'arm':arm, 'runner':runner,
            'profile':{'path':str(destination), 'sha256':sha(destination)},
            'profile_original_path':str(path), 'profile_job':job})
    plan = {'schema':'paired_parallel_comparison_v1', 'seed':17,
        'deadline_utc':'2026-11-25T19:42:27+00:00', 'inference_cutoff_utc':'2026-11-25T16:42:27+00:00',
        'orchestrator_sha256':sha(S/'scripts/paired_parallel_run_v2.py'), 'roles':roles,
        'launch_files':{str(p):sha(p) for p in [S/'scripts/paired_parallel_controller_v2.py',
            S/'scripts/paired_parallel_prepare_v2.py', O/'node.sh', O/'wave.sbatch']},
        'lanes':{r['name']:[r['name']] for r in roles},
        'allocation':'One interactive job, one A100 node, one isolated GPU per role; resumable one-hour waves',
        'native_summary':str(S/'runs/native_acceptance_a10040_24439997/summary.json'),
        'input_acceptance':str(S/'audit/input_acceptance_24439952.json'),
        'scientific_scope':'Exploratory fixed-weight paired auxiliary, original261updates/eta.5/devselection; B1 and originalHT retrained on matched A100 tier. No fresh-test, seed-robustness or novelty claim.',
        'controls':'Compare HT_paired against B1, HT_original and HR_paired; original L40S results remain separate.',
        'training_admission':'Real profiles, source/input/runtime/initialization equality, full native acceptance and auxiliary exact gradient/replay evidence; strict measured four-lane budget with25% margin and3h reserve.',
        'failure_policy':'Preserve errors; no automatic retry of failed allocations; resume only intentional successful pauses with complete checkpoint verification.'}
    validate_plan(plan)
    budget = remaining_budget(plan)
    save(O/'prospective_budget.json', budget)
    if not budget['fits']:
        raise ValueError('Four-role measured parallel comparison does not fit remaining window')
    for role in plan['roles']:
        role.pop('measurement', None)
    save(O/'plan.json', plan)
    print(json.dumps({'status':'four_role_plan_frozen','plan_sha256':sha(O/'plan.json'),'budget':budget}))


if __name__ == '__main__':
    main()
