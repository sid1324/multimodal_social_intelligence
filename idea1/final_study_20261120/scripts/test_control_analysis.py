"""Integrity and direction tests for secondary controls, using synthetic data."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from analyze_reverse_control import summarize, SEEDS
from collect_source_ego_results import load_source_cell, COHORT_SHA256


class ReverseTests(unittest.TestCase):
    def setUp(self):
        self.ids = ['a_1', 'a_2', 'b_1', 'c_1']
        self.groups = {i: i.split('_')[0] for i in self.ids}
        self.runs = {(a, s): [dict(id=i, joint_correct=int(a == 'curriculum')) for i in self.ids]
                     for a in ('curriculum', 'reverse') for s in SEEDS}

    def test_direction_and_no_primary_gate(self):
        for sign in (1, -1):
            runs = copy.deepcopy(self.runs)
            if sign == -1:
                for rows in runs.values():
                    for row in rows:
                        row['joint_correct'] = 1-row['joint_correct']
            result = summarize(self.ids, self.groups, runs)
            self.assertEqual(set(result['seed_differences'].values()), {sign})
            self.assertEqual(result['bootstrap']['ci_low'], sign)
            self.assertEqual(result['bootstrap']['ci_high'], sign)
            self.assertNotIn('primary_support_criterion_passed', result)

    def test_missing_pair_and_wrong_arm(self):
        for mode in ('missing', 'wrong_arm'):
            with self.subTest(mode=mode):
                runs = copy.deepcopy(self.runs)
                if mode == 'missing':
                    del runs['reverse', 43]
                else:
                    runs['mixture', 17] = runs['reverse', 17]
                with self.assertRaises(ValueError):
                    summarize(self.ids, self.groups, runs)

    def test_malformed_predictions(self):
        for mode in ('missing', 'duplicate', 'order', 'nan', 'nonbinary', 'bool'):
            with self.subTest(mode=mode):
                runs = copy.deepcopy(self.runs)
                rows = runs['reverse', 17]
                if mode == 'missing': rows.pop()
                elif mode == 'duplicate': rows[1] = rows[0]
                elif mode == 'order': rows.reverse()
                else: rows[0]['joint_correct'] = {'nan': float('nan'), 'nonbinary': .5, 'bool': True}[mode]
                with self.assertRaises(ValueError):
                    summarize(self.ids, self.groups, runs)


class SourceCollectionTests(unittest.TestCase):
    def test_artifact_contracts(self):
        ids = [f'item{i}' for i in range(400)]
        for scenario in ('valid', 'incomplete', 'wrong_seed', 'wrong_protocol',
                         'corrupt_predictions', 'bad_hash', 'wrong_order', 'hidden_failure'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                identity = dict(protocol='h1_source_ego_local_v1', cohort='full400',
                    cohort_sha256=COHORT_SHA256, arm='normbank_only', seed=17,
                    checkpoint_sha256='fixture', training_receipt_sha256='fixture')
                if scenario == 'wrong_protocol': identity['protocol'] = 'h1_ego_local_v1'
                ordered = ids[::-1] if scenario == 'wrong_order' else ids
                pred = ''.join(json.dumps({'id': i})+'\n' for i in ordered)
                fail = '{}\n' if scenario == 'hidden_failure' else ''
                (path/'predictions.jsonl').write_text(pred)
                (path/'failures.jsonl').write_text(fail)
                manifest = dict(identity=identity, complete=scenario != 'incomplete', predicted=400,
                    failed=0, decode_failed=[], cohort_ids=ids,
                    predictions_sha256=hashlib.sha256(pred.encode()).hexdigest(),
                    failures_sha256=hashlib.sha256(fail.encode()).hexdigest())
                for name, value in [('identity.json', identity), ('manifest.json', manifest)]:
                    f = path/name
                    f.write_text(json.dumps(value))
                    f.with_name(name+'.sha256').write_text(hashlib.sha256(f.read_bytes()).hexdigest())
                if scenario == 'corrupt_predictions': (path/'predictions.jsonl').write_text('{}\n')
                if scenario == 'bad_hash': (path/'manifest.json.sha256').write_text('bad')
                if scenario == 'valid':
                    _, rows = load_source_cell(path, 'normbank_only', 17, ids)
                    self.assertEqual(len(rows), 400)
                else:
                    with self.assertRaises(ValueError):
                        load_source_cell(path, 'normbank_only', 29 if scenario == 'wrong_seed' else 17, ids)


if __name__ == '__main__':
    unittest.main()
