"""CPU checks for shared profile publication and terminal job admission."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from train_launch_prepare_three import shared_merge, terminal_job

class LaunchTests(unittest.TestCase):
    def test_atomic_publication_identical_across_arms_and_rejects_rebinding(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            paths=[]
            for arm in ['B1','H-T','H-R']:
                data={'status':'passed_disposable_arm_profile','scientific_trained_artifact':False,
                      'complete_updates':2,'worst_window_passed':True,'arm':arm,
                      'adapter_init_sha256':'init', **{k:'digest' for k in
                      ['port_source_sha256','port_pins_sha256','input_acceptance_sha256',
                       'input_contract_sha256','training_runner_sha256']}}
                path=root/(arm+'.json'); path.write_text(json.dumps(data)); paths.append(path)
            destination=root/'shared.json'
            shared_merge(paths,destination)
            first=destination.read_bytes()
            shared_merge(paths,destination)
            self.assertEqual(first,destination.read_bytes())
            changed=json.loads(paths[0].read_text()); changed['max_update_seconds']=4
            paths[0].write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'refusing rebinding'):
                shared_merge(paths,destination)

    def test_terminal_guard(self):
        for output, accepted in [('12|RUNNING|0:0|\n',False),('12|FAILED|1:0|\n',False),
                                 ('12|COMPLETED|0:0|\n',True),('',False)]:
            with self.subTest(output=output), patch('train_launch_prepare_three.subprocess.run',
                    return_value=SimpleNamespace(stdout=output)):
                if accepted:
                    self.assertEqual(terminal_job('12',True)[1],'COMPLETED')
                else:
                    with self.assertRaises(ValueError):terminal_job('12',True)
        with patch('train_launch_prepare_three.subprocess.run',
                   return_value=SimpleNamespace(stdout='12_0|TIMEOUT|0:0|\n')):
            self.assertEqual(terminal_job('12_0')[1],'TIMEOUT')

if __name__=='__main__':unittest.main()
