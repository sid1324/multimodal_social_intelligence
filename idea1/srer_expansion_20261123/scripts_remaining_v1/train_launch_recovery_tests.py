"""CPU checks for shared profile publication and terminal job admission."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from train_launch_prepare_recovery import shared_merge, terminal_job

class LaunchTests(unittest.TestCase):
    def test_local_remap_preserves_hashes_and_original_config(self):
        from train_remap_inputs import remap
        from train_contract import sha
        with tempfile.TemporaryDirectory() as folder:
            local=Path(folder)
            (local/'normlens_images').mkdir()
            config={'data':{'normlens_image_dir':'old', 'normlens_manifest':'fixed'},
                    'recipe':{'eta':.5,'total_updates':261}}
            for key in ['train_cache','dev_cache']:
                path=local/'recovered'/key/'index.json'
                path.parent.mkdir(parents=True)
                (path.parent/'records').mkdir()
                path.write_text('{}')
                config[key]={'path':f'recovered/{key}/index.json','sha256':sha(path)}
            result=remap(config,local)
            self.assertEqual(config['data']['normlens_image_dir'],'old')
            self.assertEqual(result['recipe'],config['recipe'])
            self.assertEqual(result['data']['normlens_manifest'],'fixed')
            self.assertEqual(result['train_cache']['sha256'],config['train_cache']['sha256'])
            (local/'recovered/train_cache/index.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'index differs'):remap(config,local)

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
            with self.subTest(output=output), patch('train_launch_prepare_recovery.subprocess.run',
                    return_value=SimpleNamespace(stdout=output)):
                if accepted:
                    self.assertEqual(terminal_job('12',True)[1],'COMPLETED')
                else:
                    with self.assertRaises(ValueError):terminal_job('12',True)
        with patch('train_launch_prepare_recovery.subprocess.run',
                   return_value=SimpleNamespace(stdout='12_0|TIMEOUT|0:0|\n')):
            self.assertEqual(terminal_job('12_0')[1],'TIMEOUT')

if __name__=='__main__':unittest.main()
