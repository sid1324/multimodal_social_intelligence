import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
from train_contract import sha
from train_remaining_work import verified_completed

class Tests(unittest.TestCase):
    def fixture(self,root,arms):
        (root/'scripts').mkdir()
        (root/'scripts/transfer_evaluate.py').write_text('verifier')
        config={'budget':{'planned_arms':['B1','H-T','H-R']},'output_root':str(root/'matched'),
            'port_root':str(root/'port'),'port_source_sha256':'source','port_pins_sha256':'pins',
            'native_acceptance':{'sha256':'native'},'input_acceptance':{'sha256':'input'},
            'measured_profile':{'sha256':'profile'},'operator_plan':{'sha256':'operator'}}
        import train_remaining_work
        receipt={'schema':'srer_verified_completed_exports_v1','matched_profile_sha256':'profile',
            'verifier_sha256':sha(root/'scripts/transfer_evaluate.py'),
            'accounting_sha256':sha(train_remaining_work.__file__),
            'completed':[{'arm':a,'training_run':str(root/'matched'/a),
                'adapter_dir':str(root/'matched/exports'/a),'export_sha256':'export',
                'run_identity_sha256':'identity'} for a in arms]}
        path=root/'receipt.json';path.write_text(json.dumps(receipt))
        config['budget']['completed_exports_receipt']={'path':str(path),'sha256':sha(path)}
        return config

    def test_reject_current_or_nonprefix(self):
        for arms,current in [(['B1'],'B1'),(['H-T'],'H-R'),(['B1','B1'],'H-R')]:
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder);config=self.fixture(root,arms)
                with self.assertRaisesRegex(ValueError,'preceding arms'):
                    verified_completed(config,root,current,{})

    def test_full_export_verifier_required_and_tier_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);config=self.fixture(root,['B1'])
            verifier=Mock(side_effect=ValueError('incomplete261'))
            with patch.dict('sys.modules',{'transfer_evaluate':SimpleNamespace(validate_export=verifier)}):
                with self.assertRaisesRegex(ValueError,'incomplete261'):
                    verified_completed(config,root,'H-T',{})
            verifier.assert_called_once()
            protocol={'port_source_sha256':'source','port_pins_sha256':'pins',
                'native_acceptance_sha256':'native','input_acceptance_sha256':'input',
                'matched_profile_sha256':'profile','operator_plan_sha256':'operator'}
            verifier=Mock(return_value=({'identity':{'run_identity_sha256':'identity'}},None,{'protocol':protocol}))
            with patch.dict('sys.modules',{'transfer_evaluate':SimpleNamespace(validate_export=verifier)}):
                self.assertEqual(verified_completed(config,root,'H-T',{}),{'B1'})
                protocol['matched_profile_sha256']='wrong'
                with self.assertRaisesRegex(ValueError,'another source'):
                    verified_completed(config,root,'H-T',{})

if __name__=='__main__':unittest.main()
