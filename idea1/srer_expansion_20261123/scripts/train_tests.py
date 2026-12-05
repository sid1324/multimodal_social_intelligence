"""CPU contract tests only; synthetic receipts never authorize a real GPU run."""
import ast
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from train_contract import CHECKS,RECIPE,artifact,digest,sha,source_digest,validate
from train_merge_profiles import merge
from train_bind_config import accepted_pins_path


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.port=self.root/'port';(self.port/'src/grounded_norm_sft/runtime').mkdir(parents=True)
        (self.port/'configs').mkdir()
        (self.port/'src/grounded_norm_sft/runtime/model.py').write_text('def check_device():\n    pass\ndef scientific():\n    return 1\n')
        model=self.port/'src/grounded_norm_sft/runtime/model.py'
        sources={str(model.relative_to(self.port)):sha(model)}
        pins={'model':{'safetensors_shard_sha256':{'one':'weight'},'processor_and_chat_template_sha256':'processor'}}
        self.write(self.port/'configs/runtime_pins.json',pins)
        ph=sha(self.port/'configs/runtime_pins.json');sh=source_digest(self.port)
        checks={}
        for name in CHECKS:
            checks[name]={'exit_code':0,'evidence':self.write(self.root/(name+'.json'),{'check':name,'fixture_mode':False})}
        native=self.write(self.root/'native.json',{'fixture_mode':False,'evidence_kind':'real_9b_native_training_acceptance',
            'scientific_trained_artifact':False,'port_pins_sha256':ph,'source_sha256':sources,'checks':checks})
        summary=self.write(self.root/'summary.json',{'status':'native_checks_completed_review_required_before_training',
            'port_pins_sha256':ph,'source_sha256':sources,'native_acceptance':native})
        tree=ast.parse(model.read_text());tree.body=[x for x in tree.body if x.name!='check_device']
        scientific={'unchanged_source_sha256':sources,'non_device_model_ast_sha256':hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()}
        inputs={'schema':'srer_input_acceptance_v1','status':'passed','scientific_input_identity':scientific,
            'input_contract_sha256':digest(scientific),'historical_fixture':{'exact_pixel_tensor_and_token_parity':True},
            'splits':{'train':{'items':1395,'cache_records_verified':2790},'dev':{'items':296,'cache_records_verified':592}},
            'manifest_sha256':{'normlens':'nl','normbank':'nb'},
            'artifact_pins':{'model_sha256':digest(pins['model']['safetensors_shard_sha256']),'processor_sha256':'processor'}}
        input_spec=self.write(self.root/'inputs.json',inputs)
        runner=sha(Path(__file__).with_name('train_matched.py'))
        common={'port_source_sha256':sh,'port_pins_sha256':ph,'input_acceptance_sha256':input_spec['sha256'],
                'input_contract_sha256':inputs['input_contract_sha256'],'training_runner_sha256':runner}
        self.profiles=[]
        for arm in ('B1','H-T'):
            rec={'status':'passed_disposable_arm_profile','scientific_trained_artifact':False,'arm':arm,
                 'adapter_init_sha256':'same','complete_updates':2,'worst_window_passed':True,
                 'max_update_seconds':2,'full_dev_seconds':3,'load_seconds':4,'peak_reserved_bytes':100,**common}
            p=self.root/(arm+'.json');self.write(p,rec);self.profiles.append(p)
        profile=self.write(self.root/'profile.json',merge(self.profiles))
        self.config={'schema':'srer_matched_port_train_v1','recipe':RECIPE,'deadline_utc':'2030-01-02T00:00:00+00:00',
             'training_runner_sha256':runner,'port_root':str(self.port),'port_pins_sha256':ph,'port_source_sha256':sh,
             'native_acceptance':summary,'input_acceptance':input_spec,'measured_profile':profile,
             'data_sha256':inputs['manifest_sha256'],'budget':{'wall_seconds':3600,'safety_factor':1.25,
             'planned_arms':['B1','H-T'],'evaluation_and_report_reserve_seconds':10800}}
        self.now=datetime(2030,1,1,tzinfo=timezone.utc)
    def tearDown(self):self.tmp.cleanup()
    def write(self,path,value):
        path.write_text(json.dumps(value));return {'path':str(path),'sha256':sha(path)}
    def test_valid_synthetic_contract(self):validate(self.config,self.root,'H-T',now=self.now)
    def test_no_native_receipt_fails(self):
        c=deepcopy(self.config);c['native_acceptance']=None
        with self.assertRaises(ValueError):validate(c,self.root,'H-T',now=self.now)
    def test_changed_horizon_fails(self):
        c=deepcopy(self.config);c['recipe']['total_updates']=100
        with self.assertRaises(ValueError):validate(c,self.root,'H-T',now=self.now)
    def test_input_digest_mutation_fails(self):
        c=deepcopy(self.config);p=Path(c['input_acceptance']['path']);d=json.loads(p.read_text());d['input_contract_sha256']='wrong';c['input_acceptance']=self.write(p,d)
        with self.assertRaises(ValueError):validate(c,self.root,'H-T',now=self.now)
    def test_profile_init_mismatch_fails(self):
        p=self.profiles[1];d=json.loads(p.read_text());d['adapter_init_sha256']='different';self.write(p,d)
        with self.assertRaises(ValueError):merge(self.profiles)
    def test_profile_cannot_admit_training_without_measurements(self):
        c=deepcopy(self.config);c['measured_profile']=None
        validate(c,self.root,'H-T',require_profile=False,now=self.now)
        with self.assertRaises(ValueError):validate(c,self.root,'H-T',now=self.now)
    def test_native_embedded_pins_schema_and_sibling_bytes(self):
        pins={'model':{'test':'fixed'},'srer_port_device':{'name':'test-device'}}
        pinned=self.root/'runtime_pins.json';self.write(pinned,pins)
        summary=self.root/'embedded-summary.json'
        self.write(summary,{'port_pins':pins,'port_pins_sha256':sha(pinned)})
        self.assertEqual(accepted_pins_path(summary),pinned)
        changed=deepcopy(pins);changed['model']['test']='changed';self.write(pinned,changed)
        with self.assertRaises(ValueError):accepted_pins_path(summary)
    def test_original_workspace_relative_receipt_path(self):
        path=self.root/'workspace-relative.json'
        spec=self.write(path,{'check':'original'})
        spec['path']=str(Path(self.root.name)/path.name)
        resolved,data=artifact(spec,self.root)
        self.assertEqual(resolved,path)
        self.assertEqual(data,{'check':'original'})


if __name__=='__main__':unittest.main()
