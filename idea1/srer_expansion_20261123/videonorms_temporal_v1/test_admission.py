"""Synthetic corruption tests. Fixtures are never scientific outcomes."""
import unittest,tempfile,shutil,json,hashlib,math
from pathlib import Path
from admission import admit,sha,load
SOURCE=Path(__file__).resolve().parent

def write(p,r):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,indent=2)+'\n')
class AdmissionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
  for name in ['inputs.jsonl','protocol.json']:shutil.copy2(SOURCE/name,self.p/name)
  (self.p/'payload/accepted_port/configs').mkdir(parents=True)
  shutil.copy2(SOURCE/'payload/accepted_port/configs/runtime_pins.json',self.p/'payload/accepted_port/configs/runtime_pins.json')
  rows=[json.loads(l) for l in (self.p/'inputs.jsonl').read_text().splitlines()]
  for arm in ['B1','H-T','H-R']:
   shutil.copy2(SOURCE/'payload'/(arm+'.json'),self.p/'payload'/(arm+'.json'))
   export=self.p/'payload/adapters'/arm/'export_report.json';export.parent.mkdir(parents=True)
   shutil.copy2(SOURCE/'payload/adapters'/arm/'export_report.json',export)
   d=self.p/'results'/arm;d.mkdir(parents=True)
   identity={'config_sha256':sha(self.p/'payload'/(arm+'.json')),'protocol_sha256':sha(self.p/'protocol.json'),'source':load(self.p/'payload/accepted_port/configs/runtime_pins.json')['transformers']['modeling_qwen3_5_sha256'],'export_sha256':sha(export),'training':load(export)['identity'],'hardware':{'name':'NVIDIA L40S','driver':'TEST_ONLY','tier':'synthetic'},'oracle_diagnostic':True}
   write(d/'identity.json',identity)
   for row in rows:
    for c in ['uniform8','oracle_event','random_window']:
     result={'id':row['id'],'group_id':row['group_id'],'condition':c,'identity_sha256':sha(d/'identity.json'),'sheet_sha256':row['views'][c]['sha256'],'prompt_sha256':row['native_reference']['prompt_sha256'],'log_probs':[math.log(.6),math.log(.4)],'log_answer_mass':-.5}
     write(d/(hashlib.sha256((row['id']+'|'+c).encode()).hexdigest()+'.json'),result)
   write(d/'summary.json',{'status':'complete','n':96,'arm':arm});(d/'COMPLETE').write_text(sha(d/'summary.json')+'\n')
 def tearDown(self):self.tmp.cleanup()
 def first(self):return next(f for f in (self.p/'results/B1').glob('*.json') if len(f.stem)==64)
 def test_complete_fixture_admitted(self):self.assertEqual(sum(map(len,admit(self.p).values())),288)
 def test_missing_record_rejected(self):
  self.first().unlink()
  with self.assertRaisesRegex(ValueError,'Missing or extra'):admit(self.p)
 def test_wrong_view_rejected(self):
  f=self.first();r=load(f);r['sheet_sha256']='wrong';write(f,r)
  with self.assertRaisesRegex(ValueError,'Wrong image'):admit(self.p)
 def test_mixed_driver_rejected(self):
  f=self.p/'results/H-T/identity.json';r=load(f);r['hardware']['driver']='OTHER';write(f,r)
  with self.assertRaisesRegex(ValueError,'Mixed hardware'):admit(self.p)
 def test_wrong_export_rejected(self):
  f=self.p/'results/B1/identity.json';r=load(f);r['export_sha256']='wrong';write(f,r)
  with self.assertRaisesRegex(ValueError,'Export mismatch'):admit(self.p)
 def test_wrong_prompt_rejected(self):
  f=self.first();r=load(f);r['prompt_sha256']='wrong';write(f,r)
  with self.assertRaisesRegex(ValueError,'Prompt mismatch'):admit(self.p)
if __name__=='__main__':unittest.main()
