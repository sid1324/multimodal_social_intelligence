import hashlib,json,tempfile,unittest
from pathlib import Path
from collect_h1_results import load_cell,COHORT_SHA256

class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name);self.ids=[f'item{i}' for i in range(400)]
        self.identity=dict(protocol='h1_ego_local_v1',cohort='full400',cohort_sha256=COHORT_SHA256,
                           arm='curriculum',seed=17,checkpoint_sha256='fixture',training_receipt_sha256='fixture')
        pred=''.join(json.dumps({'id':i})+'\n' for i in self.ids)
        (self.path/'predictions.jsonl').write_text(pred);(self.path/'failures.jsonl').write_text('')
        self.manifest=dict(identity=self.identity,complete=True,predicted=400,failed=0,decode_failed=[],cohort_ids=self.ids,
                           predictions_sha256=hashlib.sha256(pred.encode()).hexdigest(),failures_sha256=hashlib.sha256(b'').hexdigest())
        self.save('identity.json',self.identity);self.save('manifest.json',self.manifest)
    def save(self,name,value):
        path=self.path/name;path.write_text(json.dumps(value));path.with_name(name+'.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    def test_complete_identity_accepted(self):
        _,rows=load_cell(self.path,'curriculum',17,self.ids);self.assertEqual(len(rows),400)
    def test_incomplete_refused(self):
        self.manifest.update(complete=False,failed=1);self.save('manifest.json',self.manifest)
        with self.assertRaises(ValueError):load_cell(self.path,'curriculum',17,self.ids)
    def test_wrong_seed_refused(self):
        with self.assertRaises(ValueError):load_cell(self.path,'curriculum',29,self.ids)
    def test_corrupt_predictions_refused(self):
        with (self.path/'predictions.jsonl').open('a') as f:f.write('{}\n')
        with self.assertRaises(ValueError):load_cell(self.path,'curriculum',17,self.ids)
    def test_manifest_hash_refused(self):
        (self.path/'manifest.json').write_text('{}')
        with self.assertRaises(ValueError):load_cell(self.path,'curriculum',17,self.ids)
    def test_hidden_failure_refused(self):
        failure=json.dumps({'id':self.ids[0],'error':'synthetic failure'})+'\n'
        (self.path/'failures.jsonl').write_text(failure)
        self.manifest['failures_sha256']=hashlib.sha256(failure.encode()).hexdigest()
        self.save('manifest.json',self.manifest)
        with self.assertRaises(ValueError):load_cell(self.path,'curriculum',17,self.ids)

if __name__=='__main__':unittest.main()
