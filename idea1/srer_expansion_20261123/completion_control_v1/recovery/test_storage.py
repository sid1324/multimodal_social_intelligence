from pathlib import Path
import tempfile,json,unittest
from resume_storage import verify_snapshot,digest
class StorageTests(unittest.TestCase):
 def test_missing_arm_never_overwrites(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):verify_snapshot(d,{'identity':None,'saved_files':{}})
 def test_content_and_extra_file(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'identity.json').write_text('{}');(p/'item.json').write_text('{}')
   m={'identity':{},'identity_sha256':digest(p/'identity.json'),'saved_files':{'item.json':digest(p/'item.json')}}
   self.assertEqual(verify_snapshot(p,m),{'item.json'})
   (p/'item.json').write_text('{"changed":true}')
   with self.assertRaises(ValueError):verify_snapshot(p,m)
   (p/'item.json').write_text('{}');(p/'extra.json').write_text('{}')
   with self.assertRaises(ValueError):verify_snapshot(p,m)
if __name__=='__main__':unittest.main()
