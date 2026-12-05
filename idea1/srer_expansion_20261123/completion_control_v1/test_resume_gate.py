import unittest
from build_resume_manifest import terminal_receipt,APP
class ResumeGateTests(unittest.TestCase):
 def test_active_rejected(self):
  with self.assertRaises(ValueError):terminal_receipt([{'app_id':APP,'state':'ephemeral (detached)','tasks':'2'}])
 def test_missing_not_failure(self):
  with self.assertRaises(ValueError):terminal_receipt([])
 def test_stopping_rejected(self):
  with self.assertRaises(ValueError):terminal_receipt([{'app_id':APP,'state':'stopping...','tasks':'0'}])
 def test_only_terminal(self):self.assertEqual(terminal_receipt([{'app_id':APP,'state':'stopped','tasks':'0'}])['state'],'stopped')
 def test_other_app_insufficient(self):
  with self.assertRaises(ValueError):terminal_receipt([{'app_id':'other','state':'stopped','tasks':'0'}])
if __name__=='__main__':unittest.main()
