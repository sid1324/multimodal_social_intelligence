import unittest,copy
from record_contract import validate_record
class ContractTests(unittest.TestCase):
 def setUp(self):
  self.expected={'id':'fixture','group_id':'g','sheet_sha256':'s'}
  a={'token_ids':[3]*256,'gen_len':256,'max_new_tokens':256,'num_visual_tokens':512,'cap_hit':True,'eos':False,'prompt_sha256':'p'}
  b={**a,'token_ids':[3]*256+[4],'gen_len':257,'max_new_tokens':1024,'cap_hit':False,'eos':True}
  self.r={**self.expected,'arm':'B1','export_sha256':'e','protocol_sha256':'p','generation256':a,'generation1024':b,'long_rerun':True}
 def check(self,r):return validate_record(r,self.expected,'B1','e','p')
 def test_exact_continuation(self):self.assertTrue(self.check(self.r))
 def test_drift(self):
  r=copy.deepcopy(self.r);r['generation1024']['token_ids'][0]=9
  with self.assertRaises(ValueError):self.check(r)
 def test_wrong_adapter(self):
  r=copy.deepcopy(self.r);r['export_sha256']='other'
  with self.assertRaises(ValueError):self.check(r)
 def test_wrong_length(self):
  r=copy.deepcopy(self.r);r['generation1024']['gen_len']=256
  with self.assertRaises(ValueError):self.check(r)
 def test_unchanged_stopped_answer(self):
  r=copy.deepcopy(self.r);r['generation256'].update(token_ids=[3],gen_len=1,eos=True,cap_hit=False);r['generation1024']=copy.deepcopy(r['generation256']);r['long_rerun']=False
  self.assertTrue(self.check(r))
 def test_shorter_uncapped_policy_forbidden(self):
  r=copy.deepcopy(self.r);r['generation1024']['max_new_tokens']=512
  with self.assertRaises(ValueError):self.check(r)
if __name__=='__main__':unittest.main()
