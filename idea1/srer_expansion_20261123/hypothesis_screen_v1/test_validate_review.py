import unittest,copy
from validate_review import validate
class ReviewTests(unittest.TestCase):
 def setUp(self):
  self.r={'id':'test','group_id':'g','question_sha256':'q','image_sha256':'i','reviewer':'synthetic test fixture, never scientific annotation','reviewer_type':'independent_human','suitability':'usable','evidence_rationale':'fixture','status':'reviewed','relevant':[{'role':'actor','box':[0,0,.5,1],'reason':'fixture'}],'uncertain':[],'irrelevant':[{'box':[.5,0,1,1],'reason':'fixture'}],'text_alone_sufficient':False,'requires_unavailable_audio':False,'subtitles_confound':False}
 def test_protected(self):self.assertEqual(validate([self.r],[self.r])['items']['test']['eligible_pixels'],512*512)
 def test_identity(self):
  r=copy.deepcopy(self.r);r['image_sha256']='changed'
  with self.assertRaises(ValueError):validate([r],[self.r])
 def test_model_not_human(self):
  r=copy.deepcopy(self.r);r['reviewer_type']='assistant'
  with self.assertRaises(ValueError):validate([r],[self.r])
  self.assertFalse(validate([r],[self.r],False)['independent_review'])
 def test_no_silent_drop(self):
  with self.assertRaises(ValueError):validate([],[self.r])
 def test_ambiguous_counted(self):
  r=copy.deepcopy(self.r);r['suitability']='uncertain';r['relevant']=[]
  out=validate([r],[self.r]);self.assertEqual(out['n_total'],1);self.assertEqual(out['n_usable'],0)
 def test_unreviewed_exclusion_rejected(self):
  r=copy.deepcopy(self.r);r['suitability']='not_visually_answerable';r['status']='unreviewed'
  with self.assertRaises(ValueError):validate([r],[self.r])
 def test_numeric_modality_rejected(self):
  r=copy.deepcopy(self.r);r['text_alone_sufficient']=0
  with self.assertRaises(ValueError):validate([r],[self.r])
 def test_unknown_provenance_rejected_even_exploratory(self):
  r=copy.deepcopy(self.r);r['reviewer_type']='unknown'
  with self.assertRaises(ValueError):validate([r],[self.r],False)
 def test_duplicate_reference_rejected(self):
  with self.assertRaises(ValueError):validate([self.r],[self.r,self.r])
if __name__=='__main__':unittest.main()
