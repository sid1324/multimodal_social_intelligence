import unittest
import numpy as np
from regions import eligible_pixels,perturb_background
class RegionPolicyTests(unittest.TestCase):
 def annotation(self):
  return {'question_sha256':'q','image_sha256':'i','status':'reviewed','reviewer':'test_fixture_not_real_annotation','evidence_rationale':'fixture','relevant':[{'box':[0,0,.5,1],'role':'actor','reason':'fixture'}],'uncertain':[{'box':[.5,0,.75,1]}],'irrelevant':[{'box':[0,0,1,1],'reason':'overlap fixture'}]}
 def test_overlap_unknown_and_relevance_preserved(self):
  a=self.annotation();m=eligible_pixels((8,8),a,'q','i');self.assertEqual(m.sum(),16)
  rgb=np.arange(192,dtype=np.uint8).reshape(8,8,3);out=perturb_background(rgb,m)
  self.assertTrue(np.array_equal(out[:,:6],rgb[:,:6]));self.assertTrue(np.any(out[:,6:]!=rgb[:,6:]))
 def test_unknown_preserved(self):
  a=self.annotation();a['irrelevant']=[];self.assertFalse(eligible_pixels((8,8),a,'q','i').any())
 def test_identity_and_review_required(self):
  a=self.annotation()
  with self.assertRaises(ValueError):eligible_pixels((8,8),a,'different-question','i')
  a['status']='assistant_proposal'
  with self.assertRaises(ValueError):eligible_pixels((8,8),a,'q','i')
 def test_invalid_box_rejected(self):
  a=self.annotation();a['relevant'][0]['box']=[0,0,1.1,1]
  with self.assertRaises(ValueError):eligible_pixels((8,8),a,'q','i')
if __name__=='__main__':unittest.main()
