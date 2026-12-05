import unittest,copy
from scoring import matrix,predict,contrast,normalize
class Tests(unittest.TestCase):
 def setUp(self):
  self.r={'id':'x','arm':'B1','export_sha256':'a','scores':[{'conditioned_action':a,'mean_logprobs':[0.,-1.,-2.,-3.,-4.]} for a in (None,0,1,2,3,4)]}
 def test_normalization(self):
  import math
  self.assertAlmostEqual(sum(map(math.exp,normalize([0,1,2,3,4]))),1)
 def test_zero_contrast(self):self.assertEqual(contrast(self.r,self.r,0),matrix(self.r))
 def test_identical_contrast(self):self.assertTrue(all(x==0 for row in contrast(self.r,self.r,1) for x in row))
 def test_identity(self):
  other=copy.deepcopy(self.r);other['id']='y'
  with self.assertRaises(ValueError):contrast(self.r,other,.5)
 def test_conditional_action(self):
  self.r['scores'][1]['mean_logprobs']=[-8.,-7.,-6.,-5.,0.]
  self.assertEqual(predict(self.r),(0,4))
 def test_missing(self):
  self.r['scores'].pop()
  with self.assertRaises(ValueError):matrix(self.r)
 def test_nan(self):
  with self.assertRaises(ValueError):normalize([float('nan')]*5)
if __name__=='__main__':unittest.main()
