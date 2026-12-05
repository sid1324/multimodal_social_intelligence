"""Conservative question-conditioned region policy; no attention-based truth labels.

Only explicitly annotated irrelevant pixels may change. Unknown and relevant pixels
are protected. This is a preprocessing primitive, not a validated selector.
"""
import hashlib,json
import numpy as np

ROLES={'actor','recipient','action_object','relation','scene_context','temporal_context','other'}
def question_digest(norm, transcript, culture):
 return hashlib.sha256(json.dumps([norm,transcript,culture],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def box_mask(shape, box):
 h,w=shape
 if len(box)!=4 or any(type(x) not in (int,float) for x in box):raise ValueError('Normalized xyxy box required')
 x0,y0,x1,y1=box
 if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError('Invalid region bounds')
 mask=np.zeros((h,w),bool)
 mask[int(np.floor(y0*h)):int(np.ceil(y1*h)),int(np.floor(x0*w)):int(np.ceil(x1*w))]=True
 return mask

def eligible_pixels(shape, annotation, expected_question, expected_image):
 if annotation['question_sha256']!=expected_question or annotation['image_sha256']!=expected_image:raise ValueError('Question/image identity mismatch')
 if annotation['status']!='reviewed':raise ValueError('Unreviewed region proposals cannot authorize perturbation')
 if not annotation.get('reviewer') or not annotation.get('evidence_rationale'):raise ValueError('Missing review provenance')
 irrelevant=np.zeros(shape,bool);protected=np.zeros(shape,bool)
 if not annotation['relevant']:raise ValueError('At least one explicit supporting region is required')
 for r in annotation['relevant']:
  if r['role'] not in ROLES or not r.get('reason'):raise ValueError('Missing relevant cue explanation')
  protected |= box_mask(shape,r['box'])
 for r in annotation.get('uncertain',[]):protected |= box_mask(shape,r['box'])
 for r in annotation.get('irrelevant',[]):
  if not r.get('reason'):raise ValueError('Missing irrelevance explanation')
  irrelevant |= box_mask(shape,r['box'])
 # Relevant/uncertain wins any overlap. Unannotated pixels never eligible.
 return irrelevant & ~protected

def perturb_background(rgb, eligible, amount=0.5):
 if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('RGB uint8 required')
 if eligible.shape!=rgb.shape[:2] or eligible.dtype!=bool:raise ValueError('Mask mismatch')
 if not 0<=amount<=1:raise ValueError('Invalid attenuation strength')
 out=rgb.copy()
 out[eligible]=np.rint((1-amount)*rgb[eligible].astype(float)+amount*127).astype(np.uint8)
 if not np.array_equal(out[~eligible],rgb[~eligible]):raise AssertionError('Protected pixels changed')
 return out
