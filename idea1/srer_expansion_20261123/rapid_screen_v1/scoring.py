"""Offline candidate selection. No labels are inputs to recipe construction."""
import math

def normalize(values):
 if len(values)!=5 or not all(math.isfinite(v) for v in values):raise ValueError('Five finite option scores required')
 m=max(values); z=m+math.log(sum(math.exp(x-m) for x in values))
 return [v-z for v in values]

def matrix(record):
 rows=record['scores']
 if len(rows)!=6 or [r['conditioned_action'] for r in rows]!=[None,0,1,2,3,4]:raise ValueError('Missing or reordered conditionals')
 action=normalize(rows[0]['mean_logprobs'])
 return [[action[a]+v for v in normalize(rows[a+1]['mean_logprobs'])] for a in range(5)]

def predict(record,joint=False):
 rows=record['scores']; matrix(record)
 if joint:
  m=matrix(record); return max(((a,j) for a in range(5) for j in range(5)),key=lambda x:m[x[0]][x[1]])
 a=max(range(5),key=lambda a:rows[0]['mean_logprobs'][a])
 j=max(range(5),key=lambda j:rows[a+1]['mean_logprobs'][j])
 return a,j

def contrast(real,reference,alpha):
 if alpha not in (0,0.25,0.5,1.0):raise ValueError('Unregistered contrast strength')
 if (real['id'],real['arm'],real['export_sha256'])!=(reference['id'],reference['arm'],reference['export_sha256']):raise ValueError('Mismatched record identity')
 r,t=matrix(real),matrix(reference)
 return [[r[a][j]-alpha*t[a][j] for j in range(5)] for a in range(5)]

def recipe(records,reference=None,weight=0.0,joint=False):
 """Equal-weight geometric ensemble, optionally contrasted with matched references."""
 if not records:raise ValueError('Empty ensemble')
 if len({r['id'] for r in records})!=1:raise ValueError('Ensemble item mismatch')
 if reference is not None and len(reference)!=len(records):raise ValueError('Reference arm count mismatch')
 terms=[]
 for i,r in enumerate(records):
  matrix(r)
  vals=[normalize(x['mean_logprobs']) for x in r['scores']]
  if reference is not None:
   ref=reference[i];contrast(r,ref,weight)
   vals=[[x-weight*y for x,y in zip(v,normalize(t['mean_logprobs']))] for v,t in zip(vals,ref['scores'])]
  terms.append(vals)
 scores=[[sum(t[k][j] for t in terms)/len(terms) for j in range(5)] for k in range(6)]
 if joint:return max(((a,j) for a in range(5) for j in range(5)),key=lambda x:scores[0][x[0]]+scores[x[0]+1][x[1]])
 a=max(range(5),key=lambda a:scores[0][a]);j=max(range(5),key=lambda j:scores[a+1][j]);return a,j
