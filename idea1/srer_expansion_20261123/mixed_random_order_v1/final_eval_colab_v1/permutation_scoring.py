"""Frozen five-position probability averaging; no outcome-dependent selection."""
import math

def predict(rotations):
 if len(rotations)!=5:raise ValueError('All five cyclic rotations required')
 probability=[[0.0]*5 for _ in range(5)]
 for r,entry in enumerate(rotations):
  order=tuple(entry['order'])
  if order!=tuple((j+r)%5 for j in range(5)):raise ValueError('Incorrect cyclic rotation')
  matrix=entry['joint_logprob']
  if len(matrix)!=5 or any(len(x)!=5 for x in matrix):raise ValueError('Full 5x5 joint matrix required')
  mass=0.0
  for da,ca in enumerate(order):
   for dj,cj in enumerate(order):
    lp=matrix[da][dj]
    if not math.isfinite(lp):raise ValueError('Nonfinite joint score')
    value=math.exp(lp);mass+=value;probability[ca][cj]+=value/5
  if abs(mass-1)>1e-8:raise ValueError('Joint probabilities not normalized')
 best=max(((a,j) for a in range(5) for j in range(5)),key=lambda p:probability[p[0]][p[1]])
 return {'canonical_action':best[0],'canonical_justification':best[1],'joint_probability':probability}
