"""Descriptive visual-key coverage; conditional entropy is not causal importance."""
import math

def metrics(probabilities):
    values=[float(x) for x in probabilities]
    if len(values)<2 or any(not math.isfinite(x) or x<0 for x in values):
        raise ValueError('Invalid visual attention probabilities')
    mass=sum(values)
    if mass<=0:raise ValueError('Zero visual mass; do not invent entropy')
    q=[x/mass for x in values]
    entropy=-sum(x*math.log(x) for x in q if x>0)
    return {'visual_mass':mass,'normalized_entropy':entropy/math.log(len(q)),
            'effective_patches':math.exp(entropy),'top_quarter_mass':sum(sorted(q,reverse=True)[:max(1,len(q)//4)])}
