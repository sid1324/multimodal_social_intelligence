"""Deterministic presentation-level label permutation, independent of outcome/arm."""
import hashlib
import itertools
import json

def permutation(seed, task, example_id, update, within_batch, n):
    if n not in (2,3):
        raise ValueError('Only the registered training class counts are supported')
    identity=['mixed_random_order_v1',seed,task,example_id,update,within_batch]
    digest=hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).digest()
    choices=list(itertools.permutations(range(n)))
    # Rejection sampling removes the small modulo bias; no global RNG dependence.
    counter=0
    while True:
        value=int.from_bytes(digest,'big'); limit=(1<<256)//len(choices)*len(choices)
        if value<limit:return choices[value%len(choices)]
        counter+=1;digest=hashlib.sha256(digest+counter.to_bytes(8,'big')).digest()

def remap_votes(votes, displayed_classes):
    if sorted(displayed_classes)!=list(range(len(votes))):raise ValueError('Not a permutation')
    return [votes[i] for i in displayed_classes]

def restore_scores(displayed_scores, displayed_classes):
    if sorted(displayed_classes)!=list(range(len(displayed_scores))):raise ValueError('Not a permutation')
    result=[None]*len(displayed_scores)
    for j,i in enumerate(displayed_classes):result[i]=displayed_scores[j]
    return result

def five_rotations():
    return [tuple((j+r)%5 for j in range(5)) for r in range(5)]

def restore_joint(matrix, action_order, justification_order):
    n=len(action_order)
    if sorted(action_order)!=list(range(n)) or sorted(justification_order)!=list(range(n)):
        raise ValueError('Invalid order')
    if len(matrix)!=n or any(len(row)!=n for row in matrix):raise ValueError('Invalid score matrix')
    result=[[None]*n for _ in range(n)]
    for a,ai in enumerate(action_order):
        for j,ji in enumerate(justification_order):result[ai][ji]=matrix[a][j]
    return result
