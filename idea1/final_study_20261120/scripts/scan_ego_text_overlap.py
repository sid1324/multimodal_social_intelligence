"""Blinded lexical/embedding candidates between selected training text and Ego options.

Similarity is not contamination. No labels, correctness indices or sensible sets
are read. MiniLM is an English screen and does not validate Chinese equivalence.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
from collections import defaultdict
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent/'multimodal_social_intelligence/grounded_norm_sft'
MODEL=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
torch.set_num_threads(2)
def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]
selected=json.loads((ROOT/'data/schedules/source_ids.json').read_text())
training=[]
for task,path in [('normbank',PROJECT/'private/prepare_normbank_v1/normbank_examples.jsonl'),
                  ('normlens',PROJECT/'private/prepare_normlens_v1/normlens_examples.jsonl')]:
    ids=set(selected[task])
    for r in read(path):
        if r['example_id'] not in ids:
            continue
        text=r['action'] if task=='normlens' else ' '.join(r[k] for k in ('setting','behavior','constraints'))
        training.append({'source':task,'id':r['example_id'],'text':text,'language':'en'})
for r in read(ROOT/'data/prepared/full_train.jsonl'):
    training.append({'source':'videonorms','id':r['id'],'text':r['specific_norm']+' '+r['input']['transcript'],
                     'language':r['input']['language']})
ego=json.loads((ROOT.parent/'analysis1_verified/data/egonormia/final_data.json').read_text())
targets=[]
for key,r in sorted(ego.items()):
    for field in ('behaviors','justifications'):
        for i,text in enumerate(r[field]):
            if text.strip():
                targets.append({'id':key,'field':field,'option':i,'text':text})
def grams(text):
    words=re.findall(r'\w+',text.casefold())
    return {tuple(words[i:i+8]) for i in range(max(0,len(words)-7))}
index=defaultdict(set)
for i,r in enumerate(training):
    for g in grams(r['text']):
        index[g].add(i)
lexical=[]
for r in targets:
    matched=set()
    for g in grams(r['text']):
        matched.update(index.get(g,set()))
    for i in sorted(matched):
        lexical.append({'ego':r,'training':training[i]})

tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
model=AutoModel.from_pretrained(MODEL,local_files_only=True).eval()
def embed(texts):
    output=[]
    for start in range(0,len(texts),64):
        batch=tokenizer(texts[start:start+64],padding=True,truncation=True,max_length=256,return_tensors='pt')
        with torch.inference_mode():
            hidden=model(**batch).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            output.append(torch.nn.functional.normalize(pooled,p=2,dim=1).numpy())
    return np.concatenate(output)
en_training=[r for r in training if r['language']=='en']
train_vectors=embed([r['text'] for r in en_training])
target_vectors=embed([r['text'] for r in targets])
semantic=[]
for start in range(0,len(targets),256):
    similarity=target_vectors[start:start+256]@train_vectors.T
    for k,scores in enumerate(similarity):
        j=int(scores.argmax())
        if scores[j]>=.90:
            semantic.append({'cosine':float(scores[j]),'ego':targets[start+k],'training':en_training[j]})
report={'status':'candidate screen complete; human interpretation required',
        'training_records':len(training),'ego_option_texts':len(targets),
        'lexical_rule':'at least one exact casefolded 8-word ngram',
        'embedding_rule':'nearest English training text cosine >=0.90, fixed before outputs',
        'embedding_model':'all-MiniLM-L6-v2@c9745ed1d9f207416be6d2e6f8de32d1f16199bf',
        'model_sha256':hashlib.sha256((MODEL/'model.safetensors').read_bytes()).hexdigest(),
        'limitations':['English embedding screen only','256-token embedding truncation','shared normative concepts are intended transfer, not automatically leakage'],
        'lexical_candidates':lexical,'embedding_candidates':semantic}
(ROOT/'audit/ego_text_overlap_candidates.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'training_records':len(training),'ego_option_texts':len(targets),
                  'lexical_candidates':len(lexical),'embedding_candidates':len(semantic)}))
