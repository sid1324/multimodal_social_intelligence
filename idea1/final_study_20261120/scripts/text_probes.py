"""Fixed training-group CV probes; never load development/test labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'data/prepared/full_train.jsonl'
rows=[json.loads(x) for x in path.read_text().splitlines()]
assert all(r['split']=='train' for r in rows)
group_language={r['group_id']:r['input']['language'] for r in rows}
folds={}
for language in sorted(set(group_language.values())):
    keys=sorted([g for g,l in group_language.items() if l==language],
                key=lambda g:hashlib.sha256(('text_probe_folds_v1|'+g).encode()).digest())
    folds.update({g:i%3 for i,g in enumerate(keys)})
fold=np.array([folds[r['group_id']] for r in rows])
q=np.array([r['vote_probs'] for r in rows]); hard=q.argmax(axis=1); untied=q[:,0]!=q[:,1]
report={'scope':'3-fold source-group out-of-fold predictions on training groups only',
        'hyperparameters':'char 3-5gram TF-IDF, min_df2, max_features50000; logistic C1, lbfgs, max_iter1000',
        'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'group_folds':folds,'probes':{}}
predictions={}
for kind in ('norm_only','transcript_only','norm_and_transcript'):
    texts=[r['specific_norm'] if kind=='norm_only' else r['input']['transcript'] if kind=='transcript_only'
           else r['specific_norm']+'\n'+r['input']['transcript'] for r in rows]
    probabilities=np.zeros_like(q)
    for f in range(3):
        tr=np.where(fold!=f)[0]; te=np.where(fold==f)[0]
        vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=50000)
        x=vectorizer.fit_transform([texts[i] for i in tr]); xt=vectorizer.transform([texts[i] for i in te])
        # Two weighted copies implement soft binary labels without selecting a
        # favorable annotator or discarding tied training targets.
        model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000)
        model.fit(vstack([x,x]),np.r_[np.zeros(len(tr)),np.ones(len(tr))],
                  sample_weight=np.r_[q[tr,0],q[tr,1]])
        probabilities[te]=model.predict_proba(xt)
    predicted=probabilities.argmax(axis=1)
    report['probes'][kind]={'soft_nll':float(-(q*np.log(np.clip(probabilities,1e-12,1))).sum(axis=1).mean()),
                           'untied_accuracy':float((predicted[untied]==hard[untied]).mean()),
                           'untied_balanced_accuracy':float(balanced_accuracy_score(hard[untied],predicted[untied])),
                           'untied_count':int(untied.sum()),'all_count':len(rows)}
    predictions[kind]=probabilities.tolist()
majority=np.zeros_like(q)
for f in range(3):
    majority[fold==f]=q[fold!=f].mean(axis=0)
report['probes']['train_fold_prior']={'soft_nll':float(-(q*np.log(majority)).sum(axis=1).mean()),
    'untied_accuracy':float((majority.argmax(axis=1)[untied]==hard[untied]).mean()),
    'untied_balanced_accuracy':float(balanced_accuracy_score(hard[untied],majority.argmax(axis=1)[untied]))}
(ROOT/'audit/text_probe_results.json').write_text(json.dumps(report,indent=2))
(ROOT/'audit/text_probe_predictions.json').write_text(json.dumps({'ids':[r['id'] for r in rows],'probabilities':predictions}))
print(json.dumps(report['probes'],indent=2))
