"""Retrain frozen-feature classifiers after removing a private audit list.
Run with the private data directory as argv[1]. See TRANSFER.md.
"""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix, f1_score
from fusion import root, learn, proba, data

def audit(db,excluded):
    if len(excluded)!=39 or len(set(excluded))!=39:
        raise ValueError('Expected the complete 39-image review list')
    rows={}
    for role,n in [('train',18552),('test',4646)]:
        rows[role]=db.execute('SELECT digest,label,center_id FROM samples WHERE use_split=? ORDER BY source_row',(role,)).fetchall()
        if len(rows[role])!=n:
            raise ValueError('Unexpected sample count')
    if len({r[0] for part in rows.values() for r in part})!=23198:
        raise ValueError('Duplicate digest found')
    if not set(excluded)<={r[0] for r in rows['train']}:
        raise ValueError('Unknown digest or test row on exclusion list')
    return rows

def load_split(rows,role,excluded):
    a,y=data('',role)
    b,t=data('v4_',role)
    if not np.array_equal(y,t) or not np.array_equal(y,[r[1] for r in rows[role]]):
        raise ValueError('Labels do not match SQLite order')
    keep=np.array([r[0] not in excluded for r in rows[role]])
    return (a[keep],b[keep]),y[keep],np.array([r[2] for r in rows[role]])[keep]

def stats(y,pred):
    c=confusion_matrix(y,pred,labels=np.arange(8))
    recall=c.diagonal()/c.sum(axis=1)
    return dict(n=len(y),correct=int(np.trace(c)),accuracy=float(np.mean(y==pred)),
                balanced=float(recall.mean()),macro_f1=float(f1_score(y,pred,average='macro')),
                recall=recall.tolist(),confusion=c.tolist())

def inputs(features,k):
    return features[k] if k<2 else np.hstack(features)

# Fixed before testing. Same seeds, epochs and mixture as joint-v1.
specs=[(k,s,10,.7/6) for k in (0,1) for s in (42,73,104)]+[(2,81,13,.3)]

def fit(features,y,spec):
    k,s,e,_=spec
    for pair in learn(inputs(features,k),y,e,s): pass
    joblib.dump(pair,root/f'clean_{k}_{s}.joblib')
    print('saved',k,s,flush=True)

def predict(features):
    return sum(w*proba(joblib.load(root/f'clean_{k}_{s}.joblib'),inputs(features,k)) for k,s,e,w in specs)

if __name__=='__main__':
    import sys
    rows=audit(sqlite3.connect(root/'fed.sqlite'),json.loads((root/'exclude.json').read_text()))
    excluded=set(json.loads((root/'exclude.json').read_text()))
    if sys.argv[2]=='fit':
        features,y,_=load_split(rows,'train',excluded)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda spec:fit(features,y,spec),specs))
    elif sys.argv[2]=='evaluate':
        features,y,center=load_split(rows,'test',excluded)
        prob=predict(features)
        pred=prob.argmax(1)
        report=stats(y,pred)
        report.update(train=18513,excluded=39,independent=False,by_center={str(c):[int(sum(center==c)),int(sum((center==c)&(pred==y)))] for c in np.unique(center)})
        (root/'clean_metrics.json').write_text(json.dumps(report,indent=2))
        print(report)
    else:
        raise SystemExit('Choose fit or evaluate')
