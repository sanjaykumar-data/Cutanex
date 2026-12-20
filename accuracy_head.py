"""Select a regularized classifier on validation data, then fit all training rows."""
import sys,json,joblib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score,confusion_matrix
from sklearn.model_selection import train_test_split
root=Path(sys.argv[1])
prefix=sys.argv[2]
def load(role):
    return np.load(root/(prefix+role+'_features.npz'))
d=load('train')
X,y=d['X'],d['y']
if prefix=='pad_':
    fit,val=np.where(~d['validation'])[0],np.where(d['validation'])[0]
else:
    fit,val=train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=42)
def new(a,w):
    return make_pipeline(Normalizer(),RidgeClassifier(alpha=a,class_weight=w,solver='cholesky'))
results=[]
for a in [.1,1,5,20]:
    for w in [None,'balanced']:
        m=new(a,w).fit(X[fit],y[fit])
        p=m.predict(X[val])
        acc=accuracy_score(y[val],p)
        bal=balanced_accuracy_score(y[val],p)
        results.append((acc,a,w,acc,bal))
best=max(results,key=lambda x:x[0])
model=new(*best[1:3]).fit(X,y)
joblib.dump(model,root/(prefix+'accuracy_head.joblib'))
print(best,flush=True)
t=load('test')
p=model.predict(t['X'])
z=t['y']
out=dict(train=len(y),test=len(z),validation=results,selected=best,accuracy=accuracy_score(z,p),balanced=balanced_accuracy_score(z,p),macro_f1=f1_score(z,p,average='macro'),confusion=confusion_matrix(z,p).tolist())
(root/(prefix+'accuracy_scores.json')).write_text(json.dumps(out))
print(out)
