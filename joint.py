"""Joint feature MLP with validation-only mixing. Requires ensemble.py weights and feature files."""
import numpy as np,joblib,json
from fusion import data,root,proba,learn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix

def load(role):
    a,y=data('',role)
    b,z=data('v4_',role)
    assert np.array_equal(y,z)
    return np.hstack([a,b]),y

def stats(y,p):
    z=p.argmax(1)
    return dict(accuracy=accuracy_score(y,z),balanced=balanced_accuracy_score(y,z),macro_f1=f1_score(y,z,average='macro'),confusion=confusion_matrix(y,z).tolist())

X,y=load('train')
i,j=train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=42)
base=[]
for prefix in ('','v4_'):
    a=np.load(root/(prefix+'curve.npz'))
    assert np.array_equal(a['y'],y[j])
    base.append(a['p'][9])
base=np.mean(base,axis=0)
best=(-1,)
for epoch,pair in enumerate(learn(X[i],y[i],14,81),1):
    p=proba(pair,X[j])
    for w in [.15,.3,.5,.7,1.]:
        blend=(1-w)*base+w*p
        for power in [0,.1,.2]:
            q=blend/((np.bincount(y[i])/len(i))**power)
            score=np.mean(q.argmax(1)==y[j])
            if score>best[0]:
                best=(score,epoch,w,power,stats(y[j],q))
    print(epoch,best[:4],flush=True)
score,epoch,w,power,val=best
for pair in learn(X,y,epoch,81): pass
joblib.dump(pair,root/'joint.joblib')
V,z=load('test')
base=[]
for prefix in ('','v4_'):
    v,t=data(prefix,'test')
    for seed in (42,73,104):
        base.append(proba(joblib.load(root/f'{prefix}ensemble_{seed}.joblib'),v))
base=np.mean(base,axis=0)
freq=np.bincount(y)/len(y)
q=((1-w)*base+w*proba(pair,V))/freq**power
out=dict(epoch=epoch,weight=w,power=power,freq=freq.tolist(),validation_proxy=val,baseline=stats(z,base),test=stats(z,q))
(root/'joint.json').write_text(json.dumps(out))
print(out)
