"""Repeat 10-epoch equal-weight fusion with three initializations. Uses fusion.py feature files."""
from fusion import data,learn,proba,root
import numpy as np,json,joblib
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
from sklearn.model_selection import train_test_split
def run(validation):
    scores=[]
    for prefix in ('','v4_'):
        X,y=data(prefix,'train')
        if validation:
            a,b=train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=42)
            V,z=X[b],y[b]
            X,y=X[a],y[a]
        else:
            V,z=data(prefix,'test')
        if not scores: labels=z
        assert np.array_equal(z,labels)
        for seed in (42,73,104):
            for pair in learn(X,y,10,seed): pass
            if not validation:
                joblib.dump(pair,root/f'{prefix}ensemble_{seed}.joblib')
            scores.append(proba(pair,V))
            print(validation,prefix,seed,flush=True)
    p=np.mean(scores,axis=0).argmax(1)
    return dict(n=len(z),accuracy=accuracy_score(z,p),balanced=balanced_accuracy_score(z,p),macro_f1=f1_score(z,p,average='macro'),confusion=confusion_matrix(z,p).tolist())
if __name__=='__main__':
    result={'validation':run(True)}
    print(result,flush=True)
    result['test']=run(False)
    (root/'ensemble.json').write_text(json.dumps(result))
