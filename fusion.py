"""Compare two frozen image backbones and a probability ensemble on the same split."""
import sys,json,joblib
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
root=Path(sys.argv[1])
def data(name,role):
    a=np.load(root/(name+role+'_features.npz'))
    return a['X'],a['y']
def learn(x,y,epochs,seed):
    scale=StandardScaler()
    x=scale.fit_transform(x).clip(-5,5)
    net=MLPClassifier(hidden_layer_sizes=(192,),batch_size=256,alpha=.1,learning_rate_init=.001,random_state=seed)
    for i in range(epochs):
        net.partial_fit(x,y,classes=np.arange(8))
        yield scale,net
def proba(pair,x):
    s,m=pair
    return m.predict_proba(s.transform(x).clip(-5,5))
def validate(prefix):
    X,y=data(prefix,'train')
    fit,val=train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=42)
    preds=[]
    for pair in learn(X[fit],y[fit],12,42):
        preds.append(proba(pair,X[val]))
    np.savez(root/(prefix+'curve.npz'),p=preds,y=y[val],freq=np.bincount(y[fit])/len(fit))
    print(prefix, max(accuracy_score(y[val],p.argmax(1)) for p in preds),flush=True)
if __name__=='__main__' and len(sys.argv)>2:
    validate(sys.argv[2])

def select():
    a,b=[np.load(root/(s+'curve.npz')) for s in ('','v4_')]
    assert np.array_equal(a['y'],b['y'])
    y=a['y']
    best={}
    for w in [0,.25,.5,.75,1]:
        for epoch,p in enumerate((1-w)*a['p']+w*b['p'],1):
            for power in [0,.25,.5,.75,1]:
                pred=np.argmax(p/a['freq']**power,axis=1)
                recalls=np.bincount(y[y==pred],minlength=8)/np.bincount(y)
                acc=float(np.mean(pred==y))
                bal=float(recalls.mean())
                for key,score in [('accuracy',acc),('balanced',(acc+bal)/2)]:
                    if key not in best or score>best[key]['objective']:
                        best[key]=dict(objective=score,epoch=epoch,v4_weight=w,power=power,validation_accuracy=acc,validation_balanced=bal)
    return best

def train():
    best=select()
    print(best,flush=True)
    probs={}
    for prefix in ('','v4_'):
        X,y=data(prefix,'train')
        V,z=data(prefix,'test')
        if prefix=='':
            labels=y,z
        else:
            assert np.array_equal(y,labels[0]) and np.array_equal(z,labels[1])
        epochs={v['epoch'] for v in best.values()}
        for epoch,pair in enumerate(learn(X,y,max(epochs),42),1):
            if epoch in epochs:
                joblib.dump(pair,root/(prefix+str(epoch)+'_mlp.joblib'))
                probs[prefix,epoch]=proba(pair,V)
    for name,c in best.items():
        w,e=c['v4_weight'],c['epoch']
        freq=np.bincount(y)/len(y)
        p=((1-w)*probs['',e]+w*probs['v4_',e])/freq**c['power']
        pred=p.argmax(1)
        c.update(frequency=freq.tolist(),test_accuracy=accuracy_score(z,pred),balanced_accuracy=balanced_accuracy_score(z,pred),macro_f1=f1_score(z,pred,average='macro'),confusion=confusion_matrix(z,pred).tolist())
    (root/'fusion.json').write_text(json.dumps(best,indent=2))
if __name__=='__main__' and len(sys.argv)==2:
    train()
