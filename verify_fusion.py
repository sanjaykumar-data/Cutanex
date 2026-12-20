"""Verify offline research checkpoints on saved test features only."""
import joblib,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
root=Path(sys.argv[1])
def read(prefix,e):
    f=np.load(root/(prefix+'test_features.npz'))
    s,m=joblib.load(root/(prefix+str(e)+'_mlp.joblib'))
    return m.predict_proba(s.transform(f['X']).clip(-5,5)),f['y']
for name,c in json.loads((root/'fusion.json').read_text()).items():
    a,y=read('',c['epoch'])
    b,z=read('v4_',c['epoch'])
    assert np.array_equal(y,z)
    w=c['v4_weight']
    pred=(((1-w)*a+w*b)/np.asarray(c['frequency'])**c['power']).argmax(1)
    assert confusion_matrix(y,pred).tolist()==c['confusion']
    print(name,len(y),int(sum(pred==y)),np.mean(pred==y),c['balanced_accuracy'],c['macro_f1'])
