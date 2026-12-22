"""Offline PAD-UFES-20 only. Use private pad.sqlite folds from pad_features.py."""
from pathlib import Path
import io, hashlib, sqlite3, sys
import numpy as np
from PIL import Image

def extract(root):
    import onnx, onnxruntime as ort
    db=sqlite3.connect((root/'pad.sqlite').as_uri()+'?mode=ro',uri=True)
    rows=db.execute('select digest,fold,label,image from pad where fold>=0 order by digest').fetchall()
    assert len(rows)==2266 and len({r[0] for r in rows})==len(rows)
    models=[]
    for path,sha,out in [
        ('m4.onnx','ca5b8dbf490f54e83c5d72f787821565447ea94347935f6b834cf0a4af0e8d37','/flatten/Flatten_output_0'),
        ('m12.onnx','c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5','472')]:
        raw=(root/path).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha
        m=onnx.load_from_string(raw)
        del m.graph.node[-1]
        del m.graph.output[:]
        m.graph.output.append(onnx.helper.make_tensor_value_info(out,onnx.TensorProto.FLOAT,[None,1280]))
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=3
        models.append(ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider']))
    X=[]
    for start in range(0,len(rows),24):
        batch=[]
        for digest,_,_,b in rows[start:start+24]:
            image=Image.open(io.BytesIO(b)).convert('RGB')
            assert hashlib.sha256(image.tobytes()).hexdigest()==digest
            batch.append(np.asarray(image.resize((224,224))))
        a=((np.stack(batch)/255.-[.485,.456,.406])/[.229,.224,.225]).astype('f')
        a=np.ascontiguousarray(a.transpose(0,3,1,2))
        X.append(np.hstack([m.run(None,{m.get_inputs()[0].name:a})[0] for m in models]))
        if start%240==0: print(start,flush=True)
    np.savez(root/'pad_backbones.npz',X=np.vstack(X),fold=[r[1] for r in rows],y=[r[2] for r in rows])

if __name__=='__main__' and sys.argv[2]=='extract':
    extract(Path(sys.argv[1]).resolve())

def train(root):
    import json,joblib
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
    from sklearn.preprocessing import normalize
    from sklearn.svm import SVC
    data=np.load(root/'pad_backbones.npz')
    fold,y=data['fold'],data['y']
    tr,va,te=fold>=2,fold==1,fold==0
    assert tuple(map(np.sum,(tr,va,te)))==(1518,377,371)
    labels=np.unique(y[tr])
    assert labels.tolist()==['ACK','BCC','MEL','NEV','SCC','SEK']
    a,b=np.split(data['X'],2,axis=1)
    x=normalize(np.hstack([normalize(a),normalize(b)]))
    def metrics(mask,pred):
        return dict(accuracy=accuracy_score(y[mask],pred),
                    balanced=balanced_accuracy_score(y[mask],pred),
                    macro_f1=f1_score(y[mask],pred,average='macro'),
                    confusion=confusion_matrix(y[mask],pred,labels=labels).tolist())
    def make(c,weight):
        return SVC(C=c,kernel='rbf',gamma=1.,class_weight=weight)
    trials=[]
    for c in (1,4,16,64):
        for w in (None,'balanced'):
            model=make(c,w).fit(x[tr],y[tr])
            m=metrics(va,model.predict(x[va]))
            trials.append(dict(c=c,weight=w,metric=m,objective=(m['balanced']+m['accuracy']+m['macro_f1'])/3))
    best=max(trials,key=lambda r:r['objective'])
    final=make(best['c'],best['weight']).fit(x[~te],y[~te])
    joblib.dump(final,root/'pad_svc.joblib')
    report=dict(labels=labels.tolist(),validation=best,reused_test=metrics(te,final.predict(x[te])),trials=trials)
    (root/'pad_trial.json').write_text(json.dumps(report))
    print(best,report['reused_test'])

if __name__=='__main__' and sys.argv[2]=='train':
    train(Path(sys.argv[1]).resolve())
