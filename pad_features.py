"""Offline feature extraction. Use ONNX Model Zoo mobilenetv2-12.onnx."""
import sys,sqlite3,io,hashlib,time
from pathlib import Path
import numpy as np
import onnx,onnxruntime as ort
from PIL import Image
root=Path(sys.argv[1])
path=root/'m12.onnx'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5'
model=onnx.load(path)
del model.graph.node[-1]
del model.graph.output[:]
model.graph.output.append(onnx.helper.make_tensor_value_info('472',onnx.TensorProto.FLOAT,[None,1280]))
opt=ort.SessionOptions()
opt.intra_op_num_threads=5
net=ort.InferenceSession(model.SerializeToString(),opt,providers=['CPUExecutionProvider'])
import csv,zipfile
from sklearn.model_selection import StratifiedGroupKFold
archive=root/'pad.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='5873f3260631702839f231b0c2cc49e1097eb429a3f5b1d1f48a177338da6638'
z=zipfile.ZipFile(archive)
rows=list(csv.DictReader(io.StringIO(z.read('metadata.csv').decode())))
y=np.array([r['diagnostic'] for r in rows])
groups=np.array([r['patient_id'] for r in rows])
fold=np.zeros(len(y),int)
for i,(_,idx) in enumerate(StratifiedGroupKFold(6,shuffle=True,random_state=45).split(y,y,groups)):
    fold[idx]=i
assert len(set(groups))==1373
db=sqlite3.connect(root/'pad.sqlite')
db.execute('create table if not exists pad(digest text primary key, label text, fold integer, image blob)')
X=[]
digests=[]
for j in range(0,len(y),32):
    A=[]
    for k,r in enumerate(rows[j:j+32],j):
        b=z.read('images/'+Path(r['img_id']).stem+'.jpg')
        im=Image.open(io.BytesIO(b)).convert('RGB')
        digests.append(hashlib.sha256(im.tobytes()).hexdigest())
        db.execute('insert or ignore into pad values(?,?,?,?)',(hashlib.sha256(im.tobytes()).hexdigest(),r['diagnostic'],int(fold[k]),b))
        A.append(np.array(im.resize((224,224))))
    a=((np.stack(A)/255.-[.485,.456,.406])/[.229,.224,.225]).astype('f')
    X.append(net.run(None,{'input':np.ascontiguousarray(a.transpose(0,3,1,2))})[0])
db.commit()
print(db.execute('select count(*) from pad').fetchone())
from collections import Counter
duplicates=[(h,) for h,n in Counter(digests).items() if n>1]
db.executemany('update pad set fold=-1 where digest=?',duplicates)
db.commit()
valid=~np.isin(digests,[h for h, in duplicates])
print('Excluded',sum(~valid))
for split,mask in [('train',fold!=0),('test',fold==0)]:
    mask=mask & valid
    np.savez(root/('pad_'+split+'_features.npz'),X=np.vstack(X)[mask],y=y[mask],validation=fold[mask]==1)
