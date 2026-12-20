"""Offline research only. Place jafermarq/dermamnist 28px parquet files in a private directory as train.parquet and val.parquet. Never deploy these data."""
import hashlib, io, sqlite3, sys, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from joblib import dump

root = Path(sys.argv[1])
db = sqlite3.connect(root/'derma.sqlite')
db.execute('CREATE TABLE IF NOT EXISTS images (digest TEXT PRIMARY KEY, split TEXT, label INTEGER, info TEXT, png BLOB)')
for split, count in [('train',7007), ('val',1003)]:
    table = pq.read_table(root/(split+'.parquet'))
    assert len(table)==count
    for r in table.to_pylist():
        png = r['image']['bytes']
        img = Image.open(io.BytesIO(png)).convert('RGB')
        assert img.size==(28,28)
        db.execute('INSERT OR IGNORE INTO images VALUES (?,?,?,?,?)',(hashlib.sha256(img.tobytes()).hexdigest(),split,r['label'],r['info'],png))
db.commit()
def data(split):
    X,y=[],[]
    for png,label in db.execute('SELECT png,label FROM images WHERE split=?',(split,)):
        a=np.asarray(Image.open(io.BytesIO(png)).convert('RGB'),float)
        p=a.reshape(4,7,4,7,3)
        X.append(np.r_[p.mean((1,3)).flatten(),p.std((1,3)).flatten(),np.percentile(a,[5,50,95],axis=(0,1)).flatten()])
        y.append(label)
    return X,y
X,y=data('train')
V,z=data('val')
m=ExtraTreesClassifier(n_estimators=180,n_jobs=3,random_state=42).fit(X,y)
pred=m.predict(V)
print(json.dumps(dict(train=len(y),validation=len(z),accuracy=accuracy_score(z,pred),balanced=balanced_accuracy_score(z,pred),macro_f1=f1_score(z,pred,average='macro'))),flush=True)
dump(m,root/'baseline.joblib',compress=2)

from catboost import CatBoostClassifier
cb=CatBoostClassifier(iterations=240, depth=5, learning_rate=.13,thread_count=5,random_seed=42,verbose=False,allow_writing_files=False)
cb.fit(X,y,eval_set=(V,z))
cb.save_model(str(root/'derma.cbm'))
def evaluate(x,y):
    scores=(m.predict_proba(x)+cb.predict_proba(x))/2
    pred=scores.argmax(1)
    print(json.dumps(dict(n=len(y),accuracy=accuracy_score(y,pred),balanced=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'))),flush=True)
evaluate(V,z)
# External 224px mirror downsampled to 28px. No patient identifiers available.
table=pq.read_table(root/'test224')
assert len(table)==2005
names=dict(db.execute('select distinct label,info from images'))
for r in table.to_pylist():
    label=r['label'][0]
    img=Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')
    assert img.size==(224,224)
    img=img.resize((28,28),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    img.save(buf,format='PNG')
    db.execute('INSERT OR IGNORE INTO images VALUES (?,?,?,?,?)',(hashlib.sha256(img.tobytes()).hexdigest(),'test',label,names[label],buf.getvalue()))
db.commit()
evaluate(*data('test'))
