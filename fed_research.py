"""Offline only. flwrlabs/fed-isic2019, CC BY-NC 4.0. Never mix with HAM10000."""
import hashlib, json, sqlite3, sys, io
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
from catboost import CatBoostClassifier

root=Path(sys.argv[1])
db=sqlite3.connect(root/'fed.sqlite')
db.execute('CREATE TABLE IF NOT EXISTS samples(source_split text, source_row integer, center_id integer,label integer,digest text,use_split text,image blob,primary key(source_split,source_row))')
seen=set()
for split,n in [('test',4650),('train',18597)]:
    file=root/('fed'+split)
    t=pq.read_table(file)
    assert len(t)==n
    for i,r in enumerate(t.to_pylist()):
        b=r['image']['bytes']
        im=Image.open(io.BytesIO(b)).convert('RGB')
        digest=hashlib.sha256(im.tobytes()).hexdigest()
        use='duplicate' if digest in seen else split
        seen.add(digest)
        db.execute('INSERT OR REPLACE INTO samples VALUES (?,?,?,?,?,?,?)',(split,i,r['center'],r['label'],digest,use,b))
db.commit()
print(db.execute('select use_split,count(*),count(distinct label) from samples group by use_split').fetchall(),flush=True)

def extract(split):
    X,y=[],[]
    for b,label in db.execute('select image,label from samples where use_split=? order by source_row',(split,)):
        im=Image.open(io.BytesIO(b)).convert('RGB').resize((32,32))
        a=np.asarray(im,float)
        p=a.reshape(4,8,4,8,3)
        mean=p.mean((1,3))
        std=p.std((1,3))
        edge=abs(np.diff(a,axis=0))
        X.append(np.concatenate([mean.ravel(),std.ravel(),np.percentile(a,[5,25,50,75,95],axis=(0,1)).ravel(),edge.mean((0,1)),edge.std((0,1)),(mean[1:3,1:3].mean((0,1))-mean.mean((0,1)))]))
        y.append(label)
    return np.array(X),np.array(y)

X,y=extract('train')
model=CatBoostClassifier(iterations=300,learning_rate=.13,depth=6,random_seed=42,thread_count=6,allow_writing_files=False,verbose=50)
model.fit(X,y)
model.save_model(str(root/'fed.cbm'))
V,z=extract('test')
pred=model.predict(V).ravel()
metrics=dict(train=len(y),test=len(z),accuracy=accuracy_score(z,pred),balanced=balanced_accuracy_score(z,pred),macro_f1=f1_score(z,pred,average='macro'),confusion=confusion_matrix(z,pred).tolist())
(root/'fed_metrics.json').write_text(json.dumps(metrics))
print(metrics)
