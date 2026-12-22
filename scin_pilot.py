"""Private training-only SCIN pilot. See TRANSFER.md for license and scope."""
import ast, csv, hashlib, io, re, sys, urllib.request
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
root=Path(sys.argv[1]).resolve()
d=root/'scin'
classes=['Eczema','Urticaria','Allergic Contact Dermatitis','Folliculitis','Insect Bite','Herpes Zoster','Psoriasis','Tinea']
def candidates():
    labels={r['case_id']:ast.literal_eval(r['weighted_skin_condition_label'] or '{}') for r in csv.DictReader((d/'labels.csv').open())}
    seen=set()
    for row in csv.DictReader((d/'cases.csv').open()):
        case=row['case_id']
        label=labels.get(case)
        if not label or case in seen or max(label.values())<0.6: continue
        name=max(label,key=label.get)
        if name not in classes: continue
        if any(row['body_parts_'+k]=='YES' for k in ['head_or_neck','genitalia_or_groin','buttocks']): continue
        for i in range(1,4):
            key='image_'+str(i)
            path=row[key+'_path']
            if row[key+'_shot_type']=='CLOSE_UP' and re.fullmatch(r'dataset/images/-?\d+\.png',path):
                seen.add(case)
                yield path,name
                break

def fetch(pair):
    path,label=pair
    dest=d/(hashlib.sha256(path.encode()).hexdigest()+'.png')
    try:
        if not dest.is_file():
            with urllib.request.urlopen('https://storage.googleapis.com/dx-scin-public-data/'+path,timeout=15) as f:
                raw=f.read(16000001)
            if len(raw)>16000000: return
            with Image.open(io.BytesIO(raw),formats=['PNG']) as im:
                if im.width*im.height>25000000 or min(im.size)<224: return
                im.convert('RGB').resize((224,224)).save(dest)
        return dest,label
    except (ValueError,OSError):
        return
if __name__=='__main__' and sys.argv[2]=='fetch':
    pairs=list(candidates())
    print(Counter(y for _,y in pairs),flush=True)
    with ThreadPoolExecutor(10) as pool:
        for i,r in enumerate(pool.map(fetch,pairs)):
            if i%50==0: print(i,len(list(d.glob('*.png'))),flush=True)
    print(len(list(d.glob('*.png'))))

def train():
    import onnx,onnxruntime as ort,json
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import normalize
    raw=(root/'m4.onnx').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='ca5b8dbf490f54e83c5d72f787821565447ea94347935f6b834cf0a4af0e8d37'
    m=onnx.load_from_string(raw)
    del m.graph.node[-1]
    del m.graph.output[:]
    m.graph.output.append(onnx.helper.make_tensor_value_info('/flatten/Flatten_output_0',onnx.TensorProto.FLOAT,[None,1280]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    model=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    seen=set()
    from scipy.spatial.distance import cdist
    thumbs=np.empty((8*sum(1 for _ in candidates()),32*32*3),dtype='d')
    ys=[]
    embeddings=[]
    counts=Counter()
    for path,label in candidates():
        dest=d/(hashlib.sha256(path.encode()).hexdigest()+'.png')
        if not dest.exists(): continue
        with Image.open(dest) as im:
            arr=np.asarray(im.convert('RGB'))
            thumb=np.array(im.resize((32,32)),dtype='f')
        assert arr.shape==(224,224,3)
        h=hashlib.sha256(arr.tobytes()).hexdigest()
        if h in seen or (seen and cdist(thumbs[:8*len(seen)],thumb.reshape(1,-1),'cityblock').min()<=5*thumb.size):
            counts['excluded']+=1
            continue
        seen.add(h)
        thumbs[8*(len(seen)-1):8*len(seen)]=np.stack([np.rot90(t,k).ravel() for t in [thumb,thumb[:,::-1]] for k in range(4)])
        cache=dest.with_suffix('.npy')
        if not cache.exists():
            a=((arr/255.-[.485,.456,.406])/[.229,.224,.225]).astype('f')
            x=model.run(None,{'pixel_values':np.ascontiguousarray(a.transpose(2,0,1)[None])})[0][0]
            np.save(cache,x)
        embeddings.append(np.load(cache))
        ys.append(label)
        counts[label]+=1
    assert set(ys)==set(classes)
    # No tuning, test split, probability calibration or clinical decision threshold.
    X=normalize(np.stack(embeddings))
    clf=LogisticRegression(C=5.,class_weight='balanced',max_iter=800).fit(X,ys)
    assert np.isfinite(clf.decision_function(X)).all()
    np.savez(d/'pilot.npz',coef=clf.coef_,intercept=clf.intercept_,classes=clf.classes_)
    report=dict(training=len(ys),counts=dict(counts),test=None,source='SCIN',scope='offline pilot only')
    (d/'summary.json').write_text(json.dumps(report))
    print(report)

if __name__=='__main__' and sys.argv[2]=='train':
    train()
