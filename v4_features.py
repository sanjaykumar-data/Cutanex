"""MobileNetV4 conv small frozen embeddings."""
import sys,sqlite3,io,hashlib,time
from pathlib import Path
import numpy as np
import onnx,onnxruntime as ort
from PIL import Image
root=Path(sys.argv[1])
path=root/'m4.onnx'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='ca5b8dbf490f54e83c5d72f787821565447ea94347935f6b834cf0a4af0e8d37'
model=onnx.load(path)
del model.graph.node[-1]
del model.graph.output[:]
model.graph.output.append(onnx.helper.make_tensor_value_info('/flatten/Flatten_output_0',onnx.TensorProto.FLOAT,[None,1280]))
opt=ort.SessionOptions()
opt.intra_op_num_threads=5
net=ort.InferenceSession(model.SerializeToString(),opt,providers=['CPUExecutionProvider'])
db=sqlite3.connect(root/'fed.sqlite')
start=time.time()
for split in sys.argv[2:]:
    src=db.execute('select image,label from samples where use_split=? order by source_row',(split,))
    X,y=[],[]
    while rows:=src.fetchmany(32):
        a=np.stack([np.asarray(Image.open(io.BytesIO(b)).convert('RGB').resize((224,224))) for b,l in rows])
        a=((a/255.-[.485,.456,.406])/[.229,.224,.225]).astype('f')
        X.append(net.run(None,{'pixel_values':np.ascontiguousarray(a.transpose(0,3,1,2))})[0])
        y.extend(l for b,l in rows)
        if len(y)%1600==0: print(split,len(y),time.time()-start,flush=True)
    np.savez(root/('v4_'+split+'_features.npz'),X=np.vstack(X),y=y)
