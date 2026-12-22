"""Authenticated research inference. No image or score persistence."""
import hashlib
import io
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from auth import current_user, same_origin, rate_limit
from database import get_db, get_engine, User

router = APIRouter()
MODEL_KEY = "cx-v4-05311cd5"
CHECKSUM = "05311cd564810855aed6dc3dfb2c73eb136b6a1dcf9915853d63786d10791107"
MAX_BYTES = 4_000_000
_lock = threading.Lock()
_session = None

def model():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort
            with get_engine().connect() as conn:
                parts = conn.execute(text(
                    "SELECT payload FROM cutanex_model_parts WHERE model_key=:key ORDER BY part_no"
                ), {"key": MODEL_KEY}).scalars()
                raw = b"".join(parts)
            if hashlib.sha256(raw).hexdigest() != CHECKSUM:
                raise RuntimeError("Model integrity check failed")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            _session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        return _session

def infer(tensor):
    import numpy as np
    scores = model().run(["scores"], {"pixel_values":tensor})[0][0]
    if scores.shape != (8,) or not np.isfinite(scores).all() or scores.min()<0 or abs(scores.sum()-1)>.001:
        raise RuntimeError("Invalid research output")
    return scores.tolist()

def analyze(payload):
    import numpy as np
    from PIL import Image, ImageOps
    try:
        with Image.open(io.BytesIO(payload),formats=['JPEG']) as src:
            if min(src.size)<224 or max(src.size)>1280:
                raise HTTPException(422,"Use a research image between 224 and 1280 pixels on each side.")
            image = ImageOps.exif_transpose(src).convert("RGB").resize((224,224),Image.Resampling.BICUBIC)
            x = np.asarray(image,dtype=np.float32)/255.
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise HTTPException(422,"Unreadable JPEG. Choose another image.") from None
    gray=x @ np.array([.2126,.7152,.0722])
    if not .15<=gray.mean()<=.94 or gray.std()<.025:
        raise HTTPException(422,"Image is too dark, bright or uniform to compare.")
    batch=((x-[.485,.456,.406])/[.229,.224,.225]).astype('f').transpose(2,0,1)[None]
    return infer(batch)

@router.get("/api/health/scan")
def scan_health():
    try:
        import numpy as np
        scores=infer(np.zeros((1,3,224,224),dtype='f'))
        return {"ready":True,"classes":len(scores),"model":MODEL_KEY,"clinical":False}
    except Exception as exc:
        print("Scan health failure",type(exc).__name__)
        raise HTTPException(503,"Research model unavailable.") from None

@router.post("/api/research/scan")
async def scan(request: Request,user: User=Depends(current_user),db: Session=Depends(get_db)):
    same_origin(request)
    if request.headers.get("x-research-consent")!="yes":
        raise HTTPException(400,"Confirm research permission first.")
    if request.headers.get("content-type")!="image/jpeg":
        raise HTTPException(415,"Expected JPEG.")
    size=request.headers.get("content-length","")
    if size and (not size.isdecimal() or len(size)>9 or int(size)>MAX_BYTES):
        raise HTTPException(413,"Image is too large.")
    await run_in_threadpool(rate_limit,db,request,"research-scan",str(user.id),30)
    payload=bytearray()
    async for part in request.stream():
        if len(payload)+len(part)>MAX_BYTES:
            raise HTTPException(413,"Image is too large.")
        payload.extend(part)
    try:
        scores=await run_in_threadpool(analyze,payload)
        return {"scores":scores,"model":MODEL_KEY,"clinical":False,"saved":False}
    except HTTPException:
        raise
    except Exception as exc:
        print("Scan failed",type(exc).__name__)
        raise HTTPException(503,"Research model temporarily unavailable. Please retry.") from None
