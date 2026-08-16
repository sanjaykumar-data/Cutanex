import io
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from predict import predict_from_image, predict_disease
from pydantic import BaseModel
from typing import Dict
from PIL import Image
from auth import router as auth_router

app = FastAPI(title="CutaneX Diagnostics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router, prefix="/api/auth", tags=["auth"])

class SymptomPayload(BaseModel):
    itching: int = 0
    rash: int = 0
    skin_peeling: int = 0
    dry_skin: int = 0
    fever: int = 0
    redness: int = 0
    blisters: int = 0
    pain: int = 0
    spreading: int = 0
    odor: int = 0
    scaling: int = 0
    swelling: int = 0

@app.post("/api/predict/image")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    result = predict_from_image(image)
    if result:
        return result
    return {"error": "Prediction failed."}

@app.post("/api/predict/symptoms")
async def analyze_symptoms(payload: Dict[str, int]):
    prediction = predict_disease(payload)
    if prediction:
        return {"prediction": prediction}
    return {"error": "Symptom prediction failed."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
