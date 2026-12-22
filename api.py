"""CutaneX educational research prototype; no unvalidated patient predictions."""
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from auth import router as auth_router, current_user, same_origin
from database import User, get_engine
from research_demo import demo_result, model_status

app = FastAPI(title="CutaneX Research API", docs_url=None, redoc_url=None, openapi_url=None)
from server_scan import router as scan_router
app.include_router(scan_router)
app.include_router(auth_router, prefix="/api/auth", tags=["auth"])

@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response

@app.exception_handler(SQLAlchemyError)
async def database_error(_: Request, exc: SQLAlchemyError):
    # Do not return connection strings or database details to visitors.
    return JSONResponse(status_code=503, content={"detail": "Database temporarily unavailable."})

@app.get("/api/health")
def health():
    return {"status": "ok", "mode": "research", "model": model_status()}

@app.get("/api/health/database")
def database_health():
    with get_engine().connect() as connection:
        connection.execute(text("SELECT 1 FROM users LIMIT 1"))
    return {"database": "connected"}

@app.get("/api/research/status")
def research_status(_: User = Depends(current_user)):
    return model_status()

@app.post("/api/research/demo/{case_id}")
def research_demo(case_id: int, request: Request, _: User = Depends(current_user)):
    same_origin(request)
    try:
        return demo_result(case_id)
    except (ValueError, OSError, KeyError):
        raise HTTPException(503, "Research demo unavailable.")

@app.post("/api/predict/image")
@app.post("/api/predict/symptoms")
def unvalidated_prediction(_: User = Depends(current_user)):
    # No body is read or stored. No patient data accepted before validation.
    raise HTTPException(503, "Patient predictions are unavailable until independent clinical validation.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000)
