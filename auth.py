from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import get_db, User
import bcrypt
import jwt
import httpx
import os
from datetime import datetime, timedelta

router = APIRouter()

SECRET_KEY = "cutanex_super_secret_key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7 # 1 week

# --- Google OAuth Configuration ---
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "https://cutanex.vercel.app/api/auth/google/callback")
# ----------------------------------

class UserCreate(BaseModel):
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

class ForgotPassword(BaseModel):
    email: str

class ResetPassword(BaseModel):
    token: str
    new_password: str

def get_password_hash(password):
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain_password, hashed_password):
    if not hashed_password:
        return False
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

@router.post("/signup")
def signup(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed_password = get_password_hash(user.password)
    new_user = User(email=user.email, hashed_password=hashed_password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    token = create_access_token({"sub": new_user.email})
    return {"access_token": token, "token_type": "bearer"}

@router.post("/login")
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if not db_user or not verify_password(user.password, db_user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    token = create_access_token({"sub": db_user.email})
    return {"access_token": token, "token_type": "bearer"}

@router.post("/forgot-password")
def forgot_password(payload: ForgotPassword, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == payload.email).first()
    if not db_user:
        return {"message": "If that email exists, a reset link has been sent."}
    
    reset_token = create_access_token({"sub": db_user.email, "type": "reset"})
    print(f"\n{'='*50}\nPASSWORD RESET LINK FOR {db_user.email}:\nhttp://localhost:5173/reset-password?token={reset_token}\n{'='*50}\n")
    return {"message": "If that email exists, a reset link has been sent."}

@router.post("/reset-password")
def reset_password(payload: ResetPassword, db: Session = Depends(get_db)):
    try:
        data = jwt.decode(payload.token, SECRET_KEY, algorithms=[ALGORITHM])
        email = data.get("sub")
        token_type = data.get("type")
        if not email or token_type != "reset":
            raise ValueError()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or expired reset token")
        
    db_user = db.query(User).filter(User.email == email).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="User not found")
        
    db_user.hashed_password = get_password_hash(payload.new_password)
    db.commit()
    return {"message": "Password successfully reset"}

@router.get("/google/login")
def google_login():
    auth_url = (
        f"https://accounts.google.com/o/oauth2/v2/auth?"
        f"client_id={GOOGLE_CLIENT_ID}&"
        f"redirect_uri={GOOGLE_REDIRECT_URI}&"
        f"response_type=code&"
        f"scope=openid%20email%20profile&"
        f"access_type=offline"
    )
    return RedirectResponse(url=auth_url)

@router.get("/google/callback")
async def google_callback(code: str, db: Session = Depends(get_db)):
    token_url = "https://oauth2.googleapis.com/token"
    token_data = {
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": GOOGLE_REDIRECT_URI,
    }
    
    async with httpx.AsyncClient() as client:
        token_res = await client.post(token_url, data=token_data)
        if token_res.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to authenticate with Google")
            
        access_token = token_res.json().get("access_token")
        
        userinfo_res = await client.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"}
        )
        if userinfo_res.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to fetch user info")
            
        user_info = userinfo_res.json()
        
    email = user_info.get("email")
    google_id = user_info.get("id")
    
    db_user = db.query(User).filter(User.oauth_provider == "google", User.oauth_id == google_id).first()
    if not db_user:
        # Link to existing email if one exists, otherwise create new
        db_user = db.query(User).filter(User.email == email).first()
        if db_user:
            db_user.oauth_provider = "google"
            db_user.oauth_id = google_id
        else:
            db_user = User(email=email, oauth_provider="google", oauth_id=google_id)
            db.add(db_user)
        db.commit()
        db.refresh(db_user)
        
    token = create_access_token({"sub": db_user.email})
    
    # Redirect back to the frontend with the token in the URL query string
    return RedirectResponse(url=f"/?token={token}")

@router.get("/github/callback")
def github_callback(db: Session = Depends(get_db)):
    mock_email = "github_user@example.com"
    mock_id = "github_987654"
    
    db_user = db.query(User).filter(User.oauth_provider == "github", User.oauth_id == mock_id).first()
    if not db_user:
        db_user = User(email=mock_email, oauth_provider="github", oauth_id=mock_id)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        
    token = create_access_token({"sub": db_user.email})
    return {"access_token": token, "token_type": "bearer", "message": "GitHub Login Success"}
