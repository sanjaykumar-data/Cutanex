from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import get_db, User
import bcrypt
import jwt
from datetime import datetime, timedelta

router = APIRouter()

SECRET_KEY = "cutanex_super_secret_key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7 # 1 week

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

@router.get("/google/callback")
def google_callback(db: Session = Depends(get_db)):
    mock_email = "google_user@example.com"
    mock_id = "google_123456"
    
    db_user = db.query(User).filter(User.oauth_provider == "google", User.oauth_id == mock_id).first()
    if not db_user:
        db_user = User(email=mock_email, oauth_provider="google", oauth_id=mock_id)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        
    token = create_access_token({"sub": db_user.email})
    return {"access_token": token, "token_type": "bearer", "message": "Google Login Success"}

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
