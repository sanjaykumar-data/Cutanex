"""Same-origin, cookie-based authentication. No access tokens in frontend URLs."""
import base64
import hashlib
import hmac
import os
import re
import secrets
import smtplib
import ssl
import time
from email.message import EmailMessage
from urllib.parse import urlencode, urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database import PasswordReset, SessionToken, User, get_db

router = APIRouter()
SESSION_COOKIE = "cutanex_session"
SESSION_TTL = 8 * 60 * 60
GOOGLE_STATE = "cutanex_oauth_state"
GOOGLE_VERIFIER = "cutanex_oauth_verifier"
DEFAULT_ORIGIN = "https://cutanex.vercel.app"

class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=128)

class ForgotPassword(BaseModel):
    email: str = Field(max_length=254)

class ResetPassword(BaseModel):
    token: str = Field(min_length=20, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)

def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()

def normalized_email(email: str) -> str:
    email = email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(422, "Enter a valid email address.")
    return email

def password_hash(password: str) -> str:
    if len(password) < 12:
        raise HTTPException(422, "Use at least 12 characters.")
    salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${key.hex()}"

def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        algorithm, salt, expected = stored.split("$")
        if algorithm != "scrypt":
            return False
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, bytes.fromhex(expected))
    except (ValueError, TypeError):
        return False

def secure_cookie(request: Request) -> bool:
    return bool(os.getenv("VERCEL")) or request.url.scheme == "https"

def set_cookie(response: Response, request: Request, name: str, value: str, age: int) -> None:
    response.set_cookie(name, value, max_age=age, httponly=True, secure=secure_cookie(request),
                        samesite="lax", path="/")

def same_origin(request: Request) -> None:
    # Browser POST requests must originate from this application. Reject cross-site forms.
    origin = request.headers.get("origin")
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site request rejected.")
    if origin:
        expected = urlsplit(str(request.base_url))
        incoming = urlsplit(origin)
        if incoming.netloc != expected.netloc:
            raise HTTPException(403, "Cross-site request rejected.")

def rate_limit(db: Session, request: Request, purpose: str, identifier: str, limit: int = 8) -> None:
    now = int(time.time())
    bucket = now // 900
    # Hash the IP and identifier so no raw IP address is stored.
    ip = request.client.host if request.client else "unknown"
    key = digest(f"{purpose}:{ip}:{identifier}")
    result = db.execute(text("""
        INSERT INTO auth_rate_limits (key, bucket, hits) VALUES (:key, :window, 1)
        ON CONFLICT (key) DO UPDATE SET
          hits = CASE WHEN auth_rate_limits.bucket = :window THEN auth_rate_limits.hits + 1 ELSE 1 END,
          bucket = :window
        RETURNING hits
    """), {"key": key, "window": bucket}).scalar_one()
    db.commit()
    if result > limit:
        raise HTTPException(429, "Too many attempts. Please try again later.")

def start_session(db: Session, request: Request, response: Response, user: User) -> None:
    token = secrets.token_urlsafe(32)
    old_token = request.cookies.get(SESSION_COOKIE)
    if old_token:
        db.query(SessionToken).filter(SessionToken.digest == digest(old_token)).delete()
    db.add(SessionToken(digest=digest(token), user_id=user.id, expires_at=int(time.time()) + SESSION_TTL))
    db.commit()
    set_cookie(response, request, SESSION_COOKIE, token, SESSION_TTL)

def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = request.cookies.get(SESSION_COOKIE)
    if not token or len(token) > 128:
        raise HTTPException(401, "Sign in to continue.")
    entry = db.get(SessionToken, digest(token))
    if not entry or entry.expires_at <= int(time.time()):
        raise HTTPException(401, "Your session has expired.")
    user = db.get(User, entry.user_id)
    if not user:
        raise HTTPException(401, "Sign in to continue.")
    return user

@router.get("/session")
def session(user: User = Depends(current_user)):
    return {"authenticated": True, "email": user.email}

@router.post("/signup")
def signup(payload: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    same_origin(request)
    email = normalized_email(payload.email)
    rate_limit(db, request, "signup", email, 5)
    if db.query(User).filter_by(email=email).first():
        raise HTTPException(409, "Account already exists. Sign in instead.")
    user = User(email=email, hashed_password=password_hash(payload.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Account already exists. Sign in instead.")
    start_session(db, request, response, user)
    return {"authenticated": True}

@router.post("/login")
def login(payload: Credentials, request: Request, response: Response, db: Session = Depends(get_db)):
    same_origin(request)
    email = normalized_email(payload.email)
    rate_limit(db, request, "login", email)
    user = db.query(User).filter_by(email=email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(401, "Invalid email or password.")
    start_session(db, request, response, user)
    return {"authenticated": True}

@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    same_origin(request)
    token = request.cookies.get(SESSION_COOKIE)
    if token and len(token) <= 128:
        db.query(SessionToken).filter_by(digest=digest(token)).delete()
        db.commit()
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"authenticated": False}

def google_config():
    return (
        os.getenv("GOOGLE_CLIENT_ID", ""),
        os.getenv("GOOGLE_CLIENT_SECRET", ""),
        os.getenv("GOOGLE_REDIRECT_URI", DEFAULT_ORIGIN + "/api/auth/google/callback"),
    )

@router.get("/providers")
def providers(request: Request):
    client_id, secret, redirect = google_config()
    # OAuth callback must be on the same host as its state cookie.
    return {"google": bool(client_id and secret and urlsplit(redirect).netloc == request.url.netloc),
            "password_reset": bool(os.getenv("SMTP_HOST") and os.getenv("SMTP_FROM"))}

@router.get("/google/login")
def google_login(request: Request):
    client_id, secret, redirect = google_config()
    if not client_id or not secret or urlsplit(redirect).netloc != request.url.netloc:
        return RedirectResponse("/?auth_error=google_unavailable", status_code=303)
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    params = {"client_id": client_id, "redirect_uri": redirect, "response_type": "code",
              "scope": "openid email profile", "state": state, "code_challenge": challenge,
              "code_challenge_method": "S256", "prompt": "select_account"}
    response = RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params), status_code=303)
    set_cookie(response, request, GOOGLE_STATE, state, 600)
    set_cookie(response, request, GOOGLE_VERIFIER, verifier, 600)
    return response

def callback_redirect(error: str | None = None):
    response = RedirectResponse("/" + ("?auth_error=" + error if error else ""), status_code=303)
    response.delete_cookie(GOOGLE_STATE, path="/")
    response.delete_cookie(GOOGLE_VERIFIER, path="/")
    return response

@router.get("/google/callback")
async def google_callback(request: Request, code: str = "", state: str = "", error: str = "",
                          db: Session = Depends(get_db)):
    expected = request.cookies.get(GOOGLE_STATE, "")
    verifier = request.cookies.get(GOOGLE_VERIFIER, "")
    if error or not code or not state or not expected or not verifier or not hmac.compare_digest(state, expected):
        return callback_redirect("google_state")
    client_id, secret, redirect = google_config()
    if not client_id or not secret:
        return callback_redirect("google_unavailable")
    try:
        async with httpx.AsyncClient(timeout=12) as client:
            tokens = await client.post("https://oauth2.googleapis.com/token", data={
                "client_id": client_id, "client_secret": secret, "code": code,
                "grant_type": "authorization_code", "redirect_uri": redirect, "code_verifier": verifier})
            tokens.raise_for_status()
            access = tokens.json()["access_token"]
            profile = await client.get("https://openidconnect.googleapis.com/v1/userinfo",
                                       headers={"Authorization": f"Bearer {access}"})
            profile.raise_for_status()
            info = profile.json()
        if info.get("email_verified") is not True or not info.get("sub"):
            return callback_redirect("google_unverified")
        email = normalized_email(info["email"])
        subject = str(info["sub"])
        user = db.query(User).filter_by(oauth_provider="google", oauth_id=subject).first()
        if not user:
            # Do not link accounts implicitly based on an email string.
            if db.query(User).filter_by(email=email).first():
                return callback_redirect("account_exists")
            user = User(email=email, oauth_provider="google", oauth_id=subject)
            db.add(user)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                return callback_redirect("account_exists")
        response = callback_redirect()
        start_session(db, request, response, user)
        return response
    except (httpx.HTTPError, KeyError, ValueError, HTTPException):
        return callback_redirect("google_failed")

@router.get("/github/login")
@router.get("/github/callback")
def github_disabled():
    # Previous callback created a shared mock account. Never mint that account.
    raise HTTPException(501, "GitHub login is not configured. Use Google or email.")

@router.post("/forgot-password")
def forgot_password(payload: ForgotPassword, request: Request, db: Session = Depends(get_db)):
    same_origin(request)
    host, sender = os.getenv("SMTP_HOST"), os.getenv("SMTP_FROM")
    if not host or not sender:
        raise HTTPException(503, "Password reset email is not configured yet.")
    email = normalized_email(payload.email)
    rate_limit(db, request, "reset", email, 3)
    user = db.query(User).filter_by(email=email).first()
    if user and user.hashed_password:
        token = secrets.token_urlsafe(32)
        db.query(PasswordReset).filter_by(user_id=user.id).delete()
        db.add(PasswordReset(digest=digest(token), user_id=user.id, expires_at=int(time.time()) + 900))
        db.commit()
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = sender, email, "CutaneX password reset"
        origin = os.getenv("APP_ORIGIN", DEFAULT_ORIGIN)
        msg.set_content(f"Reset your CutaneX password: {origin}/?reset={token}\nThis link expires in 15 minutes.")
        try:
            with smtplib.SMTP_SSL(host, int(os.getenv("SMTP_PORT", "465")), context=ssl.create_default_context(), timeout=10) as smtp:
                if os.getenv("SMTP_USER"):
                    smtp.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
                smtp.send_message(msg)
        except (OSError, smtplib.SMTPException, KeyError):
            # Generic response avoids disclosing that an account exists.
            pass
    return {"message": "If this account supports password reset, a link will be emailed."}

@router.post("/reset-password")
def reset_password(payload: ResetPassword, request: Request, db: Session = Depends(get_db)):
    same_origin(request)
    entry = db.get(PasswordReset, digest(payload.token))
    if not entry or entry.expires_at <= int(time.time()):
        raise HTTPException(400, "Invalid or expired reset link.")
    user = db.get(User, entry.user_id)
    if not user or not user.hashed_password:
        raise HTTPException(400, "Invalid or expired reset link.")
    user.hashed_password = password_hash(payload.new_password)
    db.query(PasswordReset).filter_by(user_id=user.id).delete()
    db.query(SessionToken).filter_by(user_id=user.id).delete()
    db.commit()
    return {"message": "Password updated. Sign in again."}
