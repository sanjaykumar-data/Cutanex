"""Persistent PostgreSQL in deployment, SQLite only for local development."""
import os
from functools import lru_cache
from sqlalchemy import BigInteger, Column, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool
from fastapi import HTTPException

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String(254), unique=True, nullable=False)
    hashed_password = Column(String(512), nullable=True)
    oauth_provider = Column(String(32), nullable=True)
    oauth_id = Column(String(255), unique=True, nullable=True)

class SessionToken(Base):
    __tablename__ = "session_tokens"
    digest = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    expires_at = Column(BigInteger, nullable=False, index=True)

class RateLimit(Base):
    __tablename__ = "auth_rate_limits"
    key = Column(String(64), primary_key=True)
    bucket = Column(BigInteger, nullable=False)
    hits = Column(Integer, nullable=False)

class PasswordReset(Base):
    __tablename__ = "password_resets"
    digest = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    expires_at = Column(BigInteger, nullable=False)

@lru_cache(maxsize=1)
def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        if os.getenv("VERCEL"):
            raise HTTPException(503, "Database is not configured.")
        url = "sqlite:///./cutanex.db"
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("sqlite:"):
        if os.getenv("VERCEL"):
            raise HTTPException(503, "Persistent database is required.")
        engine = create_engine(url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
    else:
        engine = create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 8})
    return engine

def get_db():
    db = sessionmaker(bind=get_engine(), expire_on_commit=False)()
    try:
        yield db
    finally:
        db.close()
