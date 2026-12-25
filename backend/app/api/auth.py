from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password
from app.models.db_models import User
from app.schemas.api_schemas import AuthTokenOut, LoginRequest, RegisterRequest, UserOut

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])

DEMO_USERS = [
    ("admin@legalmind.ai", "admin123", "Alex Admin", "admin"),
    ("partner@legalmind.ai", "partner123", "Priya Partner", "partner"),
    ("associate@legalmind.ai", "associate123", "Arjun Associate", "associate"),
    ("guest@legalmind.ai", "guest123", "Guest Viewer", "public"),
]


def seed_demo_users(db: Session) -> None:
    """Create 4 demo RBAC accounts idempotently for instant student/interviewer testing."""
    created = 0
    for email, raw_pw, name, role in DEMO_USERS:
        exists = db.query(User).filter(User.email == email).first()
        if not exists:
            db.add(
                User(
                    id=uuid.uuid4().hex,
                    email=email,
                    full_name=name,
                    role=role,
                    password_hash=hash_password(raw_pw),
                )
            )
            created += 1
    if created:
        db.commit()
        logger.info("Seeded %d demo RBAC user account(s).", created)


def get_optional_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Return authenticated User if a valid Bearer JWT is present, else None."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_access_token(token)
    if not payload or not payload.get("sub"):
        return None
    return db.query(User).filter(User.id == payload["sub"]).first()


def resolve_effective_role(
    requested_role: str,
    current_user: Optional[User],
) -> str:
    """Enforce server-side RBAC:
    - When authenticated with a JWT, ALWAYS use the token's verified role (never trust body!).
    - When `AUTH_REQUIRED=true` and no valid token is sent, reject with 401.
    - When `AUTH_REQUIRED=false` (local demo preview), allow the requested role selector.
    """
    settings = get_settings()
    if current_user is not None:
        return current_user.role
    if settings.auth_required:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return requested_role


@router.post("/register", response_model=AuthTokenOut)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthTokenOut:
    email = payload.email.strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    # Public self-registration defaults to safe lowest privilege unless explicitly changed for demo
    safe_role = payload.role if payload.role in ("public", "associate") else "public"
    user = User(
        id=uuid.uuid4().hex,
        email=email,
        full_name=payload.full_name.strip() or email.split("@", 1)[0],
        role=safe_role,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email, user.role, user.full_name)
    return AuthTokenOut(access_token=token, user=UserOut.model_validate(user))


@router.post("/login", response_model=AuthTokenOut)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthTokenOut:
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = create_access_token(user.id, user.email, user.role, user.full_name)
    return AuthTokenOut(access_token=token, user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut)
def get_me(current_user: Optional[User] = Depends(get_optional_user)) -> UserOut:
    if not current_user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return UserOut.model_validate(current_user)
