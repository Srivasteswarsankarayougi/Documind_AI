"""Authentication API endpoints: register, login, current user."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user, require_roles
from backend.core.logging import get_logger
from backend.core.security import create_access_token, hash_password, verify_password
from backend.database.connection import get_db
from backend.database.models import User
from backend.database.schemas import (
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    UserRoleUpdateRequest,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
logger = get_logger("api.auth")


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
def register(payload: UserRegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Create a new user with Argon2 password hashing and return an access token."""
    existing = (
        db.query(User)
        .filter(
            or_(
                User.username == payload.username.strip(),
                User.email == payload.email.lower().strip(),
            )
        )
        .first()
    )
    if existing:
        if existing.email == payload.email.lower().strip():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This username is already taken.",
        )

    user = User(
        username=payload.username.strip(),
        email=payload.email.lower().strip(),
        password_hash=hash_password(payload.password),
        role="user",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        subject=user.id, extra_claims={"username": user.username, "role": user.role}
    )
    logger.info("Registered new user id=%s username=%s", user.id, user.username)
    return TokenResponse(
        access_token=token,
        user=UserResponse.model_validate(user),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Authenticate user and issue JWT token",
)
def login(payload: UserLoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Verify user credentials and return a JWT bearer token."""
    identifier = payload.username_or_email.strip()
    user = (
        db.query(User)
        .filter(or_(User.username == identifier, User.email == identifier.lower()))
        .first()
    )
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
        )

    token = create_access_token(
        subject=user.id, extra_claims={"username": user.username, "role": user.role}
    )
    logger.info("User logged in id=%s username=%s", user.id, user.username)
    return TokenResponse(
        access_token=token,
        user=UserResponse.model_validate(user),
    )


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get current authenticated user profile",
)
def get_me(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile of the currently authenticated user."""
    return UserResponse.model_validate(current_user)


@router.get(
    "/users",
    response_model=list[UserResponse],
    summary="List all users (Administrator only)",
)
def list_users(
    _admin: User = Depends(require_roles("administrator")),
    db: Session = Depends(get_db),
) -> list[UserResponse]:
    """Return all registered users for role administration."""
    users = db.query(User).order_by(User.id.asc()).all()
    return [UserResponse.model_validate(u) for u in users]


@router.patch(
    "/users/{user_id}/role",
    response_model=UserResponse,
    summary="Assign a role to a user (Administrator only)",
)
def update_user_role(
    user_id: int,
    payload: UserRoleUpdateRequest,
    _admin: User = Depends(require_roles("administrator")),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Update a user's role. Restricted exclusively to administrators."""
    target = db.query(User).filter(User.id == user_id).first()
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    target.role = payload.role.lower()
    db.commit()
    db.refresh(target)
    logger.info("Admin updated user id=%s role to '%s'", target.id, target.role)
    return UserResponse.model_validate(target)
