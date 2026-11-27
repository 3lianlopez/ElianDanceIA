import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import Header, HTTPException

from app import profile_store


@dataclass(frozen=True)
class AuthenticatedUser:
    google_sub: str
    email: str
    display_name: str
    picture_url: str | None


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def require_user(
    authorization: str | None = Header(default=None),
) -> AuthenticatedUser:
    scheme, separator, token = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Inicia sesión con Google para continuar.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = profile_store.get_user_for_session(
        token_hash(token.strip()),
        datetime.now(timezone.utc).isoformat(),
    )
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="La sesión expiró. Vuelve a iniciar sesión con Google.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return AuthenticatedUser(
        google_sub=user["google_sub"],
        email=user["email"],
        display_name=user["display_name"],
        picture_url=user["picture_url"],
    )
