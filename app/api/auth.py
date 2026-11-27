import ipaddress
import os
import secrets
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, Depends, Header, HTTPException, Request as FastAPIRequest
from google.auth.exceptions import TransportError
from google.auth.transport.requests import Request
from google.oauth2.id_token import verify_oauth2_token
from pydantic import BaseModel, Field

from app.config import GOOGLE_OAUTH_CLIENT_ID, GOOGLE_OAUTH_CLIENT_SECRET
from app.profile_store import (
    create_session,
    ensure_default_profile,
    revoke_session,
    save_google_user,
)
from app.security import AuthenticatedUser, require_user, token_hash

router = APIRouter(prefix="/auth", tags=["auth"])
SESSION_LIFETIME = timedelta(days=30)


class GoogleLoginRequest(BaseModel):
    id_token: str = Field(min_length=100)
    nonce: str = Field(min_length=32, max_length=128)


class GoogleCodeExchangeRequest(BaseModel):
    code: str = Field(min_length=10, max_length=2048)
    code_verifier: str = Field(
        min_length=43,
        max_length=128,
        pattern=r"^[A-Za-z0-9._~-]+$",
    )
    redirect_uri: str = Field(min_length=20, max_length=256)
    nonce: str = Field(min_length=32, max_length=128)


class LocalLoginRequest(BaseModel):
    access_code: str = Field(min_length=16, max_length=64)


@router.get("/google/config")
def google_auth_config():
    if not GOOGLE_OAUTH_CLIENT_ID:
        raise HTTPException(
            status_code=503,
            detail="Falta configurar GOOGLE_OAUTH_CLIENT_ID.",
        )
    return {"client_id": GOOGLE_OAUTH_CLIENT_ID}


@router.post("/local")
def login_with_local_access_code(
    request: LocalLoginRequest,
    http_request: FastAPIRequest,
):
    expected_code = os.environ.get("ELIANDANCE_LOCAL_ACCESS_CODE")
    if expected_code is None:
        raise HTTPException(
            status_code=404,
            detail="El acceso local desde el móvil no está habilitado.",
        )

    client_host = (
        http_request.client.host if http_request.client is not None else ""
    )
    try:
        client_ip = ipaddress.ip_address(client_host)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="El acceso local solo se permite desde la red privada.",
        ) from exc
    if not (client_ip.is_private or client_ip.is_loopback):
        raise HTTPException(
            status_code=403,
            detail="El acceso local solo se permite desde la red privada.",
        )
    if not secrets.compare_digest(request.access_code, expected_code):
        raise HTTPException(
            status_code=401,
            detail="El código local no es correcto.",
        )

    nonce = secrets.token_urlsafe(32)
    return _create_local_session(
        {
            "sub": "eliandance-local-workstation",
            "email": "local@eliandance.invalid",
            "email_verified": True,
            "name": "ElianDance local",
            "nonce": nonce,
        },
        nonce,
    )


def _create_local_session(claims: dict, expected_nonce: str):
    google_sub = claims.get("sub")
    email = claims.get("email")
    if not google_sub or not email or claims.get("email_verified") is not True:
        raise HTTPException(
            status_code=403,
            detail="La cuenta de Google no tiene un correo verificado.",
        )
    if claims.get("nonce") != expected_nonce:
        raise HTTPException(
            status_code=401,
            detail="El token de identidad no corresponde a esta sesión.",
        )

    display_name = claims.get("name") or email
    picture_url = claims.get("picture")
    save_google_user(google_sub, email, display_name, picture_url)
    ensure_default_profile(google_sub)

    session_token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + SESSION_LIFETIME
    create_session(
        token_hash(session_token),
        google_sub,
        expires_at.isoformat(),
    )
    return {
        "access_token": session_token,
        "expires_at": expires_at.isoformat(),
        "user": {
            "google_sub": google_sub,
            "email": email,
            "display_name": display_name,
            "picture_url": picture_url,
        },
    }


def _verify_identity_token(id_token: str):
    try:
        return verify_oauth2_token(id_token, Request(), GOOGLE_OAUTH_CLIENT_ID)
    except ValueError as exc:
        raise HTTPException(
            status_code=401,
            detail="Google no pudo verificar la identidad de la sesión.",
        ) from exc
    except TransportError as exc:
        raise HTTPException(
            status_code=503,
            detail="No se pudo verificar la cuenta con Google.",
        ) from exc


@router.post("/google/exchange")
def exchange_google_code(request: GoogleCodeExchangeRequest):
    parsed_redirect = urlsplit(request.redirect_uri)
    try:
        redirect_port = parsed_redirect.port
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="La dirección de retorno de Google no es válida.",
        ) from exc
    if (
        parsed_redirect.scheme != "http"
        or parsed_redirect.hostname != "127.0.0.1"
        or redirect_port is None
        or parsed_redirect.path not in ("", "/")
        or parsed_redirect.query
        or parsed_redirect.fragment
    ):
        raise HTTPException(
            status_code=400,
            detail="La dirección de retorno debe ser una dirección local de loopback.",
        )

    token_request = {
        "client_id": GOOGLE_OAUTH_CLIENT_ID,
        "code": request.code,
        "code_verifier": request.code_verifier,
        "grant_type": "authorization_code",
        "redirect_uri": request.redirect_uri,
    }
    if GOOGLE_OAUTH_CLIENT_SECRET:
        token_request["client_secret"] = GOOGLE_OAUTH_CLIENT_SECRET

    try:
        token_response = requests.post(
            "https://oauth2.googleapis.com/token",
            data=token_request,
            timeout=15,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail="No se pudo contactar con Google para completar el inicio de sesión.",
        ) from exc

    try:
        token_data = token_response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Google devolvió una respuesta de token no válida.",
        ) from exc
    if token_response.status_code != 200:
        detail = token_data.get("error_description") or token_data.get("error")
        raise HTTPException(
            status_code=401,
            detail=f"Google rechazó el intercambio OAuth: {detail or 'error desconocido'}.",
        )

    id_token = token_data.get("id_token")
    if not isinstance(id_token, str):
        raise HTTPException(
            status_code=401,
            detail="Google no devolvió un token de identidad.",
        )
    claims = _verify_identity_token(id_token)
    return _create_local_session(claims, request.nonce)


@router.post("/google")
def login_with_google(request: GoogleLoginRequest):
    claims = _verify_identity_token(request.id_token)
    return _create_local_session(claims, request.nonce)


@router.get("/me")
def current_user(user: AuthenticatedUser = Depends(require_user)):
    return {
        "google_sub": user.google_sub,
        "email": user.email,
        "display_name": user.display_name,
        "picture_url": user.picture_url,
    }


@router.post("/logout")
def logout(
    user: AuthenticatedUser = Depends(require_user),
    authorization: str = Header(),
):
    _, _, token = authorization.partition(" ")
    revoke_session(token_hash(token.strip()))
    return {"status": "signed_out"}
