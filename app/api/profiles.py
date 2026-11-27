from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from app import profile_store
from app.profile_store import LastProfileError
from app.security import AuthenticatedUser, require_user

router = APIRouter(prefix="/profiles", tags=["profiles"])


class ProfileSettings(BaseModel):
    face_tracking: bool = True
    preserve_full_body: bool = True
    smoothing_window_seconds: float = Field(default=0.35, ge=0.1, le=0.8)
    smoothing_sigma_seconds: float = Field(default=0.2, ge=0.05, le=0.4)


class ProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="", max_length=280)
    settings: ProfileSettings = Field(default_factory=ProfileSettings)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El nombre del perfil no puede estar vacío.")
        return value.strip()


@router.get("")
def read_profiles(user: AuthenticatedUser = Depends(require_user)):
    return profile_store.list_profiles(user.google_sub)


@router.post("", status_code=201)
def create_profile(
    request: ProfileRequest,
    user: AuthenticatedUser = Depends(require_user),
):
    return profile_store.create_profile(
        user.google_sub,
        request.name,
        request.description.strip(),
        request.settings.model_dump(),
    )


@router.put("/{profile_id}")
def update_profile(
    profile_id: str,
    request: ProfileRequest,
    user: AuthenticatedUser = Depends(require_user),
):
    profile = profile_store.update_profile(
        user.google_sub,
        profile_id,
        request.name,
        request.description.strip(),
        request.settings.model_dump(),
    )
    if profile is None:
        raise HTTPException(status_code=404, detail="No se encontró el perfil.")
    return profile


@router.post("/{profile_id}/activate")
def activate_profile(
    profile_id: str,
    user: AuthenticatedUser = Depends(require_user),
):
    if not profile_store.activate_profile(user.google_sub, profile_id):
        raise HTTPException(status_code=404, detail="No se encontró el perfil.")
    return {"active_profile_id": profile_id}


@router.delete("/{profile_id}", status_code=204)
def delete_profile(
    profile_id: str,
    user: AuthenticatedUser = Depends(require_user),
):
    try:
        deleted = profile_store.delete_profile(user.google_sub, profile_id)
    except LastProfileError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="No se encontró el perfil.")
    return None
