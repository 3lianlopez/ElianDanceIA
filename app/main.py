from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.profiles import router as profiles_router
from app.api.videos import router as videos_router
from app.profile_store import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield

app = FastAPI(
    title="ElianDance AI",
    description="Local AI Dance Video Editor",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(profiles_router)
app.include_router(videos_router)


@app.get("/")
def home():
    return {
        "application": "ElianDance AI",
        "status": "running",
        "mode": "local",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "ElianDance AI Engine",
    }