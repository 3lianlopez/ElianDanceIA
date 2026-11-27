from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.auth import router as auth_router
from app.api.profiles import router as profiles_router
from app.api.videos import router as videos_router
from app.profile_store import initialize_database

WEB_APP_DIR = (
    Path(__file__).resolve().parents[2] / "desktop_app" / "build" / "web"
)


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
    index_file = WEB_APP_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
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


if (WEB_APP_DIR / "index.html").is_file():
    app.mount(
        "/",
        StaticFiles(directory=WEB_APP_DIR, html=True),
        name="desktop-web",
    )