import json
import re
import shutil
import subprocess
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.audio_alignment import (
    AudioAlignmentError,
    estimate_audio_alignment,
    find_audio_alignment_candidates,
)
from app.audio_separation import (
    AudioSeparationError,
    AudioSeparationUnavailable,
    separate_music_from_video,
)
from app.analyzers.dance_analyzer import DanceAnalysisError, analyze_dance
from app.analyzers.gameplay_highlight_analyzer import (
    GameplayAnalysisError,
    analyze_gameplay_highlights,
)
from app.analyzers.music_analyzer import MusicAnalysisError, analyze_music
from app.editor.auto_editor import build_edit_plan, build_gameplay_edit_plan
from app.editor.rendering import (
    VideoRenderError,
    create_highlight_thumbnail,
    render_highlight_reel,
    render_video,
)
from app.profile_store import get_active_profile
from app.security import AuthenticatedUser, require_user
from app.social_caption import build_social_caption

router = APIRouter(tags=["videos"])

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENGINE_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_VIDEOS_DIR = PROJECT_ROOT / "storage" / "original_videos"
PROCESSED_VIDEOS_DIR = PROJECT_ROOT / "storage" / "processed_videos"
AUDIO_TRACKS_DIR = PROJECT_ROOT / "storage" / "audio_tracks"
POSE_MODEL_PATH = ENGINE_ROOT / "models" / "pose_landmarker_lite.task"
ALLOWED_EXTENSIONS = {".mov", ".mp4", ".m4v"}
ALLOWED_AUDIO_EXTENSIONS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}
MAX_AUDIO_TRACK_BYTES = 512 * 1024 * 1024
VIDEO_ID_PATTERN = re.compile(r"[a-f0-9]{32}\Z")
AUDIO_TRACK_ID_PATTERN = re.compile(r"[a-f0-9]{32}\Z")


class VideoWorkflowRequest(BaseModel):
    workflow_id: Literal["tiktok_dance", "tiktok_arc_raiders"] = "tiktok_dance"
    output_name: str | None = Field(default=None, min_length=1, max_length=100)
    editing_tags: list[
        Literal[
            "motion_tracking",
            "glitch",
            "bass_zoom",
            "intro_flash",
            "intro_fade",
            "flash_transitions",
            "beat_flash",
            "cinematic_color",
            "film_grain",
        ]
    ] | None = Field(default=None, max_length=9)
    audio_track_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{32}$",
    )
    audio_alignment_offset_seconds: float | None = Field(
        default=None,
        ge=-86400,
        le=86400,
    )


class AudioAlignmentCandidatesRequest(BaseModel):
    audio_track_id: str = Field(pattern=r"^[a-f0-9]{32}$")


def _render_output_path(output_name: str | None, video_id: str) -> Path:
    if output_name is None:
        return PROCESSED_VIDEOS_DIR / f"{video_id}_{uuid4().hex[:8]}.mp4"

    name = unicodedata.normalize("NFKC", output_name).strip()
    if name.lower().endswith(".mp4"):
        name = name[:-4].rstrip()
    if (
        not name
        or name in {".", ".."}
        or name.endswith((".", " "))
        or any(
            character in '<>:"/\\|?*' or ord(character) < 32
            for character in name
        )
    ):
        raise HTTPException(
            status_code=422,
            detail="El nombre debe ser válido y no contener caracteres de ruta.",
        )

    reserved_name = name.split(".", 1)[0].rstrip(" .").upper()
    if reserved_name in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }:
        raise HTTPException(
            status_code=422,
            detail="Ese nombre está reservado por Windows.",
        )

    output_path = PROCESSED_VIDEOS_DIR / f"{name}.mp4"
    if output_path.exists():
        raise HTTPException(
            status_code=409,
            detail="Ya existe un vídeo con ese nombre. Elige otro nombre.",
        )
    return output_path


class GameplayClipRequest(BaseModel):
    video_id: str
    filename: str = Field(min_length=1, max_length=255)


class GameplayHighlightsAnalysisRequest(BaseModel):
    videos: list[GameplayClipRequest] = Field(min_length=1, max_length=10)
    platform: Literal["tiktok", "youtube", "instagram"]


class GameplayMomentRequest(BaseModel):
    id: str
    video_id: str
    filename: str
    event_type: Literal["action", "possible_laughter", "enemy_down"]
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    event_time_seconds: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


class GameplayHighlightsRenderRequest(BaseModel):
    videos: list[GameplayClipRequest] = Field(min_length=1, max_length=10)
    moments: list[GameplayMomentRequest] = Field(min_length=1, max_length=40)
    platform: Literal["tiktok", "youtube", "instagram"]
    title: str | None = Field(default=None, max_length=100)
    audio_track_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{32}$",
    )
    audio_alignment_offset_seconds: float | None = Field(
        default=None,
        ge=-86400,
        le=86400,
    )


GAMEPLAY_OUTPUTS = {
    "tiktok": (1080, 1920),
    "instagram": (1080, 1920),
    "youtube": (1920, 1080),
}


def _get_video_path(video_id: str) -> Path:
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(status_code=400, detail="Identificador de vídeo no válido.")

    video_path = next(
        (
            ORIGINAL_VIDEOS_DIR / f"{video_id}{extension}"
            for extension in ALLOWED_EXTENSIONS
            if (ORIGINAL_VIDEOS_DIR / f"{video_id}{extension}").is_file()
        ),
        None,
    )
    if video_path is None:
        raise HTTPException(status_code=404, detail="No se encontró el vídeo.")
    return video_path


def _get_audio_track_path(audio_track_id: str) -> Path:
    if not AUDIO_TRACK_ID_PATTERN.fullmatch(audio_track_id):
        raise HTTPException(
            status_code=400,
            detail="Identificador de pista de audio no válido.",
        )

    audio_path = next(
        (
            AUDIO_TRACKS_DIR / f"{audio_track_id}{extension}"
            for extension in ALLOWED_AUDIO_EXTENSIONS
            if (AUDIO_TRACKS_DIR / f"{audio_track_id}{extension}").is_file()
        ),
        None,
    )
    if audio_path is None:
        raise HTTPException(
            status_code=404,
            detail="No se encontró la pista de audio seleccionada.",
        )
    return audio_path


def _align_track_for_render(
    video_path: Path,
    audio_track_path: Path,
    ffmpeg_path: str,
    video_duration_seconds: float,
    render_segment_start_seconds: float,
) -> dict[str, float | bool | None]:
    alignment = estimate_audio_alignment(
        video_path,
        audio_track_path,
        ffmpeg_path,
        0.0,
        video_duration_seconds,
    )
    if alignment["matched"]:
        video_offset = float(alignment["offset_seconds"])
        alignment["video_offset_seconds"] = video_offset
        alignment["offset_seconds"] = round(
            video_offset + render_segment_start_seconds,
            3,
        )
    else:
        alignment["video_offset_seconds"] = None
        alignment["offset_seconds"] = 0.0
    return alignment


def _manual_audio_alignment_for_render(
    video_offset_seconds: float,
    render_segment_start_seconds: float,
) -> dict[str, float | bool | None]:
    return {
        "matched": True,
        "offset_seconds": round(
            video_offset_seconds + render_segment_start_seconds,
            3,
        ),
        "confidence": None,
        "video_offset_seconds": video_offset_seconds,
        "manually_selected": True,
    }


@router.post("/videos/{video_id}/audio-alignment-candidates")
def get_audio_alignment_candidates(
    video_id: str,
    request: AudioAlignmentCandidatesRequest,
    user: AuthenticatedUser = Depends(require_user),
):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    if metadata["audio"] is None:
        raise HTTPException(
            status_code=422,
            detail="El vídeo no contiene audio para encontrar coincidencias.",
        )
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )
    audio_track_path = _get_audio_track_path(request.audio_track_id)
    try:
        candidates = find_audio_alignment_candidates(
            video_path,
            audio_track_path,
            ffmpeg,
            0.0,
            float(metadata["duration_seconds"]),
        )
    except AudioAlignmentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "video_id": video_id,
        "audio_track_id": request.audio_track_id,
        "candidates": candidates,
        "automatic_video_offset_seconds": (
            candidates[0]["video_offset_seconds"] if candidates else None
        ),
    }


@router.post("/videos", status_code=201)
async def upload_video(
    file: UploadFile = File(...),
):
    original_filename = Path((file.filename or "").replace("\\", "/")).name
    extension = Path(original_filename).suffix.lower()

    if not original_filename or extension not in ALLOWED_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail="Formato no admitido. Usa un vídeo .mov, .mp4 o .m4v.",
        )

    video_id = uuid4().hex
    destination = ORIGINAL_VIDEOS_DIR / f"{video_id}{extension}"
    size_bytes = 0
    created = False

    try:
        ORIGINAL_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            created = True
            while chunk := await file.read(1024 * 1024):
                output.write(chunk)
                size_bytes += len(chunk)
    except OSError as exc:
        if created:
            destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="No se pudo guardar el vídeo en el almacenamiento local.",
        ) from exc
    finally:
        await file.close()

    if size_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="El archivo de vídeo está vacío.")

    return {
        "id": video_id,
        "filename": original_filename,
        "size_bytes": size_bytes,
        "status": "uploaded",
    }


@router.post("/audio-tracks", status_code=201)
async def upload_audio_track(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(require_user),
):
    original_filename = Path((file.filename or "").replace("\\", "/")).name
    extension = Path(original_filename).suffix.lower()
    if not original_filename or extension not in ALLOWED_AUDIO_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail="Formato de audio no admitido. Usa WAV, MP3, M4A, AAC, FLAC u OGG.",
        )

    audio_track_id = uuid4().hex
    destination = AUDIO_TRACKS_DIR / f"{audio_track_id}{extension}"
    size_bytes = 0
    created = False

    try:
        AUDIO_TRACKS_DIR.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            created = True
            while chunk := await file.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > MAX_AUDIO_TRACK_BYTES:
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail="La pista de audio supera el límite de 512 MB.",
                    )
                output.write(chunk)
    except OSError as exc:
        if created:
            destination.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="No se pudo guardar la pista de audio localmente.",
        ) from exc
    finally:
        await file.close()

    if size_bytes == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío.")

    return {
        "audio_track_id": audio_track_id,
        "filename": original_filename,
        "size_bytes": size_bytes,
        "status": "uploaded",
    }


@router.post("/videos/{video_id}/separate-music", status_code=201)
def separate_video_music(
    video_id: str,
    user: AuthenticatedUser = Depends(require_user),
):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    if metadata["audio"] is None:
        raise HTTPException(
            status_code=422,
            detail="El vídeo no contiene una pista de audio para separar.",
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    audio_track_id = uuid4().hex
    destination = AUDIO_TRACKS_DIR / f"{audio_track_id}.wav"
    try:
        separate_music_from_video(video_path, destination, ffmpeg)
    except AudioSeparationUnavailable as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except AudioSeparationError as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "audio_track_id": audio_track_id,
        "filename": f"{Path(video_path).stem}_music.wav",
        "size_bytes": destination.stat().st_size,
        "status": "separated_experimental",
        "note": (
            "La separación es aproximada: pueden quedar efectos del juego "
            "y aparecer artefactos."
        ),
    }


def _suggest_gameplay_title(event_types: set[str]) -> str:
    has_laughter = "possible_laughter" in event_types
    has_enemy_down = "enemy_down" in event_types
    has_action = "action" in event_types
    if has_laughter and has_enemy_down:
        return "ARC RAIDERS: Risas, acción y bengalas rojas"
    if has_enemy_down and has_action:
        return "ARC RAIDERS: Combate y bengalas rojas"
    if has_laughter and has_action:
        return "ARC RAIDERS: Acción y risas inesperadas"
    if has_enemy_down:
        return "ARC RAIDERS: Una bengala, un enemigo menos"
    if has_laughter:
        return "ARC RAIDERS: Las risas también cuentan"
    if has_action:
        return "ARC RAIDERS: Momentos de acción intensa"
    return "ARC RAIDERS: Mejores momentos de la partida"


def _deduplicate_highlight_segments(segments, source_order):
    ordered_segments = sorted(
        segments,
        key=lambda segment: (
            source_order[segment["video_id"]],
            segment["start_seconds"],
            segment["end_seconds"],
        ),
    )
    unique_segments = []
    for segment in ordered_segments:
        candidate = dict(segment)
        if (
            unique_segments
            and unique_segments[-1]["video_id"] == candidate["video_id"]
            and candidate["start_seconds"] < unique_segments[-1]["end_seconds"]
        ):
            previous = unique_segments[-1]
            if candidate["end_seconds"] <= previous["end_seconds"]:
                continue

            combined_end = max(previous["end_seconds"], candidate["end_seconds"])
            if combined_end - previous["start_seconds"] <= 30:
                previous["end_seconds"] = combined_end
                if candidate["confidence"] > previous["confidence"]:
                    previous["event_time_seconds"] = candidate["event_time_seconds"]
                    previous["event_type"] = candidate["event_type"]
                    previous["confidence"] = candidate["confidence"]
                continue

            candidate["start_seconds"] = previous["end_seconds"]
            candidate["event_time_seconds"] = max(
                candidate["event_time_seconds"],
                candidate["start_seconds"],
            )
        if candidate["end_seconds"] - candidate["start_seconds"] >= 2:
            unique_segments.append(candidate)
    return unique_segments


def _safe_title_slug(title: str) -> str:
    ascii_title = (
        unicodedata.normalize("NFKD", title)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_title).strip("-").lower()
    return (slug[:80].strip("-") or "arc-raiders-highlights")


def _validated_gameplay_sources(videos: list[GameplayClipRequest]):
    if len({video.video_id for video in videos}) != len(videos):
        raise HTTPException(status_code=422, detail="Hay vídeos repetidos en el lote.")

    sources = []
    for video in videos:
        video_path = _get_video_path(video.video_id)
        metadata = read_video_metadata(video.video_id)
        duration_seconds = metadata["duration_seconds"]
        if duration_seconds is None:
            raise HTTPException(
                status_code=422,
                detail=f"No se pudo determinar la duración de {video.filename}.",
            )
        if metadata["audio"] is None:
            raise HTTPException(
                status_code=422,
                detail=f"{video.filename} no contiene audio para detectar comentarios.",
            )
        sources.append(
            {
                "video_id": video.video_id,
                "filename": video.filename,
                "path": video_path,
                "metadata": metadata,
            }
        )
    return sources


@router.post("/videos/highlights/analyze")
def analyze_gameplay_batch(
    request: GameplayHighlightsAnalysisRequest,
    user: AuthenticatedUser = Depends(require_user),
):
    sources = _validated_gameplay_sources(request.videos)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    analyses = []
    all_moments = []
    try:
        for source in sources:
            analysis = analyze_gameplay_highlights(
                source["path"],
                source["video_id"],
                source["filename"],
                float(source["metadata"]["duration_seconds"]),
                ffmpeg,
                PROJECT_ROOT / "storage" / "temporary",
            )
            analyses.append(analysis)
            all_moments.extend(analysis["moments"])
    except GameplayAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    balanced_moments = []
    for event_type in ("enemy_down", "possible_laughter", "action"):
        matching_moments = sorted(
            (
                moment
                for moment in all_moments
                if moment["event_type"] == event_type
            ),
            key=lambda moment: moment["confidence"],
            reverse=True,
        )
        balanced_moments.extend(matching_moments[:13])
    all_moments = sorted(
        balanced_moments,
        key=lambda moment: (moment["filename"], moment["start_seconds"]),
    )
    suggested_title = _suggest_gameplay_title(
        {moment["event_type"] for moment in all_moments}
    )
    return {
        "videos": [
            {
                "video_id": analysis["video_id"],
                "filename": analysis["filename"],
                "duration_seconds": analysis["duration_seconds"],
                "moments_found": len(analysis["moments"]),
            }
            for analysis in analyses
        ],
        "moments": all_moments,
        "suggested_title": suggested_title,
        "notes": [
            (
                "Las risas son candidatos acústicos aproximados; "
                "revísalos antes de incluirlos."
            ),
            (
                "La bengala roja se detecta por color y movimiento, "
                "por lo que conviene confirmar los momentos sugeridos."
            ),
        ],
        "platform": request.platform,
    }


@router.post("/videos/highlights/render")
def render_gameplay_highlights(
    request: GameplayHighlightsRenderRequest,
    user: AuthenticatedUser = Depends(require_user),
):
    sources = _validated_gameplay_sources(request.videos)
    sources_by_id = {source["video_id"]: source for source in sources}
    allowed_video_ids = set(sources_by_id)
    segments = []
    for moment in request.moments:
        if moment.video_id not in allowed_video_ids:
            raise HTTPException(
                status_code=422,
                detail="Un momento seleccionado no pertenece a los vídeos del lote.",
            )
        if moment.end_seconds <= moment.start_seconds:
            raise HTTPException(
                status_code=422,
                detail="Un momento seleccionado tiene un intervalo no válido.",
            )
        if moment.end_seconds - moment.start_seconds > 30:
            raise HTTPException(
                status_code=422,
                detail="Cada segmento seleccionado debe durar 30 segundos o menos.",
            )
        if moment.end_seconds - moment.start_seconds < 2:
            raise HTTPException(
                status_code=422,
                detail="Cada segmento seleccionado debe durar al menos 2 segundos.",
            )
        if (
            moment.end_seconds
            > float(sources_by_id[moment.video_id]["metadata"]["duration_seconds"])
        ):
            raise HTTPException(
                status_code=422,
                detail="Un momento seleccionado supera la duración de su vídeo.",
            )
        if not moment.start_seconds <= moment.event_time_seconds <= moment.end_seconds:
            raise HTTPException(
                status_code=422,
                detail="La marca de tiempo de un momento no pertenece al segmento.",
            )
        segments.append(moment.model_dump())

    source_order = {
        source["video_id"]: index
        for index, source in enumerate(sources)
    }
    segments = _deduplicate_highlight_segments(segments, source_order)
    used_video_ids = list(dict.fromkeys(segment["video_id"] for segment in segments))
    selected_sources = [sources_by_id[video_id] for video_id in used_video_ids]
    event_types = {moment.event_type for moment in request.moments}
    title = (request.title or "").strip() or _suggest_gameplay_title(event_types)
    title = title[:100]
    target_width, target_height = GAMEPLAY_OUTPUTS[request.platform]
    edit_date = datetime.now().astimezone().strftime("%Y-%m-%d")
    output_directory = (
        PROCESSED_VIDEOS_DIR
        / edit_date
        / request.platform
    )
    filename_stem = f"{_safe_title_slug(title)}_{uuid4().hex[:8]}"
    output_path = output_directory / f"{filename_stem}.mp4"
    thumbnail_path = output_directory / f"{filename_stem}_thumbnail.jpg"

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )
    audio_track_path = (
        _get_audio_track_path(request.audio_track_id)
        if request.audio_track_id is not None
        else None
    )
    audio_alignment = None
    audio_offset_seconds = 0.0
    if audio_track_path is not None:
        first_segment = segments[0]
        first_source = sources_by_id[first_segment["video_id"]]
        if request.audio_alignment_offset_seconds is not None:
            audio_alignment = _manual_audio_alignment_for_render(
                request.audio_alignment_offset_seconds,
                float(first_segment["start_seconds"]),
            )
        else:
            try:
                audio_alignment = _align_track_for_render(
                    Path(first_source["path"]),
                    audio_track_path,
                    ffmpeg,
                    float(first_source["metadata"]["duration_seconds"]),
                    float(first_segment["start_seconds"]),
                )
            except AudioAlignmentError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        audio_offset_seconds = float(audio_alignment["offset_seconds"])
    try:
        render_result = render_highlight_reel(
            selected_sources,
            segments,
            output_path,
            ffmpeg,
            target_width,
            target_height,
            audio_track_path=audio_track_path,
            audio_offset_seconds=audio_offset_seconds,
        )
        first_moment = segments[0]
        create_highlight_thumbnail(
            Path(sources_by_id[first_moment["video_id"]]["path"]),
            thumbnail_path,
            first_moment["event_time_seconds"],
            title,
            target_width,
            target_height,
        )
    except VideoRenderError as exc:
        output_path.unlink(missing_ok=True)
        thumbnail_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    relative_directory = (
        Path("storage")
        / "processed_videos"
        / edit_date
        / request.platform
    )
    return {
        "title": title,
        "platform": request.platform,
        "edit_date": edit_date,
        "folder": str(relative_directory),
        "relative_path": str(relative_directory / output_path.name),
        "thumbnail_path": str(relative_directory / thumbnail_path.name),
        "moment_count": len(segments),
        "audio_track_id": request.audio_track_id,
        "audio_alignment": audio_alignment,
        "social_caption": build_social_caption(
            "tiktok_arc_raiders",
            request.platform,
            title,
        ),
        "duration_seconds": round(
            sum(
                segment["end_seconds"] - segment["start_seconds"]
                for segment in segments
            ),
            2,
        ),
        **render_result,
    }


def _optional_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _frame_rate(stream):
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    if not rate:
        return None

    numerator, separator, denominator = rate.partition("/")
    if not separator:
        return _optional_float(numerator)

    numerator_value = _optional_float(numerator)
    denominator_value = _optional_float(denominator)
    if numerator_value is None or not denominator_value:
        return None
    return numerator_value / denominator_value


@router.get("/videos/{video_id}/metadata")
def read_video_metadata(video_id: str):
    video_path = _get_video_path(video_id)

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffprobe en PATH. Reinicia el servidor de IA.",
        )

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        (
            "format=format_name,duration:"
            "stream=codec_type,codec_name,width,height,duration,avg_frame_rate,"
            "r_frame_rate,sample_rate,channels,color_transfer,"
            "color_primaries,color_space:"
            "stream_tags=rotate:stream_side_data=rotation"
        ),
        "-of",
        "json",
        str(video_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=504,
            detail="ffprobe tardó demasiado en analizar el vídeo.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail="No se pudo iniciar ffprobe. Comprueba su instalación y PATH.",
        ) from exc

    if result.returncode != 0:
        raise HTTPException(
            status_code=422,
            detail=f"ffprobe no pudo leer el vídeo: {result.stderr.strip()}",
        )

    try:
        probe_data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail="ffprobe devolvió metadatos no válidos.",
        ) from exc

    streams = probe_data.get("streams", [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise HTTPException(
            status_code=422,
            detail="El archivo no contiene una pista de vídeo legible.",
        )

    audio_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "audio"),
        None,
    )
    rotation = video_stream.get("tags", {}).get("rotate")
    for side_data in video_stream.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = side_data["rotation"]
            break

    format_data = probe_data.get("format", {})
    duration_seconds = _optional_float(video_stream.get("duration"))
    if duration_seconds is None:
        duration_seconds = _optional_float(format_data.get("duration"))

    return {
        "id": video_id,
        "filename": video_path.name,
        "size_bytes": video_path.stat().st_size,
        "container": format_data.get("format_name"),
        "duration_seconds": duration_seconds,
        "video": {
            "codec": video_stream.get("codec_name"),
            "width": video_stream.get("width"),
            "height": video_stream.get("height"),
            "fps": _frame_rate(video_stream),
            "rotation_degrees": _optional_float(rotation),
            "color_transfer": video_stream.get("color_transfer"),
            "color_primaries": video_stream.get("color_primaries"),
            "color_space": video_stream.get("color_space"),
        },
        "audio": (
            {
                "codec": audio_stream.get("codec_name"),
                "sample_rate": _optional_float(audio_stream.get("sample_rate")),
                "channels": audio_stream.get("channels"),
            }
            if audio_stream is not None
            else None
        ),
    }


@router.post("/videos/{video_id}/pose-analysis")
def analyze_video_pose(video_id: str):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    if not POSE_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="No se encuentra el modelo local de MediaPipe.",
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    try:
        analysis = analyze_dance(video_path, POSE_MODEL_PATH, ffmpeg, metadata)
    except DanceAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"video_id": video_id, **analysis}


@router.post("/videos/{video_id}/music-analysis")
def analyze_video_music(video_id: str):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    if metadata["audio"] is None:
        raise HTTPException(
            status_code=422,
            detail="El vídeo no contiene una pista de audio.",
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    try:
        analysis = analyze_music(
            video_path,
            ffmpeg,
            PROJECT_ROOT / "storage" / "temporary",
        )
    except MusicAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"video_id": video_id, **analysis}


def _build_video_edit_plan(
    video_id: str,
    user: AuthenticatedUser,
    workflow: VideoWorkflowRequest,
):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    is_gameplay = workflow.workflow_id == "tiktok_arc_raiders"
    profile = (
        {
            "id": "tiktok_arc_raiders",
            "name": "ARC RAIDERS · TikTok vertical",
        }
        if is_gameplay
        else get_active_profile(user.google_sub)
    )
    profile_settings = dict(profile.get("settings", {}))
    editing_tags = (
        set(workflow.editing_tags)
        if workflow.editing_tags is not None
        else None
    )
    if editing_tags is not None:
        profile_settings["face_tracking"] = "motion_tracking" in editing_tags
    if metadata["audio"] is None:
        raise HTTPException(
            status_code=422,
            detail="El vídeo no contiene audio para sincronizar los cortes.",
        )
    if not is_gameplay and not POSE_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="No se encuentra el modelo local de MediaPipe.",
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    try:
        music_analysis = analyze_music(
            video_path,
            ffmpeg,
            PROJECT_ROOT / "storage" / "temporary",
            include_bass_energy=(
                not is_gameplay and "bass_zoom" in (editing_tags or set())
            ),
        )
        if is_gameplay:
            plan = build_gameplay_edit_plan(music_analysis, metadata)
        else:
            pose_analysis = analyze_dance(
                video_path,
                POSE_MODEL_PATH,
                ffmpeg,
                metadata,
            )
            plan = build_edit_plan(
                pose_analysis,
                music_analysis,
                metadata,
                profile_settings,
                editing_tags=editing_tags,
            )
    except (DanceAnalysisError, MusicAnalysisError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    plan["target"]["layout"] = (
        "portrait_blurred_background"
        if is_gameplay
        else "portrait_face_tracking"
    )
    return {
        "video_id": video_id,
        "workflow_id": workflow.workflow_id,
        "editing_profile": {"id": profile["id"], "name": profile["name"]},
        **plan,
    }


@router.post("/videos/{video_id}/edit-plan")
def create_video_edit_plan(
    video_id: str,
    workflow: VideoWorkflowRequest = Body(default=VideoWorkflowRequest()),
    user: AuthenticatedUser = Depends(require_user),
):
    return _build_video_edit_plan(video_id, user, workflow)


@router.post("/videos/{video_id}/render")
def render_video_draft(
    video_id: str,
    workflow: VideoWorkflowRequest = Body(default=VideoWorkflowRequest()),
    user: AuthenticatedUser = Depends(require_user),
):
    video_path = _get_video_path(video_id)
    metadata = read_video_metadata(video_id)
    plan_response = _build_video_edit_plan(video_id, user, workflow)
    plan = {
        key: value
        for key, value in plan_response.items()
        if key != "video_id"
    }

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise HTTPException(
            status_code=503,
            detail="No se encuentra ffmpeg en PATH. Reinicia el servidor de IA.",
        )

    output_path = _render_output_path(workflow.output_name, video_id)
    audio_track_path = (
        _get_audio_track_path(workflow.audio_track_id)
        if workflow.audio_track_id is not None
        else None
    )
    audio_alignment = None
    audio_offset_seconds = 0.0
    if audio_track_path is not None:
        first_segment = plan["segments"][0]
        if workflow.audio_alignment_offset_seconds is not None:
            audio_alignment = _manual_audio_alignment_for_render(
                workflow.audio_alignment_offset_seconds,
                float(first_segment["start_seconds"]),
            )
        elif metadata["audio"] is not None:
            try:
                audio_alignment = _align_track_for_render(
                    video_path,
                    audio_track_path,
                    ffmpeg,
                    float(metadata["duration_seconds"]),
                    float(first_segment["start_seconds"]),
                )
            except AudioAlignmentError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            audio_alignment = {
                "matched": False,
                "offset_seconds": 0.0,
                "confidence": 0.0,
                "video_offset_seconds": None,
            }
        audio_offset_seconds = float(audio_alignment["offset_seconds"])
    try:
        render_result = render_video(
            video_path,
            output_path,
            ffmpeg,
            plan,
            metadata,
            audio_track_path=audio_track_path,
            audio_offset_seconds=audio_offset_seconds,
        )
    except VideoRenderError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "video_id": video_id,
        "workflow_id": workflow.workflow_id,
        "style_profile": plan["style_profile"],
        "editing_profile": plan["editing_profile"],
        "target": plan["target"],
        "cut_count": len(plan["cut_points"]),
        "face_tracking": plan["face_tracking"],
        "audio_track_id": workflow.audio_track_id,
        "audio_alignment": audio_alignment,
        "social_caption": build_social_caption(
            workflow.workflow_id,
            "tiktok",
        ),
        **render_result,
    }
