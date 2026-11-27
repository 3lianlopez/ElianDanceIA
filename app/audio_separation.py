import os
import subprocess
import tempfile
import threading
from pathlib import Path


_LOCAL_APP_DATA = Path(
    os.environ.get(
        "LOCALAPPDATA",
        Path.home() / "AppData" / "Local",
    )
)
AUDIOSEP_HOME = Path(
    os.environ.get(
        "ELIANDANCE_AUDIOSEP_HOME",
        _LOCAL_APP_DATA / "ElianDanceAI" / "AudioSep",
    )
)
AUDIOSEP_SOURCE = Path(
    os.environ.get("ELIANDANCE_AUDIOSEP_SOURCE", AUDIOSEP_HOME / "source")
)
AUDIOSEP_PYTHON = Path(
    os.environ.get(
        "ELIANDANCE_AUDIOSEP_PYTHON",
        AUDIOSEP_HOME / "venv" / "Scripts" / "python.exe",
    )
)
AUDIOSEP_WORKER = Path(__file__).with_name("audiosep_worker.py")
AUDIOSEP_CHECKPOINT = (
    AUDIOSEP_SOURCE / "checkpoint" / "audiosep_base_4M_steps.ckpt"
)
AUDIOSEP_CLAP_CHECKPOINT = (
    AUDIOSEP_SOURCE
    / "checkpoint"
    / "music_speech_audioset_epoch_15_esc_89.98.pt"
)
_SEPARATION_LOCK = threading.Lock()


class AudioSeparationError(RuntimeError):
    pass


class AudioSeparationUnavailable(AudioSeparationError):
    pass


def is_audiosep_available() -> bool:
    return all(
        path.exists()
        for path in (
            AUDIOSEP_PYTHON,
            AUDIOSEP_SOURCE / "pipeline.py",
            AUDIOSEP_SOURCE / "config" / "audiosep_base.yaml",
            AUDIOSEP_CHECKPOINT,
            AUDIOSEP_CLAP_CHECKPOINT,
            AUDIOSEP_WORKER,
        )
    )


def _worker_error_line(output: str) -> str:
    return next(
        (line.strip() for line in reversed(output.splitlines()) if line.strip()),
        "error desconocido",
    )


def separate_music_from_video(
    video_path: Path,
    output_path: Path,
    ffmpeg_path: str,
) -> None:
    if not is_audiosep_available():
        raise AudioSeparationUnavailable(
            "AudioSep no está instalado. Ejecuta "
            "scripts\\setup_audiosep.ps1 desde ai_engine.",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _SEPARATION_LOCK, tempfile.TemporaryDirectory(
        prefix="elian-audiosep-"
    ) as temporary_directory:
        input_audio_path = Path(temporary_directory) / "input.wav"
        extraction_command = [
            ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "32000",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(input_audio_path),
        ]
        try:
            extraction = subprocess.run(
                extraction_command,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioSeparationError(
                "FFmpeg tardó demasiado al extraer el audio del vídeo."
            ) from exc
        except OSError as exc:
            raise AudioSeparationError(
                "No se pudo iniciar FFmpeg para extraer el audio."
            ) from exc

        if extraction.returncode != 0:
            raise AudioSeparationError(
                "FFmpeg no pudo extraer el audio: "
                f"{_worker_error_line(extraction.stderr)}"
            )

        worker_environment = os.environ.copy()
        worker_environment["HF_HOME"] = str(AUDIOSEP_HOME / "hf_cache")
        command = [
            str(AUDIOSEP_PYTHON),
            str(AUDIOSEP_WORKER),
            str(input_audio_path),
            str(output_path),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=AUDIOSEP_SOURCE,
                env=worker_environment,
                capture_output=True,
                text=True,
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output_path.unlink(missing_ok=True)
            raise AudioSeparationError(
                "AudioSep tardó más de 2 horas. Prueba con un vídeo más corto."
            ) from exc
        except OSError as exc:
            output_path.unlink(missing_ok=True)
            raise AudioSeparationError(
                "No se pudo iniciar el entorno aislado de AudioSep."
            ) from exc

        if result.returncode != 0:
            output_path.unlink(missing_ok=True)
            raise AudioSeparationError(
                "AudioSep no pudo separar la música: "
                f"{_worker_error_line(result.stderr)}"
            )
        if not output_path.is_file() or output_path.stat().st_size == 0:
            output_path.unlink(missing_ok=True)
            raise AudioSeparationError(
                "AudioSep terminó sin generar una pista de audio válida."
            )
