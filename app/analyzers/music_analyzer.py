import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 22050


class MusicAnalysisError(RuntimeError):
    pass


def _bass_energy(samples: np.ndarray, sample_rate: int):
    sos = butter(4, 180, btype="lowpass", fs=sample_rate, output="sos")
    bass_samples = sosfilt(sos, samples)
    hop_length = max(sample_rate // 10, 1)
    rms_values = librosa.feature.rms(
        y=bass_samples,
        frame_length=4096,
        hop_length=hop_length,
    )[0]
    return [
        {
            "time_seconds": round(index * hop_length / sample_rate, 3),
            "rms": float(value),
        }
        for index, value in enumerate(rms_values)
    ]


def detect_possible_laughter(samples: np.ndarray, sample_rate: int):
    hop_length = max(sample_rate // 25, 1)
    frame_length = 2048
    rms = librosa.feature.rms(
        y=samples,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    centroid = librosa.feature.spectral_centroid(
        y=samples,
        sr=sample_rate,
        n_fft=frame_length,
        hop_length=hop_length,
    )[0]
    zero_crossing = librosa.feature.zero_crossing_rate(
        y=samples,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]
    threshold = max(float(np.quantile(rms, 0.55)) * 1.3, 0.012)
    voice_like = (
        (rms >= threshold)
        & (centroid >= 250)
        & (centroid <= 3800)
        & (zero_crossing <= 0.28)
    )

    active_indexes = np.flatnonzero(voice_like)
    runs = []
    if active_indexes.size:
        groups = np.split(
            active_indexes,
            np.flatnonzero(np.diff(active_indexes) > 2) + 1,
        )
        runs = [
            (int(group[0]), int(group[-1]))
            for group in groups
            if group.size >= 2
        ]

    bursts = [
        run
        for run in runs
        if 0.06 <= (run[1] - run[0] + 1) * hop_length / sample_rate <= 0.55
    ]
    candidates = []
    group = []
    for burst in bursts:
        if (
            group
            and (burst[0] - group[-1][1]) * hop_length / sample_rate > 0.55
        ):
            if len(group) >= 3:
                candidates.append(group)
            group = []
        group.append(burst)
    if len(group) >= 3:
        candidates.append(group)

    laughter = []
    for candidate in candidates:
        start = candidate[0][0] * hop_length / sample_rate
        end = (candidate[-1][1] + 1) * hop_length / sample_rate
        if end - start > 2.5:
            continue
        burst_count = len(candidate)
        confidence = min(0.78, 0.38 + 0.07 * (burst_count - 3))
        laughter.append(
            {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "confidence": round(confidence, 3),
            }
        )
    return laughter


def analyze_music(
    video_path: Path,
    ffmpeg_path: str,
    temporary_root: Path,
    timeout_seconds: int | None = 300,
    include_bass_energy: bool = False,
):
    temporary_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="music-analysis-",
        dir=temporary_root,
    ) as temporary_directory:
        audio_path = Path(temporary_directory) / "audio.wav"
        command = [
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
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MusicAnalysisError(
                "FFmpeg tardó demasiado en extraer el audio."
            ) from exc
        except OSError as exc:
            raise MusicAnalysisError("No se pudo iniciar FFmpeg.") from exc

        if result.returncode != 0:
            raise MusicAnalysisError(
                f"FFmpeg no pudo extraer el audio: {result.stderr.strip()}"
            )

        try:
            samples, sample_rate = librosa.load(
                str(audio_path),
                sr=SAMPLE_RATE,
                mono=True,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise MusicAnalysisError(
                f"No se pudo leer el audio extraído: {exc}"
            ) from exc

    if samples.size == 0:
        raise MusicAnalysisError("La pista de audio está vacía.")

    tempo, beat_frames = librosa.beat.beat_track(
        y=samples,
        sr=sample_rate,
        trim=False,
    )
    tempo_values = np.asarray(tempo).reshape(-1)
    tempo_bpm = (
        float(tempo_values[0])
        if tempo_values.size and tempo_values[0] > 0
        else None
    )

    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate)
    onset_frames = librosa.onset.onset_detect(
        y=samples,
        sr=sample_rate,
        backtrack=False,
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate)

    energy_hop = sample_rate
    rms_values = librosa.feature.rms(
        y=samples,
        frame_length=2048,
        hop_length=energy_hop,
    )[0]
    energy = [
        {
            "time_seconds": round(index * energy_hop / sample_rate, 3),
            "rms": float(value),
        }
        for index, value in enumerate(rms_values)
    ]

    analysis = {
        "duration_seconds": samples.size / sample_rate,
        "sample_rate": sample_rate,
        "tempo_bpm": tempo_bpm,
        "beat_times_seconds": [round(float(time), 3) for time in beat_times],
        "onset_times_seconds": [round(float(time), 3) for time in onset_times],
        "energy_per_second": energy,
        "possible_laughter": detect_possible_laughter(samples, sample_rate),
    }
    if include_bass_energy:
        analysis["bass_energy_samples"] = _bass_energy(samples, sample_rate)
    return analysis
