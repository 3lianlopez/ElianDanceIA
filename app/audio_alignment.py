import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks

SAMPLE_RATE = 22050
HOP_LENGTH = 512
MIN_MATCH_CONFIDENCE = 0.6
MIN_PEAK_DISTANCE_SECONDS = 0.1
PEAK_SMOOTHING_SIGMA_FRAMES = 0.8
CONTENT_SIMILARITY_WEIGHT = 0.35
MAX_ALIGNMENT_CANDIDATES = 15
MIN_CANDIDATE_DISTANCE_SECONDS = 1.0
AMBIGUOUS_SCORE_MARGIN = 0.03
MFCC_COUNT = 20


class AudioAlignmentError(RuntimeError):
    pass


def _extract_audio(
    ffmpeg_path: str,
    source_path: Path,
    output_path: Path,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> None:
    command = [
        ffmpeg_path,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
    ]
    if start_seconds is not None:
        command.extend(["-ss", f"{start_seconds:.6f}"])
    if duration_seconds is not None:
        command.extend(["-t", f"{duration_seconds:.6f}"])
    command.extend(
        [
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-y",
            str(output_path),
        ]
    )
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioAlignmentError(
            "FFmpeg tardó demasiado al preparar el audio para sincronizar."
        ) from exc
    except OSError as exc:
        raise AudioAlignmentError(
            "No se pudo iniciar FFmpeg para sincronizar las pistas."
        ) from exc

    if result.returncode != 0:
        detail = next(
            (
                line.strip()
                for line in reversed(result.stderr.splitlines())
                if line.strip()
            ),
            "error desconocido",
        )
        raise AudioAlignmentError(
            f"FFmpeg no pudo preparar el audio para sincronizar: {detail}"
        )


def _audio_features(audio_path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        samples, sample_rate = librosa.load(
            str(audio_path),
            sr=SAMPLE_RATE,
            mono=True,
        )
        if samples.size == 0:
            return (
                np.array([], dtype=np.float64),
                np.empty((MFCC_COUNT, 0), dtype=np.float64),
            )
        envelope = librosa.onset.onset_strength(
            y=samples,
            sr=sample_rate,
            hop_length=HOP_LENGTH,
        )
        mfcc = librosa.feature.mfcc(
            y=samples,
            sr=sample_rate,
            n_mfcc=MFCC_COUNT,
            hop_length=HOP_LENGTH,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioAlignmentError(
            f"No se pudo analizar el audio para sincronizar: {exc}"
        ) from exc
    return (
        np.asarray(envelope, dtype=np.float64),
        np.asarray(mfcc, dtype=np.float64),
    )


def _sound_peak_envelope(envelope: np.ndarray) -> np.ndarray:
    if envelope.size == 0:
        return np.array([], dtype=np.float64)
    variability = float(np.std(envelope))
    if variability <= 1e-10:
        return np.zeros_like(envelope, dtype=np.float64)

    peak_indexes, _ = find_peaks(
        envelope,
        distance=max(
            1,
            round(
                MIN_PEAK_DISTANCE_SECONDS * SAMPLE_RATE / HOP_LENGTH
            ),
        ),
        prominence=max(variability * 0.15, 1e-10),
    )
    if peak_indexes.size < 3:
        return np.array([], dtype=np.float64)

    peak_envelope = np.zeros_like(envelope, dtype=np.float64)
    peak_envelope[peak_indexes] = 1.0
    return gaussian_filter1d(
        peak_envelope,
        sigma=PEAK_SMOOTHING_SIGMA_FRAMES,
    )


def _peak_alignment_scores(
    video_envelope: np.ndarray,
    track_envelope: np.ndarray,
) -> tuple[bool, np.ndarray]:
    video_peaks = _sound_peak_envelope(video_envelope)
    track_peaks = _sound_peak_envelope(track_envelope)
    video_is_template = video_peaks.size <= track_peaks.size
    template = video_peaks if video_is_template else track_peaks
    search = track_peaks if video_is_template else video_peaks
    minimum_frames = int(2 * SAMPLE_RATE / HOP_LENGTH)
    if template.size < minimum_frames:
        return video_is_template, np.array([], dtype=np.float64)

    if not np.any(search):
        return video_is_template, np.array([], dtype=np.float64)

    window_size = template.size
    correlation = correlate(
        search,
        template,
        mode="valid",
        method="fft",
    )
    cumulative_squares = np.concatenate(
        ([0.0], np.cumsum(np.square(search), dtype=np.float64))
    )
    window_square_sum = (
        cumulative_squares[window_size:] - cumulative_squares[:-window_size]
    )
    template_energy = float(np.dot(template, template))
    scores = correlation / np.sqrt(
        np.maximum(window_square_sum * template_energy, 1e-12)
    )
    return video_is_template, np.clip(scores, 0, 1)


def _match_sound_peaks(
    video_envelope: np.ndarray,
    track_envelope: np.ndarray,
) -> dict[str, float | bool]:
    video_is_template, scores = _peak_alignment_scores(
        video_envelope,
        track_envelope,
    )
    if scores.size == 0:
        return {
            "matched": False,
            "offset_seconds": 0.0,
            "confidence": 0.0,
        }
    best_index = int(np.argmax(scores))
    confidence = float(scores[best_index])
    if confidence < MIN_MATCH_CONFIDENCE:
        return {
            "matched": False,
            "offset_seconds": 0.0,
            "confidence": round(confidence, 3),
        }
    offset_sign = 1 if video_is_template else -1
    return {
        "matched": True,
        "offset_seconds": round(
            offset_sign * best_index * HOP_LENGTH / SAMPLE_RATE,
            3,
        ),
        "confidence": round(confidence, 3),
    }


def _content_similarity(
    video_mfcc: np.ndarray,
    track_mfcc: np.ndarray,
    candidate_index: int,
    video_is_template: bool,
) -> float:
    if video_is_template:
        reference = video_mfcc
        candidate = track_mfcc[:, candidate_index : candidate_index + video_mfcc.shape[1]]
    else:
        reference = track_mfcc
        candidate = video_mfcc[:, candidate_index : candidate_index + track_mfcc.shape[1]]
    frame_count = min(reference.shape[1], candidate.shape[1])
    minimum_frames = int(2 * SAMPLE_RATE / HOP_LENGTH)
    if frame_count < minimum_frames:
        return 0.0

    reference = reference[:, :frame_count]
    candidate = candidate[:, :frame_count]
    reference = (
        reference - np.mean(reference, axis=1, keepdims=True)
    ) / np.maximum(np.std(reference, axis=1, keepdims=True), 1e-6)
    candidate = (
        candidate - np.mean(candidate, axis=1, keepdims=True)
    ) / np.maximum(np.std(candidate, axis=1, keepdims=True), 1e-6)
    reference /= np.maximum(
        np.linalg.norm(reference, axis=0, keepdims=True),
        1e-6,
    )
    candidate /= np.maximum(
        np.linalg.norm(candidate, axis=0, keepdims=True),
        1e-6,
    )
    similarity = float(np.mean(np.sum(reference * candidate, axis=0)))
    return float(np.clip((similarity + 1) / 2, 0, 1))


def _rank_alignment_candidates(
    video_envelope: np.ndarray,
    track_envelope: np.ndarray,
    video_mfcc: np.ndarray,
    track_mfcc: np.ndarray,
) -> list[dict[str, float]]:
    video_is_template, scores = _peak_alignment_scores(
        video_envelope,
        track_envelope,
    )
    if scores.size == 0:
        return []

    minimum_gap = max(
        1,
        round(MIN_CANDIDATE_DISTANCE_SECONDS * SAMPLE_RATE / HOP_LENGTH),
    )
    peak_indexes, _ = find_peaks(
        scores,
        distance=minimum_gap,
        prominence=0.005,
    )
    candidate_indexes = {int(np.argmax(scores)), 0, scores.size - 1}
    candidate_indexes.update(int(index) for index in peak_indexes)
    ordered_indexes = sorted(
        candidate_indexes,
        key=lambda index: scores[index],
        reverse=True,
    )
    selected_indexes = []
    for candidate_index in ordered_indexes:
        if scores[candidate_index] < MIN_MATCH_CONFIDENCE:
            continue
        if any(
            abs(candidate_index - selected_index) < minimum_gap
            for selected_index in selected_indexes
        ):
            continue
        selected_indexes.append(candidate_index)

    offset_sign = 1 if video_is_template else -1
    candidates = []
    for candidate_index in selected_indexes:
        peak_confidence = float(scores[candidate_index])
        content_similarity = _content_similarity(
            video_mfcc,
            track_mfcc,
            candidate_index,
            video_is_template,
        )
        confidence = (
            peak_confidence * (1 - CONTENT_SIMILARITY_WEIGHT)
            + content_similarity * CONTENT_SIMILARITY_WEIGHT
        )
        candidates.append(
            {
                "video_offset_seconds": round(
                    offset_sign * candidate_index * HOP_LENGTH / SAMPLE_RATE,
                    3,
                ),
                "peak_confidence": round(peak_confidence, 3),
                "content_similarity": round(content_similarity, 3),
                "confidence": round(confidence, 3),
            }
        )

    candidates.sort(
        key=lambda candidate: (
            -candidate["confidence"],
            candidate["video_offset_seconds"],
        )
    )
    if candidates:
        best_confidence = candidates[0]["confidence"]
        tied = [
            candidate
            for candidate in candidates
            if best_confidence - candidate["confidence"]
            <= AMBIGUOUS_SCORE_MARGIN
        ]
        if len(tied) > 1:
            tied_offsets = {
                candidate["video_offset_seconds"]
                for candidate in tied
            }
            candidates = sorted(
                tied,
                key=lambda candidate: candidate["video_offset_seconds"],
            ) + [
                candidate
                for candidate in candidates
                if candidate["video_offset_seconds"] not in tied_offsets
            ]
    return candidates[:MAX_ALIGNMENT_CANDIDATES]


def find_audio_alignment_candidates(
    video_path: Path,
    audio_track_path: Path,
    ffmpeg_path: str,
    video_start_seconds: float,
    video_end_seconds: float,
) -> list[dict[str, float]]:
    duration_seconds = video_end_seconds - video_start_seconds
    if duration_seconds <= 0:
        raise AudioAlignmentError(
            "El segmento de vídeo no tiene duración para sincronizar."
        )

    with tempfile.TemporaryDirectory(prefix="audio-alignment-") as directory:
        temporary_path = Path(directory)
        video_audio = temporary_path / "video.wav"
        local_audio = temporary_path / "track.wav"
        _extract_audio(
            ffmpeg_path,
            video_path,
            video_audio,
            start_seconds=video_start_seconds,
            duration_seconds=duration_seconds,
        )
        _extract_audio(ffmpeg_path, audio_track_path, local_audio)
        video_envelope, video_mfcc = _audio_features(video_audio)
        track_envelope, track_mfcc = _audio_features(local_audio)
        return _rank_alignment_candidates(
            video_envelope,
            track_envelope,
            video_mfcc,
            track_mfcc,
        )


def estimate_audio_alignment(
    video_path: Path,
    audio_track_path: Path,
    ffmpeg_path: str,
    video_start_seconds: float,
    video_end_seconds: float,
) -> dict[str, float | bool]:
    candidates = find_audio_alignment_candidates(
        video_path,
        audio_track_path,
        ffmpeg_path,
        video_start_seconds,
        video_end_seconds,
    )
    if not candidates:
        return {
            "matched": False,
            "offset_seconds": 0.0,
            "confidence": 0.0,
        }
    candidate = candidates[0]
    return {
        "matched": True,
        "offset_seconds": candidate["video_offset_seconds"],
        "confidence": candidate["confidence"],
        "peak_confidence": candidate["peak_confidence"],
        "content_similarity": candidate["content_similarity"],
    }
