from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from app.analyzers.music_analyzer import MusicAnalysisError, analyze_music


class GameplayAnalysisError(RuntimeError):
    pass


SAMPLE_INTERVAL_SECONDS = 0.5
FRAME_WIDTH = 320
FRAME_HEIGHT = 180


def _red_flare_score(frame: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(hsv, np.array((0, 130, 170)), np.array((10, 255, 255)))
    upper_red = cv2.inRange(
        hsv,
        np.array((170, 130, 170)),
        np.array((180, 255, 255)),
    )
    mask = cv2.bitwise_or(lower_red, upper_red)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_pixels = int(cv2.countNonZero(mask))
    if red_pixels < 45:
        return 0.0
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    largest_region = max(
        (cv2.contourArea(contour) for contour in contours),
        default=0.0,
    )
    frame_area = float(frame.shape[0] * frame.shape[1])
    total_score = min(1.0, red_pixels / (frame_area * 0.025))
    region_score = min(1.0, largest_region / (frame_area * 0.01))
    return round(0.45 * total_score + 0.55 * region_score, 3)


def _gameplay_frame_events(video_path: Path, duration_seconds: float):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise GameplayAnalysisError("No se pudo leer el vídeo para analizarlo.")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frame_interval = max(1, round(fps * SAMPLE_INTERVAL_SECONDS))
    frames = []
    previous_gray = None
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = frame_index / fps
            if timestamp > duration_seconds + SAMPLE_INTERVAL_SECONDS:
                break
            if frame_index % frame_interval != 0:
                frame_index += 1
                continue
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion = (
                float(np.mean(cv2.absdiff(gray, previous_gray))) / 255.0
                if previous_gray is not None
                else 0.0
            )
            frames.append(
                {
                    "time_seconds": timestamp,
                    "motion": motion,
                    "red_flare": _red_flare_score(frame),
                }
            )
            previous_gray = gray
            frame_index += 1
    except cv2.error as exc:
        raise GameplayAnalysisError(
            "OpenCV no pudo decodificar uno de los fotogramas."
        ) from exc
    finally:
        capture.release()

    if not frames:
        raise GameplayAnalysisError("No se encontraron fotogramas analizables.")
    return frames


def _event_moment(
    video_id,
    filename,
    duration,
    event_type,
    time_seconds,
    score,
    pre_roll_seconds=4.0,
    post_roll_seconds=6.0,
):
    start = max(0.0, time_seconds - pre_roll_seconds)
    end = min(duration, time_seconds + post_roll_seconds)
    if end - start < 2.0:
        start = max(0.0, end - 2.0)
    return {
        "id": uuid4().hex,
        "video_id": video_id,
        "filename": filename,
        "event_type": event_type,
        "start_seconds": round(start, 2),
        "end_seconds": round(end, 2),
        "event_time_seconds": round(time_seconds, 2),
        "confidence": round(float(np.clip(score, 0.0, 1.0)), 2),
    }


def _laughter_moment(video_id, filename, duration, event):
    time_seconds = (event["start_seconds"] + event["end_seconds"]) / 2
    moment = _event_moment(
        video_id,
        filename,
        duration,
        "possible_laughter",
        time_seconds,
        event["confidence"],
    )
    moment["start_seconds"] = round(
        max(0.0, event["start_seconds"] - 15.0),
        2,
    )
    moment["end_seconds"] = round(
        min(duration, event["end_seconds"] + 4.0),
        2,
    )
    return moment


def _group_flare_events(frames):
    flare_frames = [frame for frame in frames if frame["red_flare"] >= 0.42]
    groups = []
    for frame in flare_frames:
        if (
            not groups
            or frame["time_seconds"] - groups[-1][-1]["time_seconds"] > 1.5
        ):
            groups.append([frame])
        else:
            groups[-1].append(frame)
    return [
        max(group, key=lambda frame: frame["red_flare"])
        for group in groups
    ]


def _candidate_frame_events(frames):
    motion_scores = np.asarray([frame["motion"] for frame in frames], dtype=float)
    action_frames = []
    if motion_scores.size >= 3:
        motion_threshold = max(float(np.quantile(motion_scores, 0.88)), 0.16)
        action_frames = [
            frame for frame in frames if frame["motion"] >= motion_threshold
        ]
    action_groups = []
    for frame in action_frames:
        if (
            not action_groups
            or frame["time_seconds"] - action_groups[-1][-1]["time_seconds"] > 2.0
        ):
            action_groups.append([frame])
        else:
            action_groups[-1].append(frame)
    action_events = [
        max(group, key=lambda frame: frame["motion"])
        for group in action_groups
    ]
    return action_events, _group_flare_events(frames)


def analyze_gameplay_highlights(
    video_path: Path,
    video_id: str,
    filename: str,
    duration_seconds: float,
    ffmpeg_path: str,
    temporary_root: Path,
):
    if duration_seconds <= 0:
        raise GameplayAnalysisError("La duración del vídeo no es válida.")

    frames = _gameplay_frame_events(video_path, duration_seconds)
    action_events, flare_events = _candidate_frame_events(frames)
    try:
        audio = analyze_music(
            video_path,
            ffmpeg_path,
            temporary_root,
            timeout_seconds=None,
        )
    except MusicAnalysisError as exc:
        raise GameplayAnalysisError(
            "No se pudo analizar el audio. Comprueba que el vídeo incluya una pista de audio."
        ) from exc

    moments = [
        _event_moment(
            video_id,
            filename,
            duration_seconds,
            "action",
            event["time_seconds"],
            event["motion"] / max(
                max((frame["motion"] for frame in frames), default=0.0),
                0.01,
            ),
            pre_roll_seconds=4.0,
            post_roll_seconds=20.0,
        )
        for event in action_events
    ]
    moments.extend(
        _event_moment(
            video_id,
            filename,
            duration_seconds,
            "enemy_down",
            event["time_seconds"],
            event["red_flare"],
        )
        for event in flare_events
    )
    moments.extend(
        _laughter_moment(
            video_id,
            filename,
            duration_seconds,
            event,
        )
        for event in audio["possible_laughter"]
    )
    limited_moments = []
    for event_type in ("enemy_down", "possible_laughter", "action"):
        matching_moments = sorted(
            (
                moment
                for moment in moments
                if moment["event_type"] == event_type
            ),
            key=lambda moment: moment["confidence"],
            reverse=True,
        )
        limited_moments.extend(matching_moments[:4])
    moments = sorted(
        limited_moments,
        key=lambda moment: (moment["start_seconds"], moment["event_type"]),
    )

    return {
        "video_id": video_id,
        "filename": filename,
        "duration_seconds": round(duration_seconds, 2),
        "moments": moments,
    }
