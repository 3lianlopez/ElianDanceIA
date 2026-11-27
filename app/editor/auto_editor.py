import math
from typing import Any

import numpy as np

MIN_CUT_INTERVAL = 1.2
MAX_CUT_INTERVAL = 3.0
TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TRACK_SMOOTHING_WINDOW_SECONDS = 0.35
TRACK_SMOOTHING_SIGMA_SECONDS = 0.2


def _scale(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None or reference <= 0:
        return None
    return min(value / reference, 1.0)


def _percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * 0.95)]


def _bass_impact_times(samples: list[dict[str, Any]]) -> list[float]:
    if len(samples) < 3:
        return []
    values = [float(sample["rms"]) for sample in samples]
    if max(values, default=0.0) <= 0:
        return []

    threshold = float(np.quantile(values, 0.85))
    peaks = [
        (float(sample["time_seconds"]), values[index])
        for index, sample in enumerate(samples[1:-1], start=1)
        if values[index] >= threshold
        and values[index] >= values[index - 1]
        and values[index] > values[index + 1]
    ]
    selected = []
    for time_seconds, strength in sorted(peaks, key=lambda peak: peak[1], reverse=True):
        if all(abs(time_seconds - previous_time) >= 0.3 for previous_time, _ in selected):
            selected.append((time_seconds, strength))
    return sorted(time_seconds for time_seconds, _ in selected)


def _render_timeline_event_times(
    segments: list[dict[str, Any]],
    event_times: list[float],
) -> list[float]:
    rendered_times = []
    timeline_start = 0.0
    for segment in segments:
        source_start = float(segment["start_seconds"])
        source_end = float(segment["end_seconds"])
        rendered_times.extend(
            round(timeline_start + event_time - source_start, 3)
            for event_time in event_times
            if source_start <= event_time < source_end
        )
        timeline_start += source_end - source_start
    return sorted(rendered_times)


def _render_timeline_transition_times(
    segments: list[dict[str, Any]],
) -> list[float]:
    transition_times = []
    timeline_time = 0.0
    for segment in segments[:-1]:
        timeline_time += (
            float(segment["end_seconds"]) - float(segment["start_seconds"])
        )
        transition_times.append(round(timeline_time, 3))
    return transition_times


def _nearest_value(samples: list[dict[str, Any]], time_seconds: float, key: str):
    available = [
        sample
        for sample in samples
        if sample.get(key) is not None
    ]
    if not available:
        return None
    nearest = min(
        available,
        key=lambda sample: abs(sample["time_seconds"] - time_seconds),
    )
    return nearest[key]


def _candidate_score(
    time_seconds: float,
    pose_frames: list[dict[str, Any]],
    energy_samples: list[dict[str, Any]],
    motion_reference: float | None,
    energy_reference: float | None,
    event_source: str,
):
    nearby_motion = [
        frame["motion_score"]
        for frame in pose_frames
        if frame.get("motion_score") is not None
        and abs(frame["time_seconds"] - time_seconds) <= 0.31
    ]
    motion = max(nearby_motion) if nearby_motion else None
    energy = _nearest_value(energy_samples, time_seconds, "rms")
    motion_score = _scale(motion, motion_reference)
    energy_score = _scale(energy, energy_reference)

    evidence = [
        score
        for score in (motion_score, energy_score)
        if score is not None
    ]
    if motion_score is not None and energy_score is not None:
        score = 0.7 * motion_score + 0.3 * energy_score
    elif evidence:
        score = evidence[0]
    else:
        score = 0.0

    return {
        "time_seconds": round(time_seconds, 3),
        "score": round(score, 4),
        "movement_score": (
            round(motion_score, 4) if motion_score is not None else None
        ),
        "energy_score": round(energy_score, 4) if energy_score is not None else None,
        "basis": event_source,
    }


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _body_center_limits(
    frame: dict[str, Any],
    crop_width: float,
    crop_height: float,
) -> tuple[float, float, float, float]:
    body = frame["bounding_box"]

    min_x = max(crop_width / 2, body["x"] + body["width"] - crop_width / 2)
    max_x = min(1 - crop_width / 2, body["x"] + crop_width / 2)
    min_y = max(crop_height / 2, body["y"] + body["height"] - crop_height / 2)
    max_y = min(1 - crop_height / 2, body["y"] + crop_height / 2)

    if min_x > max_x:
        min_x, max_x = crop_width / 2, 1 - crop_width / 2
    if min_y > max_y:
        min_y, max_y = crop_height / 2, 1 - crop_height / 2

    return min_x, max_x, min_y, max_y


def _body_aware_center(
    frame: dict[str, Any],
    crop_width: float,
    crop_height: float,
    face_tracking_enabled: bool,
    preserve_full_body: bool,
) -> dict[str, float]:
    face = frame.get("face_center") if face_tracking_enabled else None
    preferred_x = face["x"] if face is not None else frame["center_x"]
    preferred_y = face["y"] if face is not None else frame["center_y"]
    if preserve_full_body:
        min_x, max_x, min_y, max_y = _body_center_limits(
            frame,
            crop_width,
            crop_height,
        )
    else:
        min_x, max_x = crop_width / 2, 1 - crop_width / 2
        min_y, max_y = crop_height / 2, 1 - crop_height / 2
    return {
        "x": _clamp(preferred_x, min_x, max_x),
        "y": _clamp(preferred_y, min_y, max_y),
    }


def _face_track(
    start: float,
    end: float,
    pose_frames: list[dict[str, Any]],
    crop_width: float,
    crop_height: float,
    face_tracking_enabled: bool = True,
    preserve_full_body: bool = True,
    smoothing_window_seconds: float = TRACK_SMOOTHING_WINDOW_SECONDS,
    smoothing_sigma_seconds: float = TRACK_SMOOTHING_SIGMA_SECONDS,
) -> list[dict[str, float]]:
    detected_frames = [
        frame for frame in pose_frames if frame.get("detected") is True
    ]
    if not detected_frames:
        return [
            {"time_seconds": 0.0, "x": 0.5, "y": 0.5},
            {"time_seconds": round(end - start, 3), "x": 0.5, "y": 0.5},
        ]

    interior = [
        frame
        for frame in detected_frames
        if start < frame["time_seconds"] < end
    ]
    endpoint_frames = [
        min(
            detected_frames,
            key=lambda frame: abs(frame["time_seconds"] - endpoint),
        )
        for endpoint in (start, end)
    ]
    samples = [endpoint_frames[0], *interior, endpoint_frames[1]]

    by_time = {}
    for frame in samples:
        local_time = _clamp(frame["time_seconds"] - start, 0.0, end - start)
        by_time[round(local_time, 3)] = frame

    track = []
    timed_frames = sorted(by_time.items())
    smoothing_window_seconds = _clamp(smoothing_window_seconds, 0.1, 0.8)
    smoothing_sigma_seconds = _clamp(smoothing_sigma_seconds, 0.05, 0.4)
    centers = [
        _body_aware_center(
            frame,
            crop_width,
            crop_height,
            face_tracking_enabled,
            preserve_full_body,
        )
        for _, frame in timed_frames
    ]
    for index, (time_seconds, frame) in enumerate(timed_frames):
        weighted_centers = []
        for other_index, (other_time, _) in enumerate(timed_frames):
            distance = abs(other_time - time_seconds)
            if distance > smoothing_window_seconds:
                continue
            weight = math.exp(
                -0.5 * (distance / smoothing_sigma_seconds) ** 2
            )
            weighted_centers.append((weight, centers[other_index]))

        total_weight = sum(weight for weight, _ in weighted_centers)
        smoothed_x = sum(
            weight * center["x"] for weight, center in weighted_centers
        ) / total_weight
        smoothed_y = sum(
            weight * center["y"] for weight, center in weighted_centers
        ) / total_weight
        if preserve_full_body:
            min_x, max_x, min_y, max_y = _body_center_limits(
                frame,
                crop_width,
                crop_height,
            )
        else:
            min_x, max_x = crop_width / 2, 1 - crop_width / 2
            min_y, max_y = crop_height / 2, 1 - crop_height / 2
        track.append(
            {
                "time_seconds": time_seconds,
                "x": _clamp(smoothed_x, min_x, max_x),
                "y": _clamp(smoothed_y, min_y, max_y),
            }
        )
    return track


def build_edit_plan(
    pose_analysis: dict[str, Any],
    music_analysis: dict[str, Any],
    source_metadata: dict[str, Any],
    profile_settings: dict[str, Any] | None = None,
    editing_tags: set[str] | None = None,
) -> dict[str, Any]:
    duration = float(music_analysis["duration_seconds"])
    if duration <= 0:
        raise ValueError("La duración del vídeo debe ser mayor que cero.")

    pose_frames = pose_analysis["frames"]
    energy_samples = music_analysis["energy_per_second"]
    motion_values = [
        float(frame["motion_score"])
        for frame in pose_frames
        if frame.get("motion_score") is not None
    ]
    energy_values = [
        float(sample["rms"])
        for sample in energy_samples
        if sample.get("rms") is not None
    ]
    motion_reference = _percentile_95(motion_values)
    energy_reference = _percentile_95(energy_values)

    beat_times = music_analysis["beat_times_seconds"]
    onset_times = music_analysis["onset_times_seconds"]
    if beat_times:
        candidate_times = beat_times
        event_source = "beat"
    elif onset_times:
        candidate_times = onset_times
        event_source = "musical_onset"
    else:
        candidate_times = []
        time_seconds = MAX_CUT_INTERVAL
        while time_seconds < duration:
            candidate_times.append(time_seconds)
            time_seconds += MAX_CUT_INTERVAL
        event_source = "provisional_interval"

    candidates = [
        _candidate_score(
            float(time_seconds),
            pose_frames,
            energy_samples,
            motion_reference,
            energy_reference,
            event_source,
        )
        for time_seconds in candidate_times
        if MIN_CUT_INTERVAL <= time_seconds <= duration - MIN_CUT_INTERVAL
    ]

    selected = []
    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if all(
            abs(candidate["time_seconds"] - cut["time_seconds"])
            >= MIN_CUT_INTERVAL
            for cut in selected
        ):
            selected.append(candidate)
    selected.sort(key=lambda item: item["time_seconds"])

    while True:
        boundaries = [0.0] + [cut["time_seconds"] for cut in selected] + [duration]
        gap_to_fill = next(
            (
                (left, right)
                for left, right in zip(boundaries, boundaries[1:])
                if right - left > MAX_CUT_INTERVAL
            ),
            None,
        )
        if gap_to_fill is None:
            break

        left, right = gap_to_fill
        lower_bound = left + MIN_CUT_INTERVAL
        upper_bound = min(left + MAX_CUT_INTERVAL, right - MIN_CUT_INTERVAL)
        available = [
            candidate
            for candidate in candidates
            if lower_bound <= candidate["time_seconds"] <= upper_bound
            and all(
                abs(candidate["time_seconds"] - cut["time_seconds"])
                >= MIN_CUT_INTERVAL
                for cut in selected
            )
        ]
        if available:
            cut = max(available, key=lambda item: item["score"])
        else:
            cut = {
                "time_seconds": round(left + MAX_CUT_INTERVAL, 3),
                "score": 0.0,
                "movement_score": None,
                "energy_score": None,
                "basis": "provisional_interval",
            }
        selected.append(cut)
        selected.sort(key=lambda item: item["time_seconds"])

    detected_frames = [
        frame for frame in pose_frames if frame.get("detected") is True
    ]
    profile_settings = profile_settings or {}
    face_tracking_enabled = bool(profile_settings.get("face_tracking", True))
    preserve_full_body = bool(profile_settings.get("preserve_full_body", True))
    smoothing_window_seconds = float(
        profile_settings.get(
            "smoothing_window_seconds",
            TRACK_SMOOTHING_WINDOW_SECONDS,
        )
    )
    smoothing_sigma_seconds = float(
        profile_settings.get(
            "smoothing_sigma_seconds",
            TRACK_SMOOTHING_SIGMA_SECONDS,
        )
    )
    source_video = source_metadata["video"]
    source_width = float(source_video["width"])
    source_height = float(source_video["height"])
    rotation = int(source_video.get("rotation_degrees") or 0) % 360
    if rotation in (90, 270):
        source_width, source_height = source_height, source_width
    source_aspect = source_width / source_height
    target_aspect = TARGET_WIDTH / TARGET_HEIGHT
    base_crop_width = min(1.0, target_aspect / source_aspect)
    base_crop_height = min(1.0, source_aspect / target_aspect)
    editing_tags = set(editing_tags or ())
    bass_zoom_enabled = "bass_zoom" in editing_tags
    glitch_enabled = "glitch" in editing_tags
    intro_flash_enabled = "intro_flash" in editing_tags
    intro_fade_enabled = "intro_fade" in editing_tags
    flash_transitions_enabled = "flash_transitions" in editing_tags
    beat_flash_enabled = "beat_flash" in editing_tags
    cinematic_color_enabled = "cinematic_color" in editing_tags
    film_grain_enabled = "film_grain" in editing_tags
    bass_impact_times = (
        _bass_impact_times(music_analysis.get("bass_energy_samples", []))
        if bass_zoom_enabled
        else []
    )

    boundaries = [0.0] + [cut["time_seconds"] for cut in selected] + [duration]
    segments = []
    for start, end in zip(boundaries, boundaries[1:]):
        midpoint = (start + end) / 2
        nearby_cut = min(
            selected,
            key=lambda cut: abs(cut["time_seconds"] - midpoint),
            default=None,
        )
        desired_zoom = (
            1.0 + 0.1 * nearby_cut["score"] if nearby_cut is not None else 1.0
        )
        segment_frames = [
            frame
            for frame in detected_frames
            if start <= frame["time_seconds"] <= end
        ]
        safe_zooms = [
            min(
                base_crop_width / frame["bounding_box"]["width"],
                base_crop_height / frame["bounding_box"]["height"],
            )
            for frame in segment_frames
            if frame["bounding_box"]["width"] > 0
            and frame["bounding_box"]["height"] > 0
        ]
        safe_zoom_limit = max(
            1.0,
            min(safe_zooms, default=1.2),
        )
        zoom = min(desired_zoom, safe_zoom_limit)
        crop_width = base_crop_width / zoom
        crop_height = base_crop_height / zoom
        face_track = _face_track(
            start,
            end,
            pose_frames,
            crop_width,
            crop_height,
            face_tracking_enabled=face_tracking_enabled,
            preserve_full_body=preserve_full_body,
            smoothing_window_seconds=smoothing_window_seconds,
            smoothing_sigma_seconds=smoothing_sigma_seconds,
        )
        midpoint_track = min(
            face_track,
            key=lambda point: abs(point["time_seconds"] - (midpoint - start)),
        )
        segments.append(
            {
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "focus_center": {"x": midpoint_track["x"], "y": midpoint_track["y"]},
                "face_track": face_track,
                "zoom": round(zoom, 3),
                "max_zoom": round(min(1.2, max(zoom, safe_zoom_limit)), 3),
                "bass_zoom_times": [
                    time_seconds
                    for time_seconds in bass_impact_times
                    if start <= time_seconds < end
                ],
                "speed": 1.0,
            }
        )

    rendered_beat_times = _render_timeline_event_times(
        segments,
        [float(time_seconds) for time_seconds in beat_times],
    )
    transition_times = _render_timeline_transition_times(segments)
    glitch_times = rendered_beat_times[::2] if glitch_enabled else []
    beat_flash_times = rendered_beat_times[::4] if beat_flash_enabled else []

    return {
        "style_profile": "ELIAN_DANCE_STYLE_01",
        "profile_status": "provisional",
        "editing_tags": sorted(editing_tags),
        "effects": {
            "glitch": {
                "enabled": glitch_enabled,
                "times_seconds": glitch_times,
            },
            "bass_zoom": {
                "enabled": bass_zoom_enabled,
                "times_seconds": bass_impact_times,
            },
            "intro_flash": {"enabled": intro_flash_enabled},
            "intro_fade": {"enabled": intro_fade_enabled},
            "flash_transitions": {
                "enabled": flash_transitions_enabled,
                "times_seconds": transition_times if flash_transitions_enabled else [],
            },
            "beat_flash": {
                "enabled": beat_flash_enabled,
                "times_seconds": beat_flash_times,
            },
            "cinematic_color": {"enabled": cinematic_color_enabled},
            "film_grain": {"enabled": film_grain_enabled},
        },
        "target": {
            "width": TARGET_WIDTH,
            "height": TARGET_HEIGHT,
            "color_space": "SDR",
        },
        "face_tracking": {
            "enabled": face_tracking_enabled,
            "mode": (
                "preserve_full_body"
                if preserve_full_body
                else "face_priority"
            )
            if face_tracking_enabled
            else "body_center",
            "detected_frames": sum(
                frame.get("face_center") is not None for frame in pose_frames
            ),
            "samples": len(pose_frames),
        },
        "duration_seconds": round(duration, 3),
        "cut_points": selected,
        "segments": segments,
    }


def build_gameplay_edit_plan(
    music_analysis: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    plan = build_edit_plan(
        {"frames": []},
        music_analysis,
        source_metadata,
        {"face_tracking": False, "preserve_full_body": False},
    )
    plan["style_profile"] = "ELIAN_ARC_RAIDERS_TIKTOK_01"
    plan["target"]["layout"] = "portrait_blurred_background"
    plan["face_tracking"] = {
        "enabled": False,
        "mode": "gameplay",
        "detected_frames": 0,
        "samples": 0,
    }
    return plan
