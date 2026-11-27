import math
import subprocess
import tempfile
from pathlib import Path

import mediapipe as mp
import numpy as np

FRAME_SIZE = 512
SAMPLE_FPS = 10
MIN_LANDMARK_VISIBILITY = 0.5
MIN_FACE_VISIBILITY = 0.25
FACE_LANDMARK_INDEXES = range(11)


class DanceAnalysisError(RuntimeError):
    pass


def _visible_landmarks(landmarks):
    visible = {}
    confidences = []

    for index, landmark in enumerate(landmarks):
        visibility = getattr(landmark, "visibility", None)
        visibility = 1.0 if visibility is None else float(visibility)
        x = float(landmark.x)
        y = float(landmark.y)
        if (
            visibility >= MIN_LANDMARK_VISIBILITY
            and math.isfinite(x)
            and math.isfinite(y)
        ):
            visible[index] = (x, y)
            confidences.append(visibility)

    return visible, confidences


def _bounding_box(landmarks):
    xs = [point[0] for point in landmarks.values()]
    ys = [point[1] for point in landmarks.values()]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    return {
        "x": left,
        "y": top,
        "width": right - left,
        "height": bottom - top,
    }


def _source_point(point, source_width: float, source_height: float):
    scale = min(FRAME_SIZE / source_width, FRAME_SIZE / source_height)
    scaled_width = source_width * scale
    scaled_height = source_height * scale
    padding_x = (FRAME_SIZE - scaled_width) / 2
    padding_y = (FRAME_SIZE - scaled_height) / 2
    return (
        (point[0] * FRAME_SIZE - padding_x) / scaled_width,
        (point[1] * FRAME_SIZE - padding_y) / scaled_height,
    )


def _face_landmarks(landmarks, source_width: float, source_height: float):
    points = []
    confidences = []
    for index in FACE_LANDMARK_INDEXES:
        landmark = landmarks[index]
        visibility = getattr(landmark, "visibility", None)
        visibility = 1.0 if visibility is None else float(visibility)
        x = float(landmark.x)
        y = float(landmark.y)
        if (
            visibility >= MIN_FACE_VISIBILITY
            and math.isfinite(x)
            and math.isfinite(y)
        ):
            points.append(_source_point((x, y), source_width, source_height))
            confidences.append(visibility)

    if not points:
        return None

    nose = landmarks[0]
    nose_visibility = getattr(nose, "visibility", None)
    nose_visibility = 1.0 if nose_visibility is None else float(nose_visibility)
    nose_point = (float(nose.x), float(nose.y))
    if (
        nose_visibility >= MIN_FACE_VISIBILITY
        and math.isfinite(nose_point[0])
        and math.isfinite(nose_point[1])
    ):
        face_center = _source_point(nose_point, source_width, source_height)
    else:
        face_center = (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )
    face_box = _bounding_box({index: point for index, point in enumerate(points)})
    return {
        "center": {"x": face_center[0], "y": face_center[1]},
        "bounding_box": face_box,
        "confidence": sum(confidences) / len(confidences),
    }


def analyze_dance(
    video_path: Path,
    model_path: Path,
    ffmpeg_path: str,
    source_metadata: dict,
):
    source_video = source_metadata["video"]
    source_width = float(source_video["width"])
    source_height = float(source_video["height"])
    rotation = int(source_video.get("rotation_degrees") or 0) % 360
    if rotation in (90, 270):
        source_width, source_height = source_height, source_width
    if source_width <= 0 or source_height <= 0:
        raise DanceAnalysisError("Las dimensiones del vídeo no son válidas.")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    frame_bytes = FRAME_SIZE * FRAME_SIZE * 3
    filter_graph = (
        f"fps={SAMPLE_FPS},"
        f"scale={FRAME_SIZE}:{FRAME_SIZE}:force_original_aspect_ratio=decrease,"
        f"pad={FRAME_SIZE}:{FRAME_SIZE}:(ow-iw)/2:(oh-ih)/2"
    )
    command = [
        ffmpeg_path,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        filter_graph,
        "-an",
        "-sn",
        "-dn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]

    frames = []
    motion_scores = []
    previous_landmarks = None
    process_return_code = None
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        with tempfile.TemporaryFile() as error_output:
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=error_output,
                )
            except OSError as exc:
                raise DanceAnalysisError("No se pudo iniciar FFmpeg.") from exc

            try:
                if process.stdout is None:
                    raise DanceAnalysisError("FFmpeg no abrió el flujo de vídeo.")

                with process.stdout:
                    while raw_frame := process.stdout.read(frame_bytes):
                        if len(raw_frame) != frame_bytes:
                            raise DanceAnalysisError(
                                "FFmpeg devolvió un fotograma incompleto."
                            )

                        frame_index = len(frames)
                        timestamp_ms = round(frame_index * 1000 / SAMPLE_FPS)
                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                                FRAME_SIZE,
                                FRAME_SIZE,
                                3,
                            ),
                        )
                        result = landmarker.detect_for_video(image, timestamp_ms)
                        poses = result.pose_landmarks

                        if not poses:
                            frames.append(
                                {
                                    "time_seconds": timestamp_ms / 1000,
                                    "detected": False,
                                    "face_center": None,
                                }
                            )
                            previous_landmarks = None
                            continue

                        pose_landmarks = poses[0]
                        landmarks, confidences = _visible_landmarks(pose_landmarks)
                        if not landmarks:
                            frames.append(
                                {
                                    "time_seconds": timestamp_ms / 1000,
                                    "detected": False,
                                    "face_center": None,
                                }
                            )
                            previous_landmarks = None
                            continue

                        common_indexes = (
                            landmarks.keys() & previous_landmarks.keys()
                            if previous_landmarks is not None
                            else ()
                        )
                        displacements = [
                            math.dist(landmarks[index], previous_landmarks[index])
                            for index in common_indexes
                        ]
                        motion_score = (
                            sum(displacements) / len(displacements)
                            if displacements
                            else None
                        )
                        if motion_score is not None:
                            motion_scores.append(motion_score)

                        source_landmarks = {
                            index: _source_point(point, source_width, source_height)
                            for index, point in landmarks.items()
                        }
                        face = _face_landmarks(
                            pose_landmarks,
                            source_width,
                            source_height,
                        )
                        frames.append(
                            {
                                "time_seconds": timestamp_ms / 1000,
                                "detected": True,
                                "center_x": sum(
                                    point[0] for point in source_landmarks.values()
                                )
                                / len(source_landmarks),
                                "center_y": sum(
                                    point[1] for point in source_landmarks.values()
                                )
                                / len(source_landmarks),
                                "bounding_box": _bounding_box(source_landmarks),
                                "face_center": face["center"] if face else None,
                                "face_bounding_box": (
                                    face["bounding_box"] if face else None
                                ),
                                "face_confidence": (
                                    face["confidence"] if face else None
                                ),
                                "visible_landmarks": len(landmarks),
                                "confidence": sum(confidences) / len(confidences),
                                "motion_score": motion_score,
                            }
                        )
                        previous_landmarks = landmarks
            finally:
                if process.poll() is None:
                    process.terminate()
                process_return_code = process.wait()

            error_output.seek(0)
            ffmpeg_error = error_output.read().decode("utf-8", errors="replace").strip()

    if process_return_code != 0:
        raise DanceAnalysisError(
            f"FFmpeg no pudo decodificar el vídeo: {ffmpeg_error or 'error desconocido'}"
        )
    if not frames:
        raise DanceAnalysisError("No se pudieron extraer fotogramas del vídeo.")

    detected_frames = sum(frame["detected"] for frame in frames)
    face_detected_frames = sum(frame.get("face_center") is not None for frame in frames)
    return {
        "sampling_fps": SAMPLE_FPS,
        "frames": frames,
        "summary": {
            "frames_sampled": len(frames),
            "poses_detected": detected_frames,
            "detection_rate": detected_frames / len(frames),
            "face_detected_frames": face_detected_frames,
            "face_detection_rate": face_detected_frames / len(frames),
            "average_motion": (
                sum(motion_scores) / len(motion_scores) if motion_scores else None
            ),
        },
    }
