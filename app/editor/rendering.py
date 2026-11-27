import subprocess
import tempfile
from pathlib import Path
from typing import Any
import unicodedata

import cv2
import numpy as np

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}


class VideoRenderError(RuntimeError):
    pass


def _first_error_line(message: str) -> str:
    return next(
        (line.strip() for line in message.splitlines() if line.strip()),
        "error desconocido",
    )


def _ffmpeg_number(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _track_expression(track: list[dict[str, float]], axis: str) -> str:
    if not track:
        return "0.5"
    if len(track) == 1:
        return _ffmpeg_number(track[0][axis])

    expression = _ffmpeg_number(track[-1][axis])
    for first, second in reversed(list(zip(track, track[1:]))):
        first_time = first["time_seconds"]
        second_time = second["time_seconds"]
        first_value = first[axis]
        second_value = second[axis]
        span = max(second_time - first_time, 0.001)
        interpolated = (
            f"{_ffmpeg_number(first_value)}+"
            f"({_ffmpeg_number(second_value)}-{_ffmpeg_number(first_value)})*"
            f"(t-{_ffmpeg_number(first_time)})/{_ffmpeg_number(span)}"
        )
        expression = (
            f"if(lt(t,{_ffmpeg_number(second_time)}),"
            f"{interpolated},{expression})"
        )
    return (
        f"if(lt(t,{_ffmpeg_number(track[0]['time_seconds'])}),"
        f"{_ffmpeg_number(track[0][axis])},{expression})"
    )


def _bass_zoom_expression(segment: dict[str, Any], fps: int = 30) -> str:
    base_zoom = float(segment.get("zoom", 1.0))
    max_zoom = min(
        max(float(segment.get("max_zoom", base_zoom)), base_zoom),
        1.2,
    )
    impacts = segment.get("bass_zoom_times", [])
    if max_zoom <= base_zoom or not impacts:
        return "1"

    max_pulse = min(max_zoom / base_zoom, 1.2)
    expression = "1"
    half_duration_frames = max(1, round(0.12 * fps))
    for impact_time in impacts:
        local_time = float(impact_time) - float(segment["start_seconds"])
        center_frame = max(0, round(local_time * fps))
        start_frame = max(0, center_frame - half_duration_frames)
        end_frame = center_frame + half_duration_frames
        pulse = (
            f"if(between(on,{start_frame},{end_frame}),"
            f"1+({_ffmpeg_number(max_pulse)}-1)*"
            f"(1-abs(on-{center_frame})/{half_duration_frames}),1)"
        )
        expression = f"max({expression},{pulse})"
    return expression


def _glitch_enable_expression(beat_times: list[float]) -> str:
    return "+".join(
        (
            "between(t,"
            f"{_ffmpeg_number(max(0.0, beat_time - 0.035))},"
            f"{_ffmpeg_number(beat_time + 0.065)})"
        )
        for beat_time in beat_times
    )


def _nvenc_status(ffmpeg_path: str) -> tuple[bool, str | None]:
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:r=1:d=1",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, None
    return False, _first_error_line(result.stderr)


def _hdr_to_sdr_filter(transfer: str) -> str:
    return (
        f"zscale=transferin={transfer}:transfer=linear:npl=100,"
        "format=gbrpf32le,"
        "tonemap=tonemap=hable:desat=2,"
        "zscale=primaries=bt709:transfer=bt709:matrix=bt709:range=tv,"
        "format=yuv420p"
    )


def _gameplay_segment_filters(
    source_label: str,
    segment: dict[str, Any],
    index: int,
    video_label: str,
) -> list[str]:
    background_source = f"[backgroundsource{index}]"
    foreground_source = f"[foregroundsource{index}]"
    background = f"[background{index}]"
    foreground = f"[foreground{index}]"
    trim = (
        f"{source_label}trim=start={segment['start_seconds']}:"
        f"end={segment['end_seconds']},setpts=PTS-STARTPTS,"
        f"split=2{background_source}{foreground_source}"
    )
    return [
        trim,
        f"{background_source}scale={TARGET_WIDTH}:{TARGET_HEIGHT}:"
        "force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},boxblur=20:10{background}",
        f"{foreground_source}scale={TARGET_WIDTH}:{TARGET_HEIGHT}:"
        "force_original_aspect_ratio=decrease:force_divisible_by=2:"
        f"flags=lanczos{foreground}",
        f"{background}{foreground}overlay=(W-w)/2:(H-h)/2,"
        f"fps=30,setsar=1,format=yuv420p{video_label}",
    ]


def _replacement_audio_filter(
    source_label: str,
    duration_seconds: float,
    offset_seconds: float,
    output_label: str,
) -> str:
    if offset_seconds >= 0:
        aligned_source = (
            f"{source_label}atrim=start={_ffmpeg_number(offset_seconds)},"
            "asetpts=PTS-STARTPTS,"
        )
    else:
        delay_ms = round(-offset_seconds * 1000)
        aligned_source = (
            f"{source_label}asetpts=PTS-STARTPTS,"
            f"adelay={delay_ms}|{delay_ms},"
        )
    return (
        f"{aligned_source}aresample=44100,"
        "aformat=sample_fmts=fltp:sample_rates=44100:"
        "channel_layouts=stereo,apad,"
        f"atrim=duration={_ffmpeg_number(duration_seconds)},"
        f"asetpts=PTS-STARTPTS{output_label}"
    )


def _filter_graph(
    plan: dict[str, Any],
    source_metadata: dict[str, Any],
    replace_audio: bool = False,
    audio_offset_seconds: float = 0.0,
) -> str:
    segments = plan["segments"]
    layout = plan.get("target", {}).get("layout")
    preserve_gameplay = layout == "portrait_blurred_background"
    filters = []
    transfer = (
        (source_metadata["video"].get("color_transfer") or "").lower()
    )
    source_label = "[0:v]"
    if transfer in HDR_TRANSFERS:
        filters.append(f"[0:v]{_hdr_to_sdr_filter(transfer)}[sdrinput]")
        source_label = "[sdrinput]"

    if len(segments) > 1:
        split_labels = "".join(f"[source{index}]" for index in range(len(segments)))
        filters.append(f"{source_label}split={len(segments)}{split_labels}")
    else:
        split_labels = source_label

    video_labels = []
    for index, segment in enumerate(segments):
        video_label = f"[video{index}]"
        source_label = f"[source{index}]" if len(segments) > 1 else split_labels
        if preserve_gameplay:
            filters.extend(
                _gameplay_segment_filters(
                    source_label,
                    segment,
                    index,
                    video_label,
                )
            )
            video_labels.append(video_label)
            continue

        zoom = min(max(float(segment.get("zoom", 1.0)), 1.0), 1.2)
        track = segment.get("face_track", [])
        center_x = _track_expression(track, "x")
        center_y = _track_expression(track, "y")
        crop_x = f"min(max(({center_x})*iw-ow/2,0),iw-ow)"
        crop_y = f"min(max(({center_y})*ih-oh/2,0),ih-oh)"
        bass_zoom_times = segment.get("bass_zoom_times", [])
        bass_zoom_filter = ""
        if bass_zoom_times:
            zoom_expression = _bass_zoom_expression(segment)
            bass_zoom_filter = (
                f",zoompan=z='{zoom_expression}':"
                "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d=1:s={TARGET_WIDTH}x{TARGET_HEIGHT}:fps=30"
            )
        filters.append(
            f"{source_label}trim=start={segment['start_seconds']}:"
            f"end={segment['end_seconds']},setpts=PTS-STARTPTS,"
            f"crop=w='min(iw,ih*9/16)/{zoom}':"
            f"h='min(ih,iw*16/9)/{zoom}':"
            f"x='{crop_x}':y='{crop_y}',"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=lanczos,"
            f"fps=30{bass_zoom_filter},setsar=1,format=yuv420p{video_label}"
        )
        video_labels.append(video_label)

    effects = plan.get("effects", {})
    glitch_effect = effects.get("glitch", {})
    glitch_times = glitch_effect.get("times_seconds", [])
    transition_effect = effects.get("flash_transitions", {})
    beat_flash_effect = effects.get("beat_flash", {})
    post_effects = []
    if effects.get("intro_fade", {}).get("enabled"):
        post_effects.append("intro_fade")
    if effects.get("intro_flash", {}).get("enabled"):
        post_effects.append("intro_flash")
    if transition_effect.get("enabled") and transition_effect.get("times_seconds"):
        post_effects.append("flash_transitions")
    if beat_flash_effect.get("enabled") and beat_flash_effect.get("times_seconds"):
        post_effects.append("beat_flash")
    if effects.get("cinematic_color", {}).get("enabled"):
        post_effects.append("cinematic_color")
    if effects.get("film_grain", {}).get("enabled"):
        post_effects.append("film_grain")
    if glitch_effect.get("enabled") and glitch_times:
        post_effects.append("glitch")

    video_output = "videoout" if not post_effects else "post0"
    filters.append(
        f"{''.join(video_labels)}concat=n={len(segments)}:v=1:a=0"
        f"[{video_output}]"
    )
    current_video_label = video_output
    for index, effect_name in enumerate(post_effects):
        next_video_label = (
            "videoout"
            if index == len(post_effects) - 1
            else f"post{index + 1}"
        )
        source = f"[{current_video_label}]"
        destination = f"[{next_video_label}]"
        if effect_name == "intro_fade":
            filters.append(
                f"{source}fade=t=in:st=0:d=0.35:color=black{destination}"
            )
        elif effect_name == "intro_flash":
            filters.append(
                f"{source}drawbox=x=0:y=0:w=iw:h=ih:"
                "color=white@0.7:t=fill:enable='between(t,0,0.12)'"
                f"{destination}"
            )
        elif effect_name in {"flash_transitions", "beat_flash"}:
            times = (
                transition_effect["times_seconds"]
                if effect_name == "flash_transitions"
                else beat_flash_effect["times_seconds"]
            )
            enable = _glitch_enable_expression(times)
            opacity = "0.55" if effect_name == "flash_transitions" else "0.35"
            filters.append(
                f"{source}drawbox=x=0:y=0:w=iw:h=ih:"
                f"color=white@{opacity}:t=fill:enable='{enable}'"
                f"{destination}"
            )
        elif effect_name == "cinematic_color":
            filters.append(
                f"{source}eq=contrast=1.08:saturation=1.12:brightness=0.01"
                f"{destination}"
            )
        elif effect_name == "film_grain":
            filters.append(f"{source}noise=alls=4:allf=t+u{destination}")
        elif effect_name == "glitch":
            enable = _glitch_enable_expression(glitch_times)
            filters.append(
                f"{source}format=rgba,"
                "rgbashift=rh=4:bh=-4:rv=1:bv=-1:edge=smear:"
                f"enable='{enable}',format=yuv420p{destination}"
            )
        current_video_label = next_video_label
    audio_source = "[1:a:0]" if replace_audio else "[0:a:0]"
    if replace_audio:
        filters.append(
            _replacement_audio_filter(
                audio_source,
                float(plan["duration_seconds"]),
                audio_offset_seconds,
                "[audioout]",
            )
        )
    else:
        filters.append(
            f"{audio_source}atrim=start=0:end={plan['duration_seconds']},"
            "asetpts=PTS-STARTPTS[audioout]"
        )
    return ";".join(filters)


def _render_once(
    ffmpeg_path: str,
    video_path: Path,
    output_path: Path,
    plan: dict[str, Any],
    source_metadata: dict[str, Any],
    encoder: str,
    audio_track_path: Path | None,
    audio_offset_seconds: float,
):
    if encoder == "h264_nvenc":
        encoder_options = ["-preset", "p5", "-cq", "19", "-b:v", "0"]
    else:
        encoder_options = ["-preset", "medium", "-crf", "18"]

    try:
        with tempfile.TemporaryDirectory(prefix="elian-dance-") as directory:
            filter_path = Path(directory) / "filter.txt"
            command = [
                ffmpeg_path,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
            ]
            if audio_track_path is not None:
                command.extend(["-i", str(audio_track_path)])
            command.extend(
                [
                    "-/filter_complex",
                    str(filter_path),
                    "-map",
                    "[videoout]",
                    "-map",
                    "[audioout]",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c:v",
                    encoder,
                    *encoder_options,
                    "-pix_fmt",
                    "yuv420p",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                    "-color_range",
                    "tv",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(output_path),
                ]
            )
            filter_path.write_text(
                _filter_graph(
                    plan,
                    source_metadata,
                    replace_audio=audio_track_path is not None,
                    audio_offset_seconds=audio_offset_seconds,
                ),
                encoding="ascii",
            )
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError("El renderizado tardó más de 30 minutos.") from exc
    except OSError as exc:
        raise VideoRenderError("No se pudo preparar o iniciar FFmpeg.") from exc

    if result.returncode != 0:
        raise VideoRenderError(
            f"FFmpeg no pudo renderizar el vídeo: "
            f"{_first_error_line(result.stderr)}"
        )


def render_video(
    video_path: Path,
    output_path: Path,
    ffmpeg_path: str,
    plan: dict[str, Any],
    source_metadata: dict[str, Any],
    audio_track_path: Path | None = None,
    audio_offset_seconds: float = 0.0,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_video = source_metadata["video"]
    transfer = (source_video.get("color_transfer") or "").lower()
    nvenc_available, nvenc_error = _nvenc_status(ffmpeg_path)
    encoder = "h264_nvenc" if nvenc_available else "libx264"
    fallback_reason = None if nvenc_available else nvenc_error

    try:
        _render_once(
            ffmpeg_path,
            video_path,
            output_path,
            plan,
            source_metadata,
            encoder,
            audio_track_path,
            audio_offset_seconds,
        )
    except VideoRenderError as exc:
        if encoder != "h264_nvenc":
            output_path.unlink(missing_ok=True)
            raise
        output_path.unlink(missing_ok=True)
        fallback_reason = str(exc)
        encoder = "libx264"
        _render_once(
            ffmpeg_path,
            video_path,
            output_path,
            plan,
            source_metadata,
            encoder,
            audio_track_path,
            audio_offset_seconds,
        )

    warnings = []
    if transfer in HDR_TRANSFERS:
        warnings.append(
            "La fuente HDR se convirtió a SDR BT.709 con tone mapping."
        )
    layout = plan.get("target", {}).get("layout")
    rotation = int(source_video.get("rotation_degrees") or 0) % 360
    source_width = source_video["width"]
    source_height = source_video["height"]
    if rotation in (90, 270):
        source_width, source_height = source_height, source_width
    minimum_source = (
        (1080, 608)
        if layout == "portrait_blurred_background"
        else (TARGET_WIDTH, TARGET_HEIGHT)
    )
    if source_width < minimum_source[0] or source_height < minimum_source[1]:
        warnings.append(
            "La fuente tiene baja resolución; el escalado de salida "
            "no añade detalle."
        )

    return {
        "filename": output_path.name,
        "relative_path": str(Path("storage") / "processed_videos" / output_path.name),
        "size_bytes": output_path.stat().st_size,
        "width": TARGET_WIDTH,
        "height": TARGET_HEIGHT,
        "encoder": encoder,
        "fallback_reason": fallback_reason,
        "warnings": warnings,
    }


def _highlight_filter_graph(
    sources: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    target_width: int,
    target_height: int,
    replace_audio: bool = False,
    audio_offset_seconds: float = 0.0,
) -> str:
    source_indexes = {
        source["video_id"]: index for index, source in enumerate(sources)
    }
    segments_by_source = {
        source["video_id"]: [
            (index, segment)
            for index, segment in enumerate(segments)
            if segment["video_id"] == source["video_id"]
        ]
        for source in sources
    }
    filters = []
    video_labels = []
    audio_labels = []

    for source_index, source in enumerate(sources):
        source_segments = segments_by_source[source["video_id"]]
        source_label = f"[{source_index}:v]"
        transfer = (
            source["metadata"]["video"].get("color_transfer") or ""
        ).lower()
        if transfer in HDR_TRANSFERS:
            sdr_label = f"[sdr{source_index}]"
            filters.append(
                f"{source_label}{_hdr_to_sdr_filter(transfer)}{sdr_label}"
            )
            source_label = sdr_label

        if len(source_segments) > 1:
            labels = "".join(
                f"[gameplay{source_index}_{segment_index}]"
                for segment_index, _ in source_segments
            )
            filters.append(f"{source_label}split={len(source_segments)}{labels}")
        else:
            labels = f"[gameplay{source_index}_{source_segments[0][0]}]"
            filters.append(f"{source_label}null{labels}")

        if not replace_audio:
            has_audio = source["metadata"].get("audio") is not None
            if has_audio and len(source_segments) > 1:
                audio_labels_for_source = "".join(
                    f"[gameaudio{source_index}_{segment_index}]"
                    for segment_index, _ in source_segments
                )
                filters.append(
                    f"[{source_index}:a:0]asplit={len(source_segments)}"
                    f"{audio_labels_for_source}"
                )
            elif has_audio:
                filters.append(
                    f"[{source_index}:a:0]anull"
                    f"[gameaudio{source_index}_{source_segments[0][0]}]"
                )

    for segment_index, segment in enumerate(segments):
        source_index = source_indexes[segment["video_id"]]
        video_source = f"[gameplay{source_index}_{segment_index}]"
        background_source = f"[highlightbgsource{segment_index}]"
        foreground_source = f"[highlightfgsource{segment_index}]"
        background = f"[highlightbg{segment_index}]"
        foreground = f"[highlightfg{segment_index}]"
        start = _ffmpeg_number(float(segment["start_seconds"]))
        end = _ffmpeg_number(float(segment["end_seconds"]))
        filters.append(
            f"{video_source}trim=start={start}:end={end},"
            f"setpts=PTS-STARTPTS,fps=30,split=2"
            f"{background_source}{foreground_source}"
        )
        filters.append(
            f"{background_source}scale={target_width}:{target_height}:"
            "force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_width}:{target_height},boxblur=10:5{background}"
        )
        filters.append(
            f"{foreground_source}scale={target_width}:{target_height}:"
            "force_original_aspect_ratio=decrease:force_divisible_by=2:"
            f"flags=lanczos{foreground}"
        )
        video_label = f"[highlightvideo{segment_index}]"
        filters.append(
            f"{background}{foreground}overlay=(W-w)/2:(H-h)/2,"
            f"setsar=1,format=yuv420p{video_label}"
        )
        video_labels.append(video_label)

        if not replace_audio:
            source = sources[source_index]
            audio_label = f"[highlightaudio{segment_index}]"
            segment_duration = max(
                float(segment["end_seconds"]) - float(segment["start_seconds"]),
                0.01,
            )
            if source["metadata"].get("audio") is None:
                filters.append(
                    f"anullsrc=r=44100:cl=stereo,atrim=duration="
                    f"{_ffmpeg_number(segment_duration)},"
                    f"asetpts=PTS-STARTPTS{audio_label}"
                )
            else:
                audio_source = f"[gameaudio{source_index}_{segment_index}]"
                fade_out_start = max(segment_duration - 0.04, 0.0)
                filters.append(
                    f"{audio_source}atrim=start={start}:end={end},"
                    "asetpts=PTS-STARTPTS,aresample=44100,"
                    "aformat=sample_fmts=fltp:sample_rates=44100:"
                    "channel_layouts=stereo,"
                    f"afade=t=in:st=0:d=0.02,"
                    f"afade=t=out:st={_ffmpeg_number(fade_out_start)}:d=0.04"
                    f"{audio_label}"
                )
            audio_labels.append(audio_label)

    if replace_audio:
        duration = sum(
            max(
                float(segment["end_seconds"]) - float(segment["start_seconds"]),
                0.01,
            )
            for segment in segments
        )
        filters.append(
            _replacement_audio_filter(
                f"[{len(sources)}:a:0]",
                duration,
                audio_offset_seconds,
                "[highlightaudioout]",
            )
        )
        filters.append(
            f"{''.join(video_labels)}concat=n={len(segments)}:v=1:a=0"
            "[highlightout]"
        )
    else:
        joined_labels = "".join(
            f"{video}{audio}"
            for video, audio in zip(video_labels, audio_labels)
        )
        filters.append(
            f"{joined_labels}concat=n={len(segments)}:v=1:a=1"
            "[highlightout][highlightaudioout]"
        )
    return ";".join(filters)


def _render_highlight_once(
    ffmpeg_path: str,
    sources: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    output_path: Path,
    target_width: int,
    target_height: int,
    encoder: str,
    audio_track_path: Path | None,
    audio_offset_seconds: float,
):
    if encoder == "h264_nvenc":
        encoder_options = ["-preset", "p4", "-cq", "19", "-b:v", "0"]
    else:
        encoder_options = ["-preset", "veryfast", "-crf", "19"]

    try:
        with tempfile.TemporaryDirectory(prefix="elian-highlights-") as directory:
            filter_path = Path(directory) / "filter.txt"
            filter_path.write_text(
                _highlight_filter_graph(
                    sources,
                    segments,
                    target_width,
                    target_height,
                    replace_audio=audio_track_path is not None,
                    audio_offset_seconds=audio_offset_seconds,
                ),
                encoding="ascii",
            )
            command = [
                ffmpeg_path,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
            ]
            for source in sources:
                command.extend(["-i", str(source["path"])])
            if audio_track_path is not None:
                command.extend(["-i", str(audio_track_path)])
            command.extend(
                [
                    "-/filter_complex",
                    str(filter_path),
                    "-map",
                    "[highlightout]",
                    "-map",
                    "[highlightaudioout]",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c:v",
                    encoder,
                    *encoder_options,
                    "-pix_fmt",
                    "yuv420p",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-colorspace",
                    "bt709",
                    "-color_range",
                    "tv",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    "-y",
                    str(output_path),
                ]
            )
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=1800,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError("El montaje tardó más de 30 minutos.") from exc
    except OSError as exc:
        raise VideoRenderError("No se pudo preparar o iniciar FFmpeg.") from exc

    if result.returncode != 0:
        raise VideoRenderError(
            f"FFmpeg no pudo crear el montaje: {_first_error_line(result.stderr)}"
        )


def render_highlight_reel(
    sources: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    output_path: Path,
    ffmpeg_path: str,
    target_width: int,
    target_height: int,
    audio_track_path: Path | None = None,
    audio_offset_seconds: float = 0.0,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nvenc_available, nvenc_error = _nvenc_status(ffmpeg_path)
    encoder = "h264_nvenc" if nvenc_available else "libx264"
    fallback_reason = None if nvenc_available else nvenc_error

    try:
        _render_highlight_once(
            ffmpeg_path,
            sources,
            segments,
            output_path,
            target_width,
            target_height,
            encoder,
            audio_track_path,
            audio_offset_seconds,
        )
    except VideoRenderError as exc:
        if encoder != "h264_nvenc":
            output_path.unlink(missing_ok=True)
            raise
        output_path.unlink(missing_ok=True)
        fallback_reason = str(exc)
        encoder = "libx264"
        _render_highlight_once(
            ffmpeg_path,
            sources,
            segments,
            output_path,
            target_width,
            target_height,
            encoder,
            audio_track_path,
            audio_offset_seconds,
        )

    return {
        "filename": output_path.name,
        "size_bytes": output_path.stat().st_size,
        "width": target_width,
        "height": target_height,
        "encoder": encoder,
        "fallback_reason": fallback_reason,
    }


def _thumbnail_text_lines(title: str, max_width: int):
    normalized = (
        unicodedata.normalize("NFKD", title)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    words = normalized.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and cv2.getTextSize(
            candidate,
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            2,
        )[0][0] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[-2:]


def _draw_thumbnail_neon_text(image, lines, target_width, target_height):
    font = cv2.FONT_HERSHEY_TRIPLEX
    font_scale = min(1.0, max(0.55, target_width / 1200))
    thickness = max(2, round(font_scale * 3))
    line_height = max(42, round(58 * font_scale))
    baseline_y = target_height - max(36, round(target_height * 0.045))
    positions = []
    for line in reversed(lines):
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        x = max(32, (target_width - text_size[0]) // 2)
        positions.append((line, (x, baseline_y)))
        baseline_y -= line_height

    glow = np.zeros_like(image)
    for line, origin in positions:
        cv2.putText(
            glow,
            line,
            origin,
            font,
            font_scale,
            (255, 80, 235),
            thickness + 12,
            cv2.LINE_AA,
        )
    glow = cv2.GaussianBlur(glow, (0, 0), sigmaX=max(5, target_width / 160))
    cv2.addWeighted(glow, 0.5, image, 1, 0, image)

    text_layer = np.zeros_like(image)
    for line, (x, y) in positions:
        cv2.putText(
            text_layer,
            line,
            (x + 2, y + 3),
            font,
            font_scale,
            (255, 35, 185),
            thickness + 7,
            cv2.LINE_AA,
        )
        cv2.putText(
            text_layer,
            line,
            (x, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    cv2.addWeighted(text_layer, 0.92, image, 1, 0, image)


def _add_surreal_cover_details(image, seed):
    height, width = image.shape[:2]
    details = np.zeros_like(image)
    rng = np.random.default_rng(seed)

    for _ in range(max(28, width // 8)):
        x = int(rng.integers(12, max(13, width - 12)))
        y = int(rng.integers(12, max(13, height - 12)))
        radius = int(rng.integers(1, max(2, width // 500 + 1)))
        color = (255, 190, 90) if rng.random() < 0.5 else (180, 90, 255)
        cv2.circle(details, (x, y), radius, color, -1, cv2.LINE_AA)

    orb_center = (int(width * 0.82), int(height * 0.23))
    cv2.ellipse(
        details,
        orb_center,
        (max(22, width // 14), max(22, width // 14)),
        -25,
        0,
        360,
        (255, 90, 220),
        max(2, width // 360),
        cv2.LINE_AA,
    )
    cv2.ellipse(
        details,
        orb_center,
        (max(32, width // 11), max(12, width // 32)),
        -25,
        15,
        345,
        (255, 190, 80),
        max(1, width // 540),
        cv2.LINE_AA,
    )

    corner_length = max(32, width // 14)
    line_width = max(2, width // 420)
    cyan = (255, 220, 100)
    magenta = (220, 80, 255)
    for color, x, y, x_direction, y_direction in (
        (cyan, 20, 20, 1, 1),
        (magenta, width - 20, 20, -1, 1),
        (magenta, 20, height - 20, 1, -1),
        (cyan, width - 20, height - 20, -1, -1),
    ):
        cv2.line(
            details,
            (x, y),
            (x + x_direction * corner_length, y),
            color,
            line_width,
            cv2.LINE_AA,
        )
        cv2.line(
            details,
            (x, y),
            (x, y + y_direction * corner_length),
            color,
            line_width,
            cv2.LINE_AA,
        )

    glow = cv2.GaussianBlur(details, (0, 0), sigmaX=max(3, width / 180))
    cv2.addWeighted(glow, 0.4, image, 1, 0, image)
    cv2.addWeighted(details, 0.8, image, 1, 0, image)


def create_highlight_thumbnail(
    video_path: Path,
    output_path: Path,
    time_seconds: float,
    title: str,
    target_width: int,
    target_height: int,
):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoRenderError("No se pudo abrir el vídeo para crear la miniatura.")
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(time_seconds, 0) * 1000)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise VideoRenderError("No se pudo extraer el fotograma de la miniatura.")

    source_height, source_width = frame.shape[:2]
    scale = max(target_width / source_width, target_height / source_height)
    background = cv2.resize(
        frame,
        (round(source_width * scale), round(source_height * scale)),
        interpolation=cv2.INTER_CUBIC,
    )
    crop_x = (background.shape[1] - target_width) // 2
    crop_y = (background.shape[0] - target_height) // 2
    background = background[
        crop_y : crop_y + target_height,
        crop_x : crop_x + target_width,
    ]
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=28)

    foreground_scale = min(target_width / source_width, target_height / source_height)
    foreground = cv2.resize(
        frame,
        (
            max(1, round(source_width * foreground_scale)),
            max(1, round(source_height * foreground_scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )
    left = (target_width - foreground.shape[1]) // 2
    top = (target_height - foreground.shape[0]) // 2
    background[
        top : top + foreground.shape[0],
        left : left + foreground.shape[1],
    ] = foreground

    overlay = background.copy()
    banner_height = max(120, int(target_height * 0.19))
    cv2.rectangle(
        overlay,
        (0, target_height - banner_height),
        (target_width, target_height),
        (8, 10, 20),
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.78, background, 0.22, 0, background)
    _add_surreal_cover_details(
        background,
        seed=int(max(time_seconds, 0) * 1000) + target_width,
    )
    badge_text = "ARC RAIDERS  /  GAMEPLAY"
    cv2.putText(
        background,
        badge_text,
        (max(28, int(target_width * 0.055)), max(44, int(target_height * 0.055))),
        cv2.FONT_HERSHEY_DUPLEX,
        min(0.85, max(0.5, target_width / 1500)),
        (255, 245, 220),
        2,
        cv2.LINE_AA,
    )
    lines = _thumbnail_text_lines(title, target_width - 64)
    _draw_thumbnail_neon_text(
        background,
        lines,
        target_width,
        target_height,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(
        str(output_path),
        background,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    ):
        raise VideoRenderError("OpenCV no pudo guardar la miniatura.")
