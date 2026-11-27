import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import UploadFile
from pydantic import ValidationError

from app.api import videos as videos_api
from app.api.videos import (
    GameplayClipRequest,
    GameplayHighlightsAnalysisRequest,
    GameplayHighlightsRenderRequest,
    GameplayMomentRequest,
    VideoWorkflowRequest,
    _build_video_edit_plan,
    _deduplicate_highlight_segments,
    _validated_gameplay_sources,
    render_gameplay_highlights,
    _suggest_gameplay_title,
    read_video_metadata,
    upload_video,
)
from app.security import AuthenticatedUser


class GameplayApiTests(unittest.TestCase):
    def test_overlapping_highlight_segments_are_merged_or_trimmed(self):
        segments = [
            {
                "video_id": "video-a",
                "start_seconds": 10,
                "end_seconds": 30,
                "event_time_seconds": 15,
                "event_type": "action",
                "confidence": 0.7,
            },
            {
                "video_id": "video-a",
                "start_seconds": 12,
                "end_seconds": 20,
                "event_time_seconds": 16,
                "event_type": "enemy_down",
                "confidence": 0.8,
            },
            {
                "video_id": "video-a",
                "start_seconds": 20,
                "end_seconds": 40,
                "event_time_seconds": 25,
                "event_type": "action",
                "confidence": 0.9,
            },
            {
                "video_id": "video-a",
                "start_seconds": 35,
                "end_seconds": 55,
                "event_time_seconds": 48,
                "event_type": "possible_laughter",
                "confidence": 0.6,
            },
        ]

        result = _deduplicate_highlight_segments(
            segments,
            {"video-a": 0},
        )

        self.assertEqual(
            [
                (segment["start_seconds"], segment["end_seconds"])
                for segment in result
            ],
            [(10, 40), (40, 55)],
        )
        self.assertTrue(
            all(
                previous["end_seconds"] <= current["start_seconds"]
                for previous, current in zip(result, result[1:])
            )
        )

    def test_gameplay_batch_rejects_more_than_ten_videos(self):
        with self.assertRaises(ValidationError):
            GameplayHighlightsAnalysisRequest(
                videos=[
                    GameplayClipRequest(
                        video_id=f"{index:032x}",
                        filename=f"clip-{index}.mp4",
                    )
                    for index in range(11)
                ],
                platform="tiktok",
            )

    def test_title_suggestion_reflects_detected_moment_types(self):
        title = _suggest_gameplay_title(
            {"action", "possible_laughter", "enemy_down"}
        )

        self.assertIn("Risas", title)
        self.assertIn("bengalas", title)

    def test_batch_source_validation_accepts_long_clips(self):
        source = GameplayClipRequest(
            video_id="a" * 32,
            filename="long-session.mp4",
        )
        metadata = {
            "duration_seconds": 4 * 60 * 60,
            "audio": {"codec": "aac"},
        }
        with (
            patch("app.api.videos._get_video_path", return_value=Path("clip.mp4")),
            patch("app.api.videos.read_video_metadata", return_value=metadata),
        ):
            sources = _validated_gameplay_sources([source])

        self.assertEqual(sources[0]["metadata"]["duration_seconds"], 4 * 60 * 60)

    def test_batch_upload_does_not_probe_or_limit_clip_duration(self):
        with tempfile.TemporaryDirectory() as upload_directory:
            with (
                patch.object(
                    videos_api,
                    "ORIGINAL_VIDEOS_DIR",
                    Path(upload_directory),
                ),
                patch("app.api.videos.read_video_metadata") as probe,
            ):
                upload = UploadFile(
                    filename="long-session.mp4",
                    file=io.BytesIO(b"video-data"),
                )
                result = asyncio.run(upload_video(upload))

            probe.assert_not_called()
            self.assertEqual(result["filename"], "long-session.mp4")
            self.assertEqual(len(list(Path(upload_directory).iterdir())), 1)

    def test_video_stream_duration_is_used_instead_of_longer_audio_duration(self):
        probe_result = Mock(
            returncode=0,
            stdout=json.dumps(
                {
                    "format": {
                        "format_name": "mov,mp4",
                        "duration": "301.25",
                    },
                    "streams": [
                        {
                            "codec_type": "video",
                            "codec_name": "h264",
                            "width": 1920,
                            "height": 1080,
                            "duration": "300.0",
                        },
                        {
                            "codec_type": "audio",
                            "codec_name": "aac",
                            "duration": "301.25",
                            "sample_rate": "44100",
                            "channels": 2,
                        },
                    ],
                }
            ),
            stderr="",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.mp4"
            path.write_bytes(b"test")
            with (
                patch("app.api.videos._get_video_path", return_value=path),
                patch("app.api.videos.shutil.which", return_value="ffprobe"),
                patch("app.api.videos.subprocess.run", return_value=probe_result),
            ):
                metadata = read_video_metadata("a" * 32)

        self.assertEqual(metadata["duration_seconds"], 300)

    def test_highlight_render_saves_youtube_output_with_matching_thumbnail(self):
        user = AuthenticatedUser(
            google_sub="google-user",
            email="dancer@example.com",
            display_name="Dancer",
            picture_url=None,
        )
        video = GameplayClipRequest(
            video_id="a" * 32,
            filename="arc.mp4",
        )
        moment = GameplayMomentRequest(
            id="moment-1",
            video_id=video.video_id,
            filename=video.filename,
            event_type="action",
            start_seconds=1,
            end_seconds=9,
            event_time_seconds=5,
            confidence=0.8,
        )
        overlapping_moment = GameplayMomentRequest(
            id="moment-2",
            video_id=video.video_id,
            filename=video.filename,
            event_type="enemy_down",
            start_seconds=6,
            end_seconds=14,
            event_time_seconds=8,
            confidence=0.7,
        )
        request = GameplayHighlightsRenderRequest(
            videos=[video],
            moments=[moment, overlapping_moment],
            platform="youtube",
            title="Combate final",
        )
        metadata = {
            "duration_seconds": 20,
            "audio": {"codec": "aac"},
            "video": {"color_transfer": "bt709"},
        }
        with (
            tempfile.TemporaryDirectory() as output_directory,
            patch("app.api.videos._get_video_path", return_value=Path("clip.mp4")),
            patch("app.api.videos.read_video_metadata", return_value=metadata),
            patch("app.api.videos.shutil.which", return_value="ffmpeg"),
            patch(
                "app.api.videos.PROCESSED_VIDEOS_DIR",
                Path(output_directory),
            ),
            patch(
                "app.api.videos.render_highlight_reel",
                return_value={
                    "filename": "combate-final.mp4",
                    "size_bytes": 2048,
                    "width": 1920,
                    "height": 1080,
                    "encoder": "libx264",
                    "fallback_reason": None,
                },
            ) as render,
            patch("app.api.videos.create_highlight_thumbnail") as thumbnail,
        ):
            result = render_gameplay_highlights(request, user)

        self.assertEqual(result["platform"], "youtube")
        self.assertEqual((result["width"], result["height"]), (1920, 1080))
        self.assertIn("combate-final", result["relative_path"])
        self.assertTrue(result["thumbnail_path"].endswith("_thumbnail.jpg"))
        self.assertEqual(result["moment_count"], 1)
        self.assertEqual(result["duration_seconds"], 13)
        render.assert_called_once()
        self.assertEqual(len(render.call_args.args[1]), 1)
        self.assertEqual(render.call_args.args[1][0]["end_seconds"], 14)
        thumbnail.assert_called_once()

    def test_arc_raiders_workflow_skips_pose_analysis_and_builds_portrait_plan(self):
        user = AuthenticatedUser(
            google_sub="google-user",
            email="dancer@example.com",
            display_name="Dancer",
            picture_url=None,
        )
        metadata = {
            "audio": {"codec": "aac"},
            "video": {
                "width": 1920,
                "height": 1080,
                "rotation_degrees": 0,
                "color_transfer": "bt709",
            },
        }
        music_analysis = {
            "duration_seconds": 6.0,
            "energy_per_second": [],
            "beat_times_seconds": [2.0, 4.0],
            "onset_times_seconds": [],
        }
        with (
            patch("app.api.videos._get_video_path", return_value=Path("game.mp4")),
            patch("app.api.videos.read_video_metadata", return_value=metadata),
            patch("app.api.videos.shutil.which", return_value="ffmpeg"),
            patch("app.api.videos.analyze_music", return_value=music_analysis),
            patch("app.api.videos.analyze_dance") as analyze_dance,
            patch("app.api.videos.get_active_profile") as get_active_profile,
        ):
            result = _build_video_edit_plan(
                "a" * 32,
                user,
                VideoWorkflowRequest(workflow_id="tiktok_arc_raiders"),
            )

        analyze_dance.assert_not_called()
        get_active_profile.assert_not_called()
        self.assertEqual(result["workflow_id"], "tiktok_arc_raiders")
        self.assertEqual(result["target"]["width"], 1080)
        self.assertEqual(result["target"]["height"], 1920)
        self.assertEqual(
            result["target"]["layout"],
            "portrait_blurred_background",
        )
        self.assertEqual(
            result["editing_profile"]["name"],
            "ARC RAIDERS · TikTok vertical",
        )


if __name__ == "__main__":
    unittest.main()
