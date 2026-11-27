import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException, UploadFile
from pydantic import ValidationError

from app.api import videos as videos_api
from app.api.videos import (
    AudioAlignmentCandidatesRequest,
    GameplayClipRequest,
    GameplayHighlightsAnalysisRequest,
    GameplayHighlightsRenderRequest,
    GameplayMomentRequest,
    VideoWorkflowRequest,
    _build_video_edit_plan,
    _deduplicate_highlight_segments,
    _validated_gameplay_sources,
    _manual_audio_alignment_for_render,
    get_audio_alignment_candidates,
    render_gameplay_highlights,
    _suggest_gameplay_title,
    read_video_metadata,
    render_video_draft,
    separate_video_music,
    upload_audio_track,
    upload_video,
)
from app.security import AuthenticatedUser


class GameplayApiTests(unittest.TestCase):
    def setUp(self):
        self.user = AuthenticatedUser(
            google_sub="google-user",
            email="dancer@example.com",
            display_name="Dancer",
            picture_url=None,
        )

    def test_render_output_name_is_safe_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as output_directory:
            output_dir = Path(output_directory)
            with patch("app.api.videos.PROCESSED_VIDEOS_DIR", output_dir):
                output_path = videos_api._render_output_path(
                    "Baile final.mp4",
                    "a" * 32,
                )
                self.assertEqual(output_path, output_dir / "Baile final.mp4")

                with self.assertRaises(HTTPException) as unsafe_name:
                    videos_api._render_output_path(
                        "..\\privado",
                        "a" * 32,
                    )
                self.assertEqual(unsafe_name.exception.status_code, 422)

                output_path.touch()
                with self.assertRaises(HTTPException) as duplicate_name:
                    videos_api._render_output_path(
                        "Baile final",
                        "a" * 32,
                    )
                self.assertEqual(duplicate_name.exception.status_code, 409)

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

    def test_audio_alignment_endpoint_returns_ranked_candidates(self):
        video_id = "a" * 32
        audio_track_id = "b" * 32
        expected_candidates = [
            {
                "video_offset_seconds": 67.0,
                "peak_confidence": 0.9,
                "content_similarity": 0.85,
                "confidence": 0.882,
            },
            {
                "video_offset_seconds": 92.0,
                "peak_confidence": 0.88,
                "content_similarity": 0.7,
                "confidence": 0.817,
            },
        ]
        with (
            patch(
                "app.api.videos._get_video_path",
                return_value=Path("dance.mp4"),
            ),
            patch(
                "app.api.videos.read_video_metadata",
                return_value={
                    "duration_seconds": 120.0,
                    "audio": {"codec": "aac"},
                },
            ),
            patch("app.api.videos.shutil.which", return_value="ffmpeg"),
            patch(
                "app.api.videos._get_audio_track_path",
                return_value=Path("song.mp3"),
            ),
            patch(
                "app.api.videos.find_audio_alignment_candidates",
                return_value=expected_candidates,
            ) as find_candidates,
        ):
            result = get_audio_alignment_candidates(
                video_id,
                AudioAlignmentCandidatesRequest(audio_track_id=audio_track_id),
                self.user,
            )

        self.assertEqual(result["candidates"], expected_candidates)
        self.assertEqual(result["automatic_video_offset_seconds"], 67.0)
        find_candidates.assert_called_once_with(
            Path("dance.mp4"),
            Path("song.mp3"),
            "ffmpeg",
            0.0,
            120.0,
        )

    def test_manual_alignment_adds_first_render_segment_offset(self):
        result = _manual_audio_alignment_for_render(67.0, 3.0)

        self.assertTrue(result["matched"])
        self.assertTrue(result["manually_selected"])
        self.assertEqual(result["video_offset_seconds"], 67.0)
        self.assertEqual(result["offset_seconds"], 70.0)
        self.assertIsNone(result["confidence"])

    def test_edit_plan_applies_requested_dance_tags(self):
        user = AuthenticatedUser(
            google_sub="google-user",
            email="dancer@example.com",
            display_name="Dancer",
            picture_url=None,
        )
        metadata = {
            "duration_seconds": 4,
            "audio": {"codec": "aac"},
            "video": {
                "width": 1920,
                "height": 1080,
                "rotation_degrees": 0,
                "color_transfer": "bt709",
            },
        }
        music_analysis = {
            "duration_seconds": 4,
            "energy_per_second": [],
            "beat_times_seconds": [0.5, 1, 1.5, 2],
            "onset_times_seconds": [],
            "bass_energy_samples": [
                {"time_seconds": 0, "rms": 0.1},
                {"time_seconds": 0.1, "rms": 0.2},
                {"time_seconds": 0.2, "rms": 0.9},
                {"time_seconds": 0.3, "rms": 0.1},
                {"time_seconds": 0.4, "rms": 0.1},
            ],
        }
        with (
            patch("app.api.videos._get_video_path", return_value=Path("dance.mp4")),
            patch("app.api.videos.read_video_metadata", return_value=metadata),
            patch("app.api.videos.shutil.which", return_value="ffmpeg"),
            patch("app.api.videos.analyze_music", return_value=music_analysis),
            patch("app.api.videos.analyze_dance", return_value={"frames": []}),
            patch(
                "app.api.videos.get_active_profile",
                return_value={
                    "id": "profile-1",
                    "name": "Baile",
                    "settings": {
                        "face_tracking": True,
                        "preserve_full_body": True,
                    },
                },
            ),
        ):
            result = _build_video_edit_plan(
                "a" * 32,
                user,
                VideoWorkflowRequest(
                    editing_tags=[
                        "motion_tracking",
                        "glitch",
                        "bass_zoom",
                        "intro_flash",
                        "intro_fade",
                        "flash_transitions",
                        "beat_flash",
                        "cinematic_color",
                        "film_grain",
                    ],
                ),
            )

        self.assertTrue(result["face_tracking"]["enabled"])
        self.assertTrue(result["effects"]["glitch"]["enabled"])
        self.assertTrue(result["effects"]["bass_zoom"]["enabled"])
        self.assertTrue(result["effects"]["intro_flash"]["enabled"])
        self.assertTrue(result["effects"]["intro_fade"]["enabled"])
        self.assertTrue(result["effects"]["flash_transitions"]["enabled"])
        self.assertTrue(result["effects"]["beat_flash"]["enabled"])
        self.assertTrue(result["effects"]["cinematic_color"]["enabled"])
        self.assertTrue(result["effects"]["film_grain"]["enabled"])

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

    def test_audio_upload_stores_local_track_with_generated_identifier(self):
        with tempfile.TemporaryDirectory() as upload_directory:
            with patch.object(
                videos_api,
                "AUDIO_TRACKS_DIR",
                Path(upload_directory),
            ):
                upload = UploadFile(
                    filename="licensed-song.wav",
                    file=io.BytesIO(b"audio-data"),
                )
                result = asyncio.run(upload_audio_track(upload, self.user))

            self.assertEqual(result["filename"], "licensed-song.wav")
            self.assertEqual(result["status"], "uploaded")
            self.assertEqual(result["size_bytes"], len(b"audio-data"))
            self.assertTrue(
                (Path(upload_directory) / f"{result['audio_track_id']}.wav").is_file()
            )

    def test_separation_endpoint_returns_experimental_track(self):
        metadata = {"audio": {"codec": "aac"}}
        with tempfile.TemporaryDirectory() as track_directory:
            def create_track(_video_path, output_path, _ffmpeg):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(b"separated-audio")

            with (
                patch("app.api.videos._get_video_path", return_value=Path("clip.mp4")),
                patch("app.api.videos.read_video_metadata", return_value=metadata),
                patch("app.api.videos.shutil.which", return_value="ffmpeg"),
                patch.object(videos_api, "AUDIO_TRACKS_DIR", Path(track_directory)),
                patch(
                    "app.api.videos.separate_music_from_video",
                    side_effect=create_track,
                ),
            ):
                result = separate_video_music("a" * 32, self.user)

            self.assertEqual(result["status"], "separated_experimental")
            self.assertIn("efectos del juego", result["note"])
            self.assertTrue(
                (Path(track_directory) / f"{result['audio_track_id']}.wav").is_file()
            )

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
            audio_track_id="b" * 32,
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
                "app.api.videos._get_audio_track_path",
                return_value=Path("licensed-song.wav"),
            ),
            patch(
                "app.api.videos.estimate_audio_alignment",
                return_value={
                    "matched": True,
                    "offset_seconds": 67.0,
                    "confidence": 0.91,
                },
            ) as align,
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
        self.assertIn("#ARCRaiders", result["social_caption"])
        self.assertEqual(
            result["audio_alignment"],
            {
                "matched": True,
                "offset_seconds": 68.0,
                "confidence": 0.91,
                "video_offset_seconds": 67.0,
            },
        )
        render.assert_called_once()
        self.assertEqual(
            render.call_args.kwargs["audio_track_path"],
            Path("licensed-song.wav"),
        )
        self.assertEqual(render.call_args.kwargs["audio_offset_seconds"], 68.0)
        align.assert_called_once_with(
            Path("clip.mp4"),
            Path("licensed-song.wav"),
            "ffmpeg",
            0.0,
            20.0,
        )
        self.assertEqual(len(render.call_args.args[1]), 1)
        self.assertEqual(render.call_args.args[1][0]["end_seconds"], 14)
        thumbnail.assert_called_once()

    def test_dance_render_aligns_full_video_and_offsets_the_first_segment(self):
        video_id = "a" * 32
        workflow = VideoWorkflowRequest(
            workflow_id="tiktok_dance",
            audio_track_id="b" * 32,
            output_name="Mi baile final",
        )
        plan = {
            "video_id": video_id,
            "workflow_id": "tiktok_dance",
            "style_profile": "ELIAN_DANCE_STYLE_01",
            "editing_profile": {"id": "profile-1", "name": "Dance"},
            "target": {
                "width": 1080,
                "height": 1920,
                "layout": "portrait_face_tracking",
            },
            "cut_points": [],
            "face_tracking": {"mode": "face", "detected_frames": 4, "samples": 5},
            "segments": [
                {
                    "start_seconds": 3.0,
                    "end_seconds": 9.0,
                    "face_track": [],
                    "zoom": 1.0,
                    "max_zoom": 1.0,
                }
            ],
            "duration_seconds": 6.0,
            "warnings": [],
        }
        metadata = {
            "duration_seconds": 20.0,
            "audio": {"codec": "aac"},
            "video": {
                "width": 1920,
                "height": 1080,
                "rotation_degrees": 0,
                "color_transfer": "bt709",
            },
        }
        with (
            tempfile.TemporaryDirectory() as output_directory,
            patch("app.api.videos._get_video_path", return_value=Path("dance.mp4")),
            patch("app.api.videos.read_video_metadata", return_value=metadata),
            patch("app.api.videos.shutil.which", return_value="ffmpeg"),
            patch(
                "app.api.videos._build_video_edit_plan",
                return_value=plan,
            ),
            patch(
                "app.api.videos.PROCESSED_VIDEOS_DIR",
                Path(output_directory),
            ),
            patch(
                "app.api.videos._get_audio_track_path",
                return_value=Path("licensed-song.wav"),
            ),
            patch(
                "app.api.videos.estimate_audio_alignment",
                return_value={
                    "matched": True,
                    "offset_seconds": 67.0,
                    "confidence": 0.87,
                },
            ) as align,
            patch(
                "app.api.videos.render_video",
                return_value={
                    "filename": "dance.mp4",
                    "relative_path": "storage/processed_videos/dance.mp4",
                    "size_bytes": 2048,
                    "width": 1080,
                    "height": 1920,
                    "encoder": "libx264",
                    "fallback_reason": None,
                    "warnings": [],
                },
            ) as render,
        ):
            result = render_video_draft(video_id, workflow, self.user)
            manual_result = render_video_draft(
                video_id,
                VideoWorkflowRequest(
                    workflow_id="tiktok_dance",
                    audio_track_id="b" * 32,
                    audio_alignment_offset_seconds=67.0,
                    output_name="Mi baile final",
                ),
                self.user,
            )

        self.assertTrue(result["audio_alignment"]["matched"])
        self.assertEqual(result["audio_alignment"]["offset_seconds"], 70.0)
        self.assertEqual(
            result["audio_alignment"]["video_offset_seconds"],
            67.0,
        )
        align.assert_called_once_with(
            Path("dance.mp4"),
            Path("licensed-song.wav"),
            "ffmpeg",
            0.0,
            20.0,
        )
        self.assertEqual(render.call_args.kwargs["audio_offset_seconds"], 70.0)
        self.assertTrue(manual_result["audio_alignment"]["manually_selected"])
        self.assertEqual(
            manual_result["audio_alignment"]["video_offset_seconds"],
            67.0,
        )
        self.assertEqual(
            manual_result["audio_alignment"]["offset_seconds"],
            70.0,
        )
        self.assertIsNone(manual_result["audio_alignment"]["confidence"])
        self.assertEqual(render.call_count, 2)
        self.assertEqual(
            render.call_args_list[0].args[1].name,
            "Mi baile final.mp4",
        )
        self.assertEqual(
            render.call_args_list[1].args[1].name,
            "Mi baile final.mp4",
        )
        self.assertEqual(
            render.call_args_list[1].kwargs["audio_offset_seconds"],
            70.0,
        )

    def test_alignment_failure_keeps_the_local_song_at_its_start(self):
        with patch(
            "app.api.videos.estimate_audio_alignment",
            return_value={
                "matched": False,
                "offset_seconds": 0.0,
                "confidence": 0.2,
            },
        ) as estimate:
            result = videos_api._align_track_for_render(
                Path("video.mp4"),
                Path("song.wav"),
                "ffmpeg",
                120.0,
                67.0,
            )

        self.assertFalse(result["matched"])
        self.assertEqual(result["offset_seconds"], 0.0)
        self.assertIsNone(result["video_offset_seconds"])
        estimate.assert_called_once_with(
            Path("video.mp4"),
            Path("song.wav"),
            "ffmpeg",
            0.0,
            120.0,
        )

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
