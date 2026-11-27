import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app.editor.auto_editor import build_gameplay_edit_plan
from app.editor.rendering import (
    _filter_graph,
    _highlight_filter_graph,
    create_highlight_thumbnail,
)


class GameplayRenderingTests(unittest.TestCase):
    def setUp(self):
        self.music_analysis = {
            "duration_seconds": 6.0,
            "energy_per_second": [],
            "beat_times_seconds": [2.0, 4.0],
            "onset_times_seconds": [],
        }
        self.source_metadata = {
            "video": {
                "width": 1920,
                "height": 1080,
                "rotation_degrees": 0,
                "color_transfer": "bt709",
            }
        }

    def test_gameplay_plan_uses_tiktok_portrait_layout_without_pose_tracking(self):
        plan = build_gameplay_edit_plan(
            self.music_analysis,
            self.source_metadata,
        )

        self.assertEqual(plan["style_profile"], "ELIAN_ARC_RAIDERS_TIKTOK_01")
        self.assertEqual(plan["target"]["width"], 1080)
        self.assertEqual(plan["target"]["height"], 1920)
        self.assertEqual(
            plan["target"]["layout"],
            "portrait_blurred_background",
        )
        self.assertEqual(plan["face_tracking"]["mode"], "gameplay")
        self.assertEqual(plan["face_tracking"]["samples"], 0)

    def test_portrait_gameplay_keeps_full_frame_over_blurred_background(self):
        plan = build_gameplay_edit_plan(
            self.music_analysis,
            self.source_metadata,
        )
        graph = _filter_graph(plan, self.source_metadata)

        self.assertIn("boxblur=20:10", graph)
        self.assertIn("overlay=(W-w)/2:(H-h)/2", graph)
        self.assertIn(
            "force_original_aspect_ratio=decrease:force_divisible_by=2",
            graph,
        )
        self.assertNotIn("crop=w='min(iw,ih*9/16)", graph)

    def test_dance_filter_graph_applies_bass_zoom_and_beat_glitch(self):
        plan = {
            "duration_seconds": 2,
            "target": {"layout": "portrait_face_tracking"},
            "segments": [
                {
                    "start_seconds": 0,
                    "end_seconds": 2,
                    "face_track": [],
                    "zoom": 1.0,
                    "max_zoom": 1.2,
                    "bass_zoom_times": [1.0],
                }
            ],
            "effects": {
                "glitch": {
                    "enabled": True,
                    "times_seconds": [0.5],
                },
                "bass_zoom": {"enabled": True, "times_seconds": [1.0]},
            },
        }

        graph = _filter_graph(plan, self.source_metadata)

        self.assertIn("zoompan=z=", graph)
        self.assertIn("between(on,26,34)", graph)
        self.assertIn("rgbashift=rh=4:bh=-4", graph)
        self.assertIn("between(t,0.465,0.565)", graph)

    def test_dance_filter_graph_applies_intro_transitions_and_visual_styles(self):
        plan = {
            "duration_seconds": 2,
            "target": {"layout": "portrait_face_tracking"},
            "segments": [
                {
                    "start_seconds": 0,
                    "end_seconds": 2,
                    "face_track": [],
                    "zoom": 1.0,
                    "max_zoom": 1.0,
                }
            ],
            "effects": {
                "intro_fade": {"enabled": True},
                "intro_flash": {"enabled": True},
                "flash_transitions": {
                    "enabled": True,
                    "times_seconds": [1.0],
                },
                "beat_flash": {
                    "enabled": True,
                    "times_seconds": [0.5],
                },
                "cinematic_color": {"enabled": True},
                "film_grain": {"enabled": True},
                "glitch": {
                    "enabled": True,
                    "times_seconds": [1.0],
                },
            },
        }

        graph = _filter_graph(plan, self.source_metadata)

        self.assertIn("fade=t=in:st=0:d=0.35:color=black", graph)
        self.assertIn("color=white@0.7:t=fill", graph)
        self.assertIn("color=white@0.55:t=fill", graph)
        self.assertIn("color=white@0.35:t=fill", graph)
        self.assertIn("eq=contrast=1.08:saturation=1.12", graph)
        self.assertIn("noise=alls=4:allf=t+u", graph)
        self.assertIn("rgbashift=rh=4:bh=-4", graph)
        self.assertTrue(graph.endswith("[audioout]"))

    def test_dance_render_graph_uses_replacement_audio_input(self):
        plan = {
            "duration_seconds": 4,
            "target": {"layout": "portrait_face_tracking"},
            "segments": [
                {
                    "start_seconds": 0,
                    "end_seconds": 4,
                    "face_track": [],
                    "zoom": 1.0,
                    "max_zoom": 1.0,
                }
            ],
            "effects": {},
        }

        graph = _filter_graph(
            plan,
            self.source_metadata,
            replace_audio=True,
            audio_offset_seconds=1.25,
        )

        self.assertIn(
            "[1:a:0]atrim=start=1.25,asetpts=PTS-STARTPTS,aresample=44100",
            graph,
        )
        self.assertIn("apad,atrim=duration=4", graph)
        self.assertNotIn("[0:a:0]", graph)

    def test_replacement_audio_can_be_delayed_when_it_starts_after_the_video(self):
        graph = _filter_graph(
            {
                "duration_seconds": 4,
                "segments": [{"start_seconds": 0, "end_seconds": 4}],
                "effects": {},
            },
            self.source_metadata,
            replace_audio=True,
            audio_offset_seconds=-0.75,
        )

        self.assertIn(
            "[1:a:0]asetpts=PTS-STARTPTS,adelay=750|750,aresample=44100",
            graph,
        )

    def test_multi_source_highlight_graph_concatenates_selected_segments(self):
        sources = [
            {
                "video_id": "first",
                "metadata": {
                    "video": {"color_transfer": "bt709"},
                    "audio": {"codec": "aac"},
                },
            },
            {
                "video_id": "second",
                "metadata": {
                    "video": {"color_transfer": "bt709"},
                    "audio": {"codec": "aac"},
                },
            },
        ]
        segments = [
            {
                "video_id": "first",
                "start_seconds": 1.0,
                "end_seconds": 8.0,
            },
            {
                "video_id": "second",
                "start_seconds": 3.0,
                "end_seconds": 11.0,
            },
        ]

        graph = _highlight_filter_graph(sources, segments, 1920, 1080)

        self.assertIn("scale=1920:1080", graph)
        self.assertIn("setpts=PTS-STARTPTS,fps=30,split=2", graph)
        self.assertIn("boxblur=10:5", graph)
        self.assertIn("concat=n=2:v=1:a=1", graph)
        self.assertIn("[0:a:0]anull[gameaudio0_0]", graph)
        self.assertIn("[1:a:0]anull[gameaudio1_1]", graph)

    def test_highlight_graph_can_replace_all_source_audio_with_music(self):
        sources = [
            {
                "video_id": "first",
                "metadata": {
                    "video": {"color_transfer": "bt709"},
                    "audio": {"codec": "aac"},
                },
            },
            {
                "video_id": "second",
                "metadata": {
                    "video": {"color_transfer": "bt709"},
                    "audio": {"codec": "aac"},
                },
            },
        ]
        segments = [
            {"video_id": "first", "start_seconds": 1.0, "end_seconds": 4.0},
            {"video_id": "second", "start_seconds": 2.0, "end_seconds": 6.0},
        ]

        graph = _highlight_filter_graph(
            sources,
            segments,
            1080,
            1920,
            replace_audio=True,
            audio_offset_seconds=1.5,
        )

        self.assertIn(
            "[2:a:0]atrim=start=1.5,asetpts=PTS-STARTPTS,aresample=44100",
            graph,
        )
        self.assertIn("concat=n=2:v=1:a=0", graph)
        self.assertNotIn("[0:a:0]", graph)
        self.assertNotIn("[1:a:0]", graph)

    def test_highlight_thumbnail_saves_stylized_cover_at_target_dimensions(self):
        frame = np.full((360, 640, 3), (55, 45, 35), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)

        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "cover.jpg"
            with patch("app.editor.rendering.cv2.VideoCapture", return_value=capture):
                create_highlight_thumbnail(
                    Path("gameplay.mp4"),
                    output_path,
                    5,
                    "Combate final",
                    320,
                    180,
                )

            cover = cv2.imread(str(output_path))

        self.assertIsNotNone(cover)
        self.assertEqual(cover.shape[:2], (180, 320))
        self.assertGreater(len(np.unique(cover.reshape(-1, 3), axis=0)), 20)
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
