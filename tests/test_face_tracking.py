import unittest

import numpy as np

from app.analyzers.music_analyzer import _bass_energy
from app.editor.auto_editor import (
    _bass_impact_times,
    _face_track,
    build_edit_plan,
)


class FaceTrackSmoothingTests(unittest.TestCase):
    def test_bass_energy_tracks_low_frequencies_not_constant_treble(self):
        sample_rate = 22050
        times = np.arange(sample_rate * 2) / sample_rate
        bass_envelope = np.where(
            (times >= 0.6) & (times < 1.0),
            0.8,
            0.1,
        )
        samples = (
            bass_envelope * np.sin(2 * np.pi * 60 * times)
            + 0.8 * np.sin(2 * np.pi * 2000 * times)
        )

        energy = _bass_energy(samples.astype(np.float32), sample_rate)
        quiet = [
            item["rms"]
            for item in energy
            if 0.2 <= item["time_seconds"] <= 0.5
        ]
        bass_hit = [
            item["rms"]
            for item in energy
            if 0.7 <= item["time_seconds"] <= 0.9
        ]

        self.assertGreater(max(bass_hit), 3 * max(quiet))

    def test_bass_impacts_select_distinct_local_energy_peaks(self):
        samples = [
            {"time_seconds": index / 10, "rms": value}
            for index, value in enumerate(
                [0.1, 0.2, 0.7, 0.2, 0.1, 0.8, 0.3, 0.1, 0.2, 0.9, 0.1]
            )
        ]

        self.assertEqual(_bass_impact_times(samples), [0.5, 0.9])

    def test_smoothing_reduces_a_single_frame_face_jump(self):
        frames = []
        face_positions = [0.48, 0.5, 0.9, 0.52, 0.5]
        for index, face_x in enumerate(face_positions):
            frames.append(
                {
                    "time_seconds": index * 0.1,
                    "detected": True,
                    "center_x": 0.5,
                    "center_y": 0.5,
                    "face_center": {"x": face_x, "y": 0.5},
                    "bounding_box": {
                        "x": 0.3,
                        "y": 0.1,
                        "width": 0.4,
                        "height": 0.7,
                    },
                }
            )

        track = _face_track(0.0, 0.4, frames, 0.8, 0.9)

        self.assertLess(track[2]["x"], 0.55)
        self.assertAlmostEqual(track[2]["time_seconds"], 0.2)

    def test_smoothing_keeps_the_body_inside_the_crop_when_possible(self):
        frames = [
            {
                "time_seconds": 0.0,
                "detected": True,
                "center_x": 0.5,
                "center_y": 0.5,
                "face_center": {"x": 0.95, "y": 0.05},
                "bounding_box": {
                    "x": 0.4,
                    "y": 0.1,
                    "width": 0.2,
                    "height": 0.7,
                },
            }
        ]

        track = _face_track(0.0, 0.0, frames, 0.4, 0.8)

        self.assertAlmostEqual(track[0]["x"], 0.6)
        self.assertAlmostEqual(track[0]["y"], 0.4)

    def test_selected_profile_controls_face_tracking(self):
        pose_analysis = {
            "frames": [
                {
                    "time_seconds": 0.0,
                    "detected": True,
                    "center_x": 0.45,
                    "center_y": 0.5,
                    "face_center": {"x": 0.9, "y": 0.3},
                    "bounding_box": {
                        "x": 0.4,
                        "y": 0.2,
                        "width": 0.1,
                        "height": 0.5,
                    },
                }
            ]
        }
        music_analysis = {
            "duration_seconds": 2.0,
            "energy_per_second": [],
            "beat_times_seconds": [],
            "onset_times_seconds": [],
        }
        source_metadata = {"video": {"width": 640, "height": 360}}

        plan = build_edit_plan(
            pose_analysis,
            music_analysis,
            source_metadata,
            {"face_tracking": False},
        )

        self.assertFalse(plan["face_tracking"]["enabled"])
        self.assertEqual(plan["face_tracking"]["mode"], "body_center")
        self.assertAlmostEqual(plan["segments"][0]["face_track"][0]["x"], 0.45)

    def test_selected_effect_tags_configure_tracking_glitch_and_bass_zoom(self):
        plan = build_edit_plan(
            {"frames": []},
            {
                "duration_seconds": 4.0,
                "energy_per_second": [],
                "beat_times_seconds": [0.5, 1.0, 1.5, 2.0],
                "onset_times_seconds": [],
                "bass_energy_samples": [
                    {"time_seconds": 0.0, "rms": 0.1},
                    {"time_seconds": 0.1, "rms": 0.2},
                    {"time_seconds": 0.2, "rms": 0.9},
                    {"time_seconds": 0.3, "rms": 0.1},
                    {"time_seconds": 0.4, "rms": 0.1},
                ],
            },
            {"video": {"width": 1920, "height": 1080}},
            {"face_tracking": False},
            editing_tags={"glitch", "bass_zoom"},
        )

        self.assertFalse(plan["face_tracking"]["enabled"])
        self.assertEqual(
            plan["effects"]["glitch"]["times_seconds"],
            [0.5, 1.5],
        )
        self.assertEqual(plan["effects"]["bass_zoom"]["times_seconds"], [0.2])
        self.assertTrue(
            any(segment["bass_zoom_times"] for segment in plan["segments"])
        )

    def test_selected_intro_transition_and_visual_tags_configure_effects(self):
        plan = build_edit_plan(
            {"frames": []},
            {
                "duration_seconds": 4.0,
                "energy_per_second": [],
                "beat_times_seconds": [0.5, 1.0, 1.5, 2.0],
                "onset_times_seconds": [],
            },
            {"video": {"width": 1920, "height": 1080}},
            {"face_tracking": False},
            editing_tags={
                "intro_flash",
                "intro_fade",
                "flash_transitions",
                "beat_flash",
                "cinematic_color",
                "film_grain",
            },
        )

        effects = plan["effects"]
        self.assertTrue(effects["intro_flash"]["enabled"])
        self.assertTrue(effects["intro_fade"]["enabled"])
        self.assertTrue(effects["flash_transitions"]["enabled"])
        self.assertTrue(effects["beat_flash"]["enabled"])
        self.assertTrue(effects["cinematic_color"]["enabled"])
        self.assertTrue(effects["film_grain"]["enabled"])
        self.assertEqual(effects["beat_flash"]["times_seconds"], [0.5])
        self.assertEqual(
            effects["flash_transitions"]["times_seconds"],
            [segment["end_seconds"] for segment in plan["segments"][:-1]],
        )


if __name__ == "__main__":
    unittest.main()
