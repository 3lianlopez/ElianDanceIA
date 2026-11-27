import unittest

from app.editor.auto_editor import _face_track, build_edit_plan


class FaceTrackSmoothingTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
