import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.analyzers.gameplay_highlight_analyzer import (
    _candidate_frame_events,
    _event_moment,
    _red_flare_score,
    analyze_gameplay_highlights,
)
from app.analyzers.music_analyzer import detect_possible_laughter


class GameplayHighlightAnalyzerTests(unittest.TestCase):
    def test_red_flare_score_responds_to_a_bright_red_region(self):
        red_frame = np.zeros((180, 320, 3), dtype=np.uint8)
        red_frame[50:110, 120:200] = (0, 0, 255)
        blue_frame = np.zeros((180, 320, 3), dtype=np.uint8)
        blue_frame[50:110, 120:200] = (255, 0, 0)

        self.assertGreater(_red_flare_score(red_frame), 0.6)
        self.assertEqual(_red_flare_score(blue_frame), 0)

    def test_frame_candidates_separate_action_spikes_and_red_flare(self):
        frames = [
            {
                "time_seconds": index * 0.5,
                "motion": 0.02 if index != 8 else 0.8,
                "red_flare": 0.8 if index in (12, 13) else 0,
            }
            for index in range(20)
        ]

        action, flares = _candidate_frame_events(frames)

        self.assertEqual([event["time_seconds"] for event in action], [4.0])
        self.assertEqual([event["time_seconds"] for event in flares], [6.0])

    def test_event_window_stays_inside_video_bounds(self):
        moment = _event_moment(
            "video-id",
            "arc.mp4",
            20,
            "action",
            1.0,
            0.7,
        )

        self.assertEqual(moment["start_seconds"], 0)
        self.assertEqual(moment["end_seconds"], 7.0)

    def test_action_window_keeps_twenty_seconds_after_the_detected_moment(self):
        moment = _event_moment(
            "video-id",
            "arc.mp4",
            100,
            "action",
            40,
            0.8,
            pre_roll_seconds=4,
            post_roll_seconds=20,
        )

        self.assertEqual(moment["start_seconds"], 36)
        self.assertEqual(moment["end_seconds"], 60)
        self.assertEqual(
            moment["end_seconds"] - moment["event_time_seconds"],
            20,
        )

    def test_audio_burst_detector_flags_repeated_voice_like_pulses(self):
        sample_rate = 22050
        samples = np.zeros(sample_rate * 3, dtype=np.float32)
        tone = np.sin(
            2 * np.pi * 500 * np.arange(sample_rate // 10) / sample_rate
        ).astype(np.float32)
        for start_seconds in (0.5, 0.8, 1.1, 1.4):
            start = int(start_seconds * sample_rate)
            samples[start : start + tone.size] = tone * 0.5

        candidates = detect_possible_laughter(samples, sample_rate)

        self.assertTrue(candidates)
        self.assertGreaterEqual(candidates[0]["confidence"], 0.38)

    def test_analysis_returns_reviewable_action_laughter_and_flare_candidates(self):
        frames = [
            {"time_seconds": 2.0, "motion": 0.02, "red_flare": 0.8},
            {"time_seconds": 2.5, "motion": 0.02, "red_flare": 0.8},
            {"time_seconds": 5.0, "motion": 0.9, "red_flare": 0},
            {"time_seconds": 5.5, "motion": 0.02, "red_flare": 0},
            {"time_seconds": 8.0, "motion": 0.02, "red_flare": 0},
        ]
        with (
            patch(
                "app.analyzers.gameplay_highlight_analyzer._gameplay_frame_events",
                return_value=frames,
            ),
            patch(
                "app.analyzers.gameplay_highlight_analyzer.analyze_music",
                return_value={
                    "possible_laughter": [
                        {
                            "start_seconds": 30,
                            "end_seconds": 31,
                            "confidence": 0.6,
                        }
                    ]
                },
            ),
        ):
            result = analyze_gameplay_highlights(
                Path("arc.mp4"),
                "video-id",
                "arc.mp4",
                301,
                "ffmpeg",
                Path("temporary"),
            )

        self.assertEqual(
            {moment["event_type"] for moment in result["moments"]},
            {"action", "enemy_down", "possible_laughter"},
        )
        self.assertEqual(result["duration_seconds"], 301)
        laughter = next(
            moment
            for moment in result["moments"]
            if moment["event_type"] == "possible_laughter"
        )
        self.assertEqual(laughter["start_seconds"], 15)
        self.assertEqual(laughter["end_seconds"], 35)
        self.assertEqual(laughter["event_time_seconds"], 30.5)
        self.assertTrue(
            all(
                moment["end_seconds"] <= 301
                for moment in result["moments"]
            )
        )


if __name__ == "__main__":
    unittest.main()
