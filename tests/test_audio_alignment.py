import unittest
from unittest.mock import patch

import numpy as np

from app.audio_alignment import (
    HOP_LENGTH,
    SAMPLE_RATE,
    _match_sound_peaks,
    _rank_alignment_candidates,
)


class AudioAlignmentTests(unittest.TestCase):
    def test_alignment_finds_video_audio_inside_a_longer_song(self):
        rng = np.random.default_rng(42)
        song = rng.random(600)
        video = song[130:430]

        result = _match_sound_peaks(video, song)

        self.assertTrue(result["matched"])
        self.assertAlmostEqual(
            result["offset_seconds"],
            130 * HOP_LENGTH / SAMPLE_RATE,
            places=3,
        )
        self.assertGreater(result["confidence"], 0.9)

    def test_alignment_finds_song_start_after_video_audio_begins(self):
        rng = np.random.default_rng(84)
        video = rng.random(600)
        song = video[170:470]

        result = _match_sound_peaks(video, song)

        self.assertTrue(result["matched"])
        self.assertAlmostEqual(
            result["offset_seconds"],
            -170 * HOP_LENGTH / SAMPLE_RATE,
            places=3,
        )
        self.assertGreater(result["confidence"], 0.9)

    def test_alignment_matches_music_peaks_despite_extra_video_sounds(self):
        rng = np.random.default_rng(5150)
        song = rng.random(1400) * 0.002
        position = 8
        while position < 1300:
            song[position] += float(rng.uniform(0.8, 1.4))
            position += int(rng.integers(8, 20))
        start = 280
        video = song[start : start + 600].copy()
        for index in rng.choice(video.size, size=22, replace=False):
            video[index] += float(rng.uniform(0.45, 1.1))

        result = _match_sound_peaks(video, song)

        self.assertTrue(result["matched"])
        self.assertAlmostEqual(
            result["offset_seconds"],
            start * HOP_LENGTH / SAMPLE_RATE,
            places=2,
        )

    def test_unrelated_audio_does_not_claim_a_confident_match(self):
        video = np.random.default_rng(1).random(400)
        song = np.random.default_rng(2).random(900)

        result = _match_sound_peaks(video, song)

        self.assertFalse(result["matched"])
        self.assertEqual(result["offset_seconds"], 0.0)

    def test_content_similarity_can_rank_a_vocal_section_over_repeated_peaks(self):
        scores = np.full(220, 0.1)
        scores[10] = 0.91
        scores[160] = 0.9
        mfcc = np.zeros((20, 220))
        with (
            patch(
                "app.audio_alignment._peak_alignment_scores",
                return_value=(True, scores),
            ),
            patch(
                "app.audio_alignment._content_similarity",
                side_effect=lambda _, __, index, ___: (
                    0.95 if index == 160 else 0.2
                ),
            ),
        ):
            candidates = _rank_alignment_candidates(
                np.zeros(220),
                np.zeros(220),
                mfcc,
                mfcc,
            )

        self.assertEqual(len(candidates), 2)
        self.assertAlmostEqual(
            candidates[0]["video_offset_seconds"],
            160 * HOP_LENGTH / SAMPLE_RATE,
            places=3,
        )
        self.assertGreater(
            candidates[0]["content_similarity"],
            candidates[1]["content_similarity"],
        )

    def test_first_occurrence_wins_when_candidate_scores_are_ambiguous(self):
        scores = np.full(220, 0.1)
        scores[10] = 0.89
        scores[160] = 0.9
        mfcc = np.zeros((20, 220))
        with (
            patch(
                "app.audio_alignment._peak_alignment_scores",
                return_value=(True, scores),
            ),
            patch(
                "app.audio_alignment._content_similarity",
                return_value=0.8,
            ),
        ):
            candidates = _rank_alignment_candidates(
                np.zeros(220),
                np.zeros(220),
                mfcc,
                mfcc,
            )

        self.assertLess(
            candidates[0]["video_offset_seconds"],
            candidates[1]["video_offset_seconds"],
        )

    def test_returns_up_to_fifteen_candidates_one_second_apart(self):
        scores = np.full(850, 0.1)
        candidate_indexes = list(range(50, 800, 50))
        scores[candidate_indexes] = 0.8
        mfcc = np.zeros((20, 850))
        with (
            patch(
                "app.audio_alignment._peak_alignment_scores",
                return_value=(True, scores),
            ),
            patch(
                "app.audio_alignment._content_similarity",
                return_value=0.8,
            ),
        ):
            candidates = _rank_alignment_candidates(
                np.zeros(850),
                np.zeros(850),
                mfcc,
                mfcc,
            )

        self.assertEqual(len(candidates), 15)
        offsets = sorted(
            candidate["video_offset_seconds"] for candidate in candidates
        )
        self.assertAlmostEqual(
            offsets[1] - offsets[0],
            50 * HOP_LENGTH / SAMPLE_RATE,
            places=3,
        )

    def test_spectral_match_can_keep_a_peak_outside_the_top_fifteen(self):
        scores = np.full(1700, 0.1)
        candidate_indexes = list(range(100, 1700, 100))
        scores[candidate_indexes[:-1]] = 0.9
        scores[candidate_indexes[-1]] = 0.86
        mfcc = np.zeros((20, 1700))
        with (
            patch(
                "app.audio_alignment._peak_alignment_scores",
                return_value=(True, scores),
            ),
            patch(
                "app.audio_alignment._content_similarity",
                side_effect=lambda _, __, index, ___: (
                    0.99 if index == candidate_indexes[-1] else 0.4
                ),
            ),
        ):
            candidates = _rank_alignment_candidates(
                np.zeros(1700),
                np.zeros(1700),
                mfcc,
                mfcc,
            )

        self.assertEqual(len(candidates), 15)
        self.assertAlmostEqual(
            candidates[0]["video_offset_seconds"],
            candidate_indexes[-1] * HOP_LENGTH / SAMPLE_RATE,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
