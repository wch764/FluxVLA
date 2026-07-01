import math
import unittest


class ProgressReconstructionTests(unittest.TestCase):
    def test_make_window_frame_indices_uses_one_second_gaps_and_clamps_start(self):
        from arm_train.train.progress import make_window_frame_indices

        self.assertEqual(
            make_window_frame_indices(frame_index=120, fps=50.0, gap_seconds=1.0),
            [0, 0, 20, 70, 120],
        )

    def test_reconstruct_dense_progress_anchors_first_success(self):
        from arm_train.train.progress import reconstruct_dense_progress

        dense, summary = reconstruct_dense_progress(
            [
                {"frame_index": 0, "last_interval_delta": 0, "success_prob": 0.1},
                {"frame_index": 10, "last_interval_delta": 1, "success_prob": 0.2},
                {"frame_index": 20, "last_interval_delta": 1, "success_prob": 0.9},
            ],
            episode_length=25,
            success_threshold=0.5,
        )

        self.assertEqual(len(dense), 25)
        self.assertTrue(all(math.isfinite(value) for value in dense))
        self.assertGreaterEqual(min(dense), 0.0)
        self.assertLessEqual(max(dense), 1.0)
        self.assertEqual(summary["first_done_frame_index"], 20)
        self.assertTrue(summary["has_success_anchor"])
        self.assertAlmostEqual(dense[20], 1.0)

    def test_reconstruct_dense_progress_handles_constant_no_anchor(self):
        from arm_train.train.progress import reconstruct_dense_progress

        dense, summary = reconstruct_dense_progress(
            [
                {"frame_index": 0, "last_interval_delta": 0, "success_prob": 0.1},
                {"frame_index": 5, "last_interval_delta": 0, "success_prob": 0.2},
            ],
            episode_length=8,
            success_threshold=0.5,
        )

        self.assertEqual(dense, [0.0] * 8)
        self.assertFalse(summary["has_success_anchor"])
        self.assertTrue(summary["constant_progress_warning"])


if __name__ == "__main__":
    unittest.main()
