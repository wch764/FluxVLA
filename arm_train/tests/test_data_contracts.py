import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class AnnotationTests(unittest.TestCase):
    def test_load_annotations_keeps_latest_labeled_sample_and_maps_labels(self):
        from arm_train.data.annotations import load_annotations

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            rows = [
                {
                    "sample_id": "s0",
                    "episode_index": 0,
                    "window_frame_indices": [1, 2, 3, 4, 5],
                    "interval_labels": [-1, 0, 1, 0],
                    "success_label": None,
                    "status": "labeled",
                },
                {
                    "sample_id": "s0",
                    "episode_index": 0,
                    "window_frame_indices": [10, 20, 30, 40, 50],
                    "interval_labels": [1, 1, 0, -1],
                    "success_label": 1,
                    "status": "labeled",
                },
                {
                    "sample_id": "skip-me",
                    "episode_index": 0,
                    "window_frame_indices": [1, 2, 3, 4, 5],
                    "interval_labels": [0, 0, 0, 0],
                    "success_label": 0,
                    "status": "skipped",
                },
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            samples = load_annotations(path)

        self.assertEqual([sample.sample_id for sample in samples], ["s0"])
        self.assertEqual(samples[0].frame_indices, [10, 20, 30, 40, 50])
        self.assertEqual(samples[0].interval_targets, [2, 2, 1, 0])
        self.assertEqual(samples[0].success_label, 1.0)
        self.assertTrue(samples[0].success_mask)

    def test_load_annotations_preserves_null_success_mask(self):
        from arm_train.data.annotations import load_annotations

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            row = {
                "sample_id": "s0",
                "episode_index": 0,
                "window_frame_indices": [1, 2, 3, 4, 5],
                "interval_labels": [0, 0, 0, 0],
                "success_label": None,
                "status": "labeled",
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            sample = load_annotations(path)[0]

        self.assertEqual(sample.success_label, 0.0)
        self.assertFalse(sample.success_mask)

    def test_load_annotations_rejects_bad_window_length(self):
        from arm_train.data.annotations import AnnotationError, load_annotations

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            row = {
                "sample_id": "s0",
                "episode_index": 0,
                "window_frame_indices": [1, 2, 3, 4],
                "interval_labels": [0, 0, 0, 0],
                "success_label": 0,
                "status": "labeled",
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(AnnotationError, "window length 5"):
                load_annotations(path)


class ManifestTests(unittest.TestCase):
    def test_manifest_entry_reads_and_writes_v1_schema(self):
        from arm_train.data.manifest import ManifestEntry

        entry = ManifestEntry.from_json(
            {
                "schema_version": "arm_video_manifest_v1",
                "dataset_id": "g1_sonic_v1",
                "episode_index": 7,
                "episode_id": "episode_000007",
                "task": "clean the desk",
                "fps": 50.0,
                "num_video_frames": 321,
                "video_paths": {
                    "head": "videos/chunk-000/ego/episode_000007.mp4",
                    "chest": "videos/chunk-000/chest/episode_000007.mp4",
                },
            }
        )

        self.assertEqual(entry.episode_index, 7)
        self.assertEqual(entry.length, 321)
        self.assertEqual(entry.videos["head"], "videos/chunk-000/ego/episode_000007.mp4")
        self.assertEqual(entry.task, "clean the desk")
        serialized = entry.to_json()
        self.assertEqual(serialized["schema_version"], "arm_video_manifest_v1")
        self.assertEqual(serialized["dataset_id"], "g1_sonic_v1")
        self.assertEqual(serialized["episode_id"], "episode_000007")
        self.assertEqual(serialized["num_video_frames"], 321)
        self.assertEqual(serialized["video_paths"], entry.videos)

    def test_build_manifest_entries_requires_configured_camera_keys(self):
        from arm_train.data.manifest import ManifestError, build_manifest_entries

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "videos" / "chunk-000" / "cam.head").mkdir(parents=True)
            (root / "videos" / "chunk-000" / "cam.head" / "episode_000000.mp4").write_bytes(b"")
            (root / "meta").mkdir()
            (root / "meta" / "info.json").write_text(
                json.dumps({"fps": 50}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ManifestError, "cam.missing"):
                build_manifest_entries(
                    root,
                    {"head": "cam.head", "wrist": "cam.missing"},
                )

    def test_build_manifest_entries_uses_relative_video_paths_and_episode_metadata(self):
        from arm_train.data.manifest import build_manifest_entries

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key in ("cam.head", "cam.wrist"):
                path = root / "videos" / "chunk-000" / key
                path.mkdir(parents=True)
                (path / "episode_000000.mp4").write_bytes(b"")
            (root / "meta").mkdir()
            (root / "meta" / "info.json").write_text(
                json.dumps({"fps": 50}),
                encoding="utf-8",
            )
            (root / "meta" / "episodes.jsonl").write_text(
                json.dumps(
                    {
                        "episode_index": 0,
                        "length": 123,
                        "tasks": ["clean the desk"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            entries = build_manifest_entries(
                root,
                {"head": "cam.head", "wrist": "cam.wrist"},
                task_default="clean the desk",
            )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].episode_index, 0)
        self.assertEqual(entries[0].fps, 50)
        self.assertEqual(entries[0].length, 123)
        self.assertEqual(entries[0].task, "clean the desk")
        self.assertEqual(
            entries[0].videos["head"],
            "videos/chunk-000/cam.head/episode_000000.mp4",
        )
        self.assertEqual(entries[0].to_json()["task"], "clean the desk")


class LossTests(unittest.TestCase):
    def test_reward_loss_applies_interval_and_success_weights(self):
        import torch

        from arm_train.train.losses import compute_reward_loss

        interval_logits = torch.tensor(
            [[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]]]
        )
        interval_targets = torch.tensor([[0, 1, 2, 1]])
        success_logits = torch.tensor([0.25])
        success_targets = torch.tensor([1.0])
        success_mask = torch.tensor([True])

        weighted = compute_reward_loss(
            interval_logits,
            success_logits,
            interval_targets,
            success_targets,
            success_mask,
            interval_weight=0.25,
            success_weight=0.5,
        )

        expected = weighted.interval * 0.25 + weighted.success * 0.5
        self.assertTrue(torch.allclose(weighted.total, expected))

    def test_focal_alpha_above_one_keeps_success_loss_non_negative(self):
        import torch

        from arm_train.train.losses import masked_focal_bce_with_logits

        logits = torch.tensor([-1.0, -2.0])
        targets = torch.tensor([0.0, 0.0])
        mask = torch.tensor([True, True])

        loss = masked_focal_bce_with_logits(
            logits,
            targets,
            mask,
            alpha=2.0,
            gamma=2.0,
        )

        self.assertGreaterEqual(float(loss), 0.0)


class SplitTests(unittest.TestCase):
    def _sample(self, sample_id, episode_index):
        return SimpleNamespace(sample_id=sample_id, episode_index=episode_index)

    def test_debug_overfit_uses_all_samples_for_train_and_no_val(self):
        from arm_train.data.splits import split_samples

        split = split_samples(
            [self._sample("a", 0), self._sample("b", 0)],
            val_fraction=0.5,
            seed=123,
            debug_overfit=True,
        )

        self.assertEqual([sample.sample_id for sample in split.train], ["a", "b"])
        self.assertEqual(split.val, [])
        self.assertEqual(split.policy, "debug_overfit")

    def test_one_annotated_episode_uses_sample_level_split(self):
        from arm_train.data.splits import split_samples

        split = split_samples(
            [self._sample(str(i), 0) for i in range(10)],
            val_fraction=0.2,
            seed=1,
            debug_overfit=False,
        )

        self.assertEqual(split.policy, "sample")
        self.assertEqual(len(split.train), 8)
        self.assertEqual(len(split.val), 2)

    def test_multiple_annotated_episodes_use_episode_level_split(self):
        from arm_train.data.splits import split_samples

        split = split_samples(
            [self._sample("a", 0), self._sample("b", 1), self._sample("c", 1)],
            val_fraction=0.5,
            seed=1,
            debug_overfit=False,
        )

        self.assertEqual(split.policy, "episode")
        self.assertGreaterEqual(len(split.val), 1)
        self.assertTrue({sample.episode_index for sample in split.val} <= {0, 1})


if __name__ == "__main__":
    unittest.main()
