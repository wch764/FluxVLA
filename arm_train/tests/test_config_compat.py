import unittest


class ConfigCompatTests(unittest.TestCase):
    def test_normalize_config_accepts_g1_schema_and_model_aliases(self):
        from arm_train.utils.config import normalize_config

        config = {
            "dataset": {
                "dataset_root": "/train_data/cleandesk",
                "annotation_path": "/train_data/cleandesk/labels.jsonl",
                "episode_manifest_path": "/train_data/cleandesk/arm_video_manifest.jsonl",
                "camera_names": ["head", "chest", "left_wrist", "right_wrist"],
                "image_size": 224,
                "task_default": "clean the desk",
                "include_uncertain": False,
            },
            "debug": {
                "overfit_single_episode": True,
                "allow_empty_val": True,
                "min_samples_warning_threshold": 50,
            },
            "model": {
                "clip_model_path": "./checkpoints/clip-vit-base-patch32",
                "temporal_layers": 4,
                "temporal_heads": 8,
            },
            "train": {
                "lr": 5.0e-5,
                "lambda_interval": 0.7,
                "lambda_success": 0.3,
                "save_every_steps": 20,
                "max_steps": 20,
            },
            "work_dir": "./arm_train/work_dirs/g1_video_only_debug",
        }

        normalized = normalize_config(config)

        self.assertEqual(normalized["data"]["root"], "/train_data/cleandesk")
        self.assertEqual(
            normalized["data"]["manifest_path"],
            "/train_data/cleandesk/arm_video_manifest.jsonl",
        )
        self.assertEqual(
            normalized["data"]["logical_cameras"],
            ["head", "chest", "left_wrist", "right_wrist"],
        )
        self.assertEqual(normalized["data"]["default_task"], "clean the desk")
        self.assertTrue(normalized["train"]["debug_overfit"])
        self.assertTrue(normalized["train"]["allow_empty_val"])
        self.assertEqual(normalized["train"]["learning_rate"], 5.0e-5)
        self.assertEqual(normalized["train"]["interval_weight"], 0.7)
        self.assertEqual(normalized["train"]["success_weight"], 0.3)
        self.assertEqual(normalized["train"]["save_interval"], 20)
        self.assertEqual(
            normalized["train"]["work_dir"],
            "./arm_train/work_dirs/g1_video_only_debug",
        )
        self.assertEqual(normalized["model"]["transformer_layers"], 4)
        self.assertEqual(normalized["model"]["transformer_heads"], 8)

    def test_small_data_warning_text_matches_contract(self):
        from arm_train.data.splits import SMALL_DATA_WARNING

        self.assertEqual(
            SMALL_DATA_WARNING,
            "This dataset is for smoke/overfit only, not for real ARM training.",
        )

    def test_apply_dataset_root_override_unsets_stale_absolute_annotation_path(self):
        from arm_train.utils.config import apply_dataset_root_override

        config = {
            "data": {
                "root": "/train_data/cleandesk",
                "annotation_path": "/train_data/cleandesk/arm_reward/exports/arm_interval_labels.labeled.jsonl",
            }
        }

        apply_dataset_root_override(config, "train_data/cleandesk", annotation_path=None)

        self.assertEqual(config["data"]["root"], "train_data/cleandesk")
        self.assertIsNone(config["data"]["annotation_path"])


if __name__ == "__main__":
    unittest.main()
