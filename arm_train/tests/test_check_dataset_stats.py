import unittest
from types import SimpleNamespace


class CheckDatasetStatsTests(unittest.TestCase):
    def test_success_distribution_keys_are_strings(self):
        from arm_train.scripts.check_dataset import _success_distribution_key

        self.assertEqual(
            _success_distribution_key(SimpleNamespace(success_mask=False, success_label=0.0)),
            "null",
        )
        self.assertEqual(
            _success_distribution_key(SimpleNamespace(success_mask=True, success_label=0.0)),
            "0",
        )
        self.assertEqual(
            _success_distribution_key(SimpleNamespace(success_mask=True, success_label=1.0)),
            "1",
        )


if __name__ == "__main__":
    unittest.main()
