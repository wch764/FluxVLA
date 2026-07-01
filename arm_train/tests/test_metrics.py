import unittest


class MetricsTests(unittest.TestCase):
    def test_interval_confusion_and_per_class_accuracy(self):
        from arm_train.train.metrics import (
            interval_confusion_matrix,
            per_class_accuracy,
        )

        matrix = interval_confusion_matrix(
            predictions=[[0, 1, 2], [2, 2, 1]],
            targets=[[0, 2, 2], [1, 2, 1]],
            num_classes=3,
        )
        self.assertEqual(matrix, [[1, 0, 0], [0, 1, 1], [0, 1, 2]])
        self.assertEqual(per_class_accuracy(matrix), {"0": 1.0, "1": 0.5, "2": 2 / 3})

    def test_success_confusion_ignores_masked_labels(self):
        from arm_train.train.metrics import success_confusion_matrix

        matrix = success_confusion_matrix(
            logits=[-1.0, 2.0, 3.0, -4.0],
            targets=[0.0, 1.0, 0.0, 1.0],
            masks=[True, True, False, False],
        )

        self.assertEqual(matrix, {"tn": 1, "fp": 0, "fn": 0, "tp": 1})


if __name__ == "__main__":
    unittest.main()
