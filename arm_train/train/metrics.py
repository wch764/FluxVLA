from __future__ import annotations

from typing import Iterable, Sequence


def interval_confusion_matrix(
    predictions: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    *,
    num_classes: int = 3,
) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for pred_row, target_row in zip(predictions, targets):
        for pred, target in zip(pred_row, target_row):
            target_index = int(target)
            pred_index = int(pred)
            if 0 <= target_index < num_classes and 0 <= pred_index < num_classes:
                matrix[target_index][pred_index] += 1
    return matrix


def per_class_accuracy(matrix: Sequence[Sequence[int]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for class_index, row in enumerate(matrix):
        total = sum(int(value) for value in row)
        result[str(class_index)] = None if total == 0 else int(row[class_index]) / total
    return result


def success_confusion_matrix(
    logits: Iterable[float],
    targets: Iterable[float],
    masks: Iterable[bool],
    *,
    threshold: float = 0.0,
) -> dict[str, int]:
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for logit, target, mask in zip(logits, targets, masks):
        if not mask:
            continue
        pred = 1 if float(logit) >= threshold else 0
        truth = 1 if float(target) >= 0.5 else 0
        if pred == 1 and truth == 1:
            counts["tp"] += 1
        elif pred == 1 and truth == 0:
            counts["fp"] += 1
        elif pred == 0 and truth == 1:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts


def accuracy_from_confusion(matrix: Sequence[Sequence[int]]) -> float | None:
    total = sum(sum(int(value) for value in row) for row in matrix)
    if total == 0:
        return None
    correct = sum(int(row[index]) for index, row in enumerate(matrix))
    return correct / total


def binary_accuracy(confusion: dict[str, int]) -> float | None:
    total = sum(confusion.values())
    if total == 0:
        return None
    return (confusion["tp"] + confusion["tn"]) / total

