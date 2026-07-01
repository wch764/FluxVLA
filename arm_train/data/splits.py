from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


SMALL_DATA_WARNING = "This dataset is for smoke/overfit only, not for real ARM training."


class SplitError(RuntimeError):
    pass


@dataclass(frozen=True)
class SplitResult:
    train: list
    val: list
    policy: str
    warnings: list[str]


def split_samples(
    samples: Sequence,
    *,
    val_fraction: float,
    seed: int,
    debug_overfit: bool,
    allow_empty_val: bool = False,
) -> SplitResult:
    sample_list = list(samples)
    if not sample_list:
        raise SplitError("No labeled samples available for splitting")

    warnings = [SMALL_DATA_WARNING] if len(sample_list) < 50 else []
    if debug_overfit:
        return SplitResult(
            train=sample_list,
            val=[],
            policy="debug_overfit",
            warnings=warnings,
        )

    episodes = sorted({int(sample.episode_index) for sample in sample_list})
    if len(episodes) >= 2:
        train, val = _episode_level_split(sample_list, episodes, val_fraction, seed)
        policy = "episode"
    else:
        train, val = _sample_level_split(sample_list, val_fraction, seed)
        policy = "sample"

    if not val and not allow_empty_val:
        raise SplitError(
            "Validation split is empty. Enable allow_empty_val only for debug runs."
        )
    return SplitResult(train=train, val=val, policy=policy, warnings=warnings)


def _episode_level_split(
    samples: list,
    episodes: list[int],
    val_fraction: float,
    seed: int,
) -> tuple[list, list]:
    shuffled = list(episodes)
    random.Random(seed).shuffle(shuffled)
    val_episode_count = _validation_count(len(shuffled), val_fraction)
    val_episode_count = min(val_episode_count, len(shuffled) - 1)
    val_episodes = set(shuffled[:val_episode_count])
    val = [sample for sample in samples if int(sample.episode_index) in val_episodes]
    train = [sample for sample in samples if int(sample.episode_index) not in val_episodes]
    return train, val


def _sample_level_split(
    samples: list,
    val_fraction: float,
    seed: int,
) -> tuple[list, list]:
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    val_count = min(_validation_count(len(shuffled), val_fraction), len(shuffled) - 1)
    val = shuffled[:val_count]
    train = shuffled[val_count:]
    return train, val


def _validation_count(total: int, val_fraction: float) -> int:
    if total <= 1 or val_fraction <= 0:
        return 0
    return max(1, int(round(total * val_fraction)))
