# CleanDesk Episode 0 Example

This directory is a small, commit-friendly sample of the local `train_data/cleandesk`
dataset. It is intended for code review and data-format inspection only; it is not a
complete training dataset.

## Contents

- `arm_reward/`: the ARM reward annotations for episode 0.
- `data/chunk-000/episode_000000.parquet`: one source episode parquet file.
- `data/chunk-000/episode_000000.schema.json`: a text summary of the parquet schema.
- `data/chunk-000/episode_000000.head.jsonl`: the first three parquet rows in JSONL form.
- `meta/info.json`: dataset-level metadata copied from the source dataset.
- `meta/modality.json`: modality metadata copied from the source dataset.
- `meta/tasks.jsonl`: task metadata copied from the source dataset.
- `meta/task_instructions.jsonl`: task-instruction metadata copied from the source dataset.
- `meta/episodes.jsonl`: only the `episode_index == 0` row.
- `meta/episodes_stats.jsonl`: only the `episode_index == 0` row.

The full local dataset remains under `train_data/`, which is ignored by Git.
