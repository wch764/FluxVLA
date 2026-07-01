# ARM Video-Only 4-Camera Reward Training MVP

`arm_train/` is a standalone ARM-style reward model training project under the FluxVLA repository root. It is intentionally independent from FluxVLA's original ARM / SARM / pi0.5 / Sonic code.

This MVP trains from direct interval JSONL labels:

- input: `[T=5, V=4, C=3, H, W]`
- cameras: `head`, `chest`, `left_wrist`, `right_wrist`
- interval labels: 4 labels between the 5 sampled frames
- success label: whether the fifth frame is already task-complete

It is for video-only reward model smoke testing and overfit testing. It does not train or modify a VLA policy.

## Difference From FluxVLA ARM

FluxVLA's original ARM path derives interval targets from parquet `progress`, uses LeRobot dataset internals, and is coupled to state/progress reconstruction and single-camera assumptions.

This implementation:

- reads `arm_interval_labels.labeled.jsonl` directly;
- does not require progress labels;
- does not require action labels;
- does not require parquet labels for training;
- uses video only;
- uses 4 cameras;
- does not import FluxVLA internal Python packages;
- does not connect to pi0.5;
- does not connect to Sonic control.

The progress reconstruction script in this folder is only an inference/export utility built on this reward model. It is not pi0.5 integration.

## Directory Layout

Important files:

- `configs/g1_video_only_4cam_debug.yaml`: small-data debug-overfit config.
- `configs/g1_video_only_4cam_train.yaml`: full training config for larger labeled data.
- `configs/camera_map.yaml`: maps logical camera names to real video directory keys.
- `scripts/build_manifest.py`: builds `arm_video_manifest.jsonl`.
- `scripts/check_dataset.py`: validates labels and video decoding.
- `scripts/train_video_only.py`: trains the reward model.
- `scripts/eval_video_only.py`: evaluates interval/success predictions.
- `scripts/visualize_predictions.py`: writes per-window prediction images.
- `scripts/compute_progress.py`: reconstructs dense per-frame progress and plots progress curves.

The current implementation keeps a flat package layout under `arm_train/`. All implementation files stay inside this directory.

## Data Contract

The expected server dataset root is:

```text
/train_data/cleandesk/
  arm_reward/
  data/
  meta/
  videos/
```

For local testing in this repo, override `--dataset-root train_data/cleandesk`.

Default camera mapping in `configs/camera_map.yaml` matches the discovered local data:

```text
head        -> observation.images.ego_view
chest       -> observation.images.chest_view
left_wrist  -> observation.images.left_wrist
right_wrist -> observation.images.right_wrist
```

If your dataset uses different physical video keys, edit `configs/camera_map.yaml` and rebuild the manifest.

Each annotation row must include:

- `window_frame_indices`: exactly 5 original video frame indices;
- `interval_labels`: exactly 4 values in `{-1, 0, 1}`;
- `success_label`: `null`, `0`, or `1`;
- `status`: normally `labeled`.

Interval labels are mapped for classification:

```text
-1 -> class 0 = regressive
 0 -> class 1 = stagnant / neutral
 1 -> class 2 = progressive
```

## success_label Semantics

`success_label` is only about the fifth frame of the current 5-frame window.

- `1`: the fifth frame is clearly task-complete.
- `0`: the fifth frame is clearly not task-complete.
- `null`: cannot judge; success loss is masked out.

Do not mark every window from a successful episode as `1`. Only mark `1` when that window's fifth frame is already in the completed-task state.

## Dependencies

Install PyTorch for your CUDA stack first, then:

```bash
python -m pip install -r arm_train/requirements.txt
```

Dependency roles:

- `torch`: training, inference, checkpoints, tensor ops.
- `transformers`: local CLIP model and tokenizer loading.
- `opencv-python`: exact video frame decoding by original frame index.
- `numpy`: image tensors, metrics, interpolation utilities.
- `PyYAML`: config loading and resolved config writing.
- `pandas` and `pyarrow`: metadata parquet support and progress parquet export.
- `matplotlib`: sample grids, prediction images, and progress curve plots.
- `tqdm`: optional progress display for longer inference runs.

Not required by the current code path:

- `decord`: OpenCV is the selected video backend.
- `scikit-learn`: confusion matrices are implemented with numpy/Python.
- `torchvision`: no torchvision transform pipeline is used.

## CLIP Checkpoint

Default path:

```text
./checkpoints/clip-vit-base-patch32
```

The model loads CLIP with `local_files_only=True`. It will not silently download during training.

Prepare it with network access:

```bash
hf download openai/clip-vit-base-patch32 \
  --local-dir checkpoints/clip-vit-base-patch32
```

If the server cannot access the network, download this directory elsewhere and copy it to the same path. The checkpoint used here is the Hugging Face `openai/clip-vit-base-patch32` checkpoint.

`model.debug_random_init: true` or `--debug-random-init` is only for wiring tests. Do not use random CLIP initialization for real reward training.

## Windows Annotation To Server Training

1. Annotate videos on Windows with the annotation tool.
2. Export `arm_interval_labels.labeled.jsonl`.
3. Upload the dataset root to the server, keeping at least:

```text
arm_reward/
videos/
meta/
```

`data/` may exist but is not used by video-only training.

4. Build the manifest on the server.
5. Run dataset check.
6. Run debug-overfit.
7. Increase annotation scale before formal training.

## Commands

Build manifest:

```bash
python arm_train/scripts/build_manifest.py \
  --dataset-root /train_data/cleandesk \
  --camera-map arm_train/configs/camera_map.yaml \
  --output /train_data/cleandesk/arm_video_manifest.jsonl \
  --task-default "clean the desk" \
  --fps 30
```

Local repo override:

```bash
python arm_train/scripts/build_manifest.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --camera-map arm_train/configs/camera_map.yaml \
  --output arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --task-default "clean the desk" \
  --fps 30
```

Check dataset:

```bash
python arm_train/scripts/check_dataset.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --max-samples 20 \
  --work-dir arm_train/work_dirs/g1_video_only_debug
```

Debug-overfit for 20 steps:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/train_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --work-dir arm_train/work_dirs/g1_video_only_debug \
  --debug-overfit \
  --max-steps 20 \
  --batch-size 4 \
  --num-workers 0 \
  --device cuda
```

Resume training:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/train_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --work-dir arm_train/work_dirs/g1_video_only_debug \
  --resume arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --max-steps 40 \
  --device cuda
```

Visualize predictions:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/visualize_predictions.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --num-samples 20 \
  --device cuda
```

Evaluate:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/eval_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --device cuda
```

Reconstruct dense progress and plot the overall progress curve:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/compute_progress.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --work-dir arm_train/work_dirs/g1_video_only_debug \
  --episode-index 0 \
  --device cuda
```

Formal training after expanding labels:

```bash
CUDA_VISIBLE_DEVICES=0 python arm_train/scripts/train_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_train.yaml \
  --work-dir arm_train/work_dirs/g1_video_only_train \
  --device cuda
```

## Outputs

Dataset check writes:

- `dataset_stats.json`: counts, label distributions, split info, camera video counts.
- `sample_grid.png`: ground-truth samples only; useful for checking frame decoding and labels.

Training writes:

- `config_resolved.yaml`: actual config after CLI overrides and compatibility normalization.
- `metrics.jsonl`: one JSON row per logged step.
- `checkpoints/latest.pt`: latest model checkpoint.
- `checkpoints/best_val.pt`: only written when a validation split exists.
- `visualizations/`: debug prediction images if debug-overfit is enabled.

Prediction visualization writes:

- `visualizations/*.png`: one image per sampled labeled window.
- `visualizations/predictions.jsonl`: predictions and labels for those windows.

Progress reconstruction writes:

- `progress/raw_keyframes.jsonl`: sparse 1-second ARM predictions.
- `progress/arm_progress.parquet`: dense per-frame progress table.
- `progress/progress_summary.json`: reconstruction summary and warnings.
- `progress/curves/episode_000000_progress.png`: overall completion curve.

`visualizations/` and `progress/` are different:

- `visualizations/` shows reward-model predictions on labeled 5-frame windows.
- `progress/` runs inference over an episode and reconstructs a full per-frame progress curve.

## Reading Prediction Images

On prediction images:

- `p:` means predicted interval class.
- `t:` means target interval class from annotation.
- `neutral` means stagnant, mapped from original label `0`.
- `success logit` is the raw binary classifier score for fifth-frame task completion.

A negative success logit is normal. The probability is `sigmoid(logit)`, so:

```text
logit = 0      -> probability 0.50
logit < 0      -> probability below 0.50
logit > 0      -> probability above 0.50
```

## Progress Reconstruction

`compute_progress.py` follows the original ARM-style idea: run the reward model on causal windows, take the last interval prediction as the local progress delta, accumulate deltas, then normalize/interpolate into a dense per-frame progress curve.

Default timing:

- window gap: 1 second;
- inference stride: 1 second;
- with `fps=50`, each window is `[t-200, t-150, t-100, t-50, t]`;
- early frames are clamped to frame `0`.

This progress curve is an inference result. It is not used to train this MVP unless you explicitly build a later pipeline around it.

## Small Dataset Caveat

The current local data has 20 labeled windows from 1 annotated episode. That is enough for smoke testing and overfit testing only.

When sample count is below 50, scripts print:

```text
This dataset is for smoke/overfit only, not for real ARM training.
```

Recommended scale for useful ARM reward training:

- minimum: 10-20 episodes and 500-1500 labeled windows;
- more stable: 30-50 episodes and 2000-5000 labeled windows;
- include positive success labels near and after task completion.

Having 55 complete video episodes in the manifest does not mean 55 episodes are trained. Training only uses annotated windows from the JSONL. Unlabeled episodes can be used later for progress inference, not supervised reward loss.
