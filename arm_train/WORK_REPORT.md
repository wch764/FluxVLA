# arm_train 当前工作报告

生成日期：2026-07-01  
位置：`/mnt/lzhproject/FluxVLA/arm_train`

本报告基于重新通读当前 `arm_train/` 下的代码、配置、README、测试和验收产物后整理，不只依据记忆。当前主验收目录为：

```text
arm_train/work_dirs/g1_video_only_debug/
```

## 1. 总体结论

当前 `arm_train/` 已经实现一个独立的 ARM video-only + 4 camera + direct interval label reward training MVP。

已经完成的主链路包括：

- 从 JSONL 标注读取 5 帧 window 和 interval/success 标签。
- 从 LeRobot 风格 `videos/` 和 `meta/` 构建 4-camera episode manifest。
- 用 OpenCV 按原始 frame index 精确解码视频帧。
- 构造 `[B, T=5, V=4, C=3, H, W]` 训练 batch。
- 用 CLIP vision/text encoder、view embedding、mean fusion、temporal transformer、interval head、success head 训练 reward model。
- 支持 debug-overfit、checkpoint、metrics、eval、prediction visualization。
- 支持完整 progress reconstruction，输出 dense per-frame progress parquet 和整体进度曲线 PNG。
- README、requirements 和可直接运行的命令已经补齐。

当前数据仍然只有 1 个 annotated episode、20 条 labeled windows，因此当前模型只能说明 pipeline 能跑通，不能说明 reward model 已经有可泛化能力。

## 2. 当前目录和文件现状

当前实现采用平铺结构，而不是最初要求中的 `arm_train/arm_train/...` 嵌套结构：

```text
arm_train/
  README.md
  WORK_REPORT.md
  requirements.txt
  __init__.py

  configs/
    camera_map.yaml
    debug.yaml
    train.yaml
    g1_video_only_4cam_debug.yaml
    g1_video_only_4cam_train.yaml

  data/
    annotations.py
    dataset.py
    manifest.py
    splits.py

  models/
    reward_model.py

  train/
    evaluate.py
    losses.py
    metrics.py
    progress.py
    trainer.py

  utils/
    config.py
    imports.py
    io.py
    visualization.py

  scripts/
    build_manifest.py
    check_dataset.py
    train_video_only.py
    eval_video_only.py
    visualize_predictions.py
    compute_progress.py

  tests/
    test_check_dataset_stats.py
    test_config_compat.py
    test_data_contracts.py
    test_metrics.py
    test_progress_reconstruction.py

  examples/
    cleandesk_episode0/

  work_dirs/
    .gitkeep
    .gitignore
    g1_video_only_debug/
```

说明：

- 所有训练相关实现仍然在 `arm_train/` 下面，没有依赖 FluxVLA 原 ARM Python 包内部实现。
- `examples/cleandesk_episode0/` 当前存在一个小样例目录，包含 episode 0 的标注、部分 parquet schema/head 和 meta 信息，主要用于格式检查，不是完整训练数据。
- `work_dirs/` 中还保留了一些早期调试产物，如 `debug_overfit_20_gpu/`、`train_full_1000_gpu/`。本报告的验收基准是 `g1_video_only_debug/`。

## 3. 与最初最小实现要求的完成程度

### 3.1 边界要求

| 要求 | 当前状态 |
| --- | --- |
| 不修改 FluxVLA 原有 ARM / SARM / pi0.5 / Sonic 代码 | 满足。实现代码都在 `arm_train/` 下 |
| 不依赖 FluxVLA 内部 Python 包 | 满足。脚本通过 `_bootstrap.py` 将 `arm_train/` 加到 import path |
| 不接入 pi0.5 训练 | 满足。只做 reward model 训练和 progress export |
| 不接入 Sonic 控制 | 满足 |
| video-only + 4 camera + direct interval label | 满足 |
| 小数据只用于 smoke/overfit | 满足，README 和 warning 中已明确 |

当前工作区有一个 `arm_train/` 外的改动：`.gitignore` 中新增了 `train_data/` ignore 规则。这个改动不是 ARM 训练代码，但它确实是当前 git 状态中的 tracked 修改，报告时需要明确。

### 3.2 配置文件

已完成：

- `arm_train/configs/g1_video_only_4cam_debug.yaml`
- `arm_train/configs/g1_video_only_4cam_train.yaml`
- `arm_train/configs/camera_map.yaml`

同时保留旧配置：

- `arm_train/configs/debug.yaml`
- `arm_train/configs/train.yaml`

当前 `utils/config.py` 通过 `normalize_config()` 同时兼容新旧 schema：

- 新 schema：`dataset.dataset_root`、`dataset.episode_manifest_path`、`dataset.camera_names`、`work_dir`。
- 旧 schema：`data.root`、`data.manifest_path`、`data.logical_cameras`、`train.work_dir`。

额外实现：

- `apply_dataset_root_override()` 解决了本地跑 `--dataset-root train_data/cleandesk` 时，config 中绝对 annotation path 仍指向 `/train_data/...` 的问题。
- `lr` 会映射为 `learning_rate`。
- `lambda_interval` 会映射为 `interval_weight`。
- `lambda_success` 会映射为 `success_weight`。
- `temporal_layers` / `temporal_heads` 会映射为模型内部使用的 `transformer_layers` / `transformer_heads`。

### 3.3 camera map

当前 `camera_map.yaml` 内容为真实数据映射：

```yaml
cameras:
  head: observation.images.ego_view
  chest: observation.images.chest_view
  left_wrist: observation.images.left_wrist
  right_wrist: observation.images.right_wrist
```

这与最初 generic 示例 `observation.images.head` 不同，但符合真实本地数据。

### 3.4 manifest

已完成：

- `scripts/build_manifest.py` 支持：
  - `--config`
  - `--dataset-root`
  - `--camera-map`
  - `--output`
  - `--task-default`
  - `--fps`
- `data/manifest.py` 会扫描 `videos/**/*.mp4`。
- 从 `episode_000000.mp4` 解析 episode index。
- 从 `meta/info.json` 读取 fps，缺失时使用 `--fps`。
- 从 `meta/episodes.jsonl` 或 parquet 读取 episode metadata。
- 输出相对 dataset root 的视频路径。
- 缺 camera key 时会报出 required key、discovered key，并提示修改 `camera_map.yaml`。

当前 manifest 写出 v1 schema：

```json
{
  "schema_version": "arm_video_manifest_v1",
  "dataset_id": "g1_sonic_v1",
  "episode_index": 0,
  "episode_id": "episode_000000",
  "task": "clean the desk",
  "fps": 50.0,
  "num_video_frames": 2792,
  "video_paths": {
    "head": "...",
    "chest": "...",
    "left_wrist": "...",
    "right_wrist": "..."
  },
  "camera_keys": {
    "head": "observation.images.ego_view",
    "chest": "observation.images.chest_view",
    "left_wrist": "observation.images.left_wrist",
    "right_wrist": "observation.images.right_wrist"
  }
}
```

与最初要求相比，多写了 `camera_keys` 字段，用来保留 logical camera 到 physical key 的映射；读取逻辑兼容旧字段 `videos` / `length`。

### 3.5 annotation JSONL

已完成：

- `data/annotations.py` 读取 JSONL。
- 同一个 `sample_id` 多次出现时 latest row wins。
- 默认只用 `status == "labeled"`。
- 跳过 `skipped` 和 `bad_sample`。
- `uncertain` 默认不训练，除非 `include_uncertain=true`。
- 校验：
  - `window_frame_indices` 长度为 5。
  - `interval_labels` 长度为 4。
  - interval label 只能是 `-1, 0, 1`。
  - success label 只能是 `null, 0, 1`。
- interval 映射：
  - `-1 -> 0`
  - `0 -> 1`
  - `1 -> 2`
- `success_label=null` 时：
  - `success_label` tensor 写为 `0.0`。
  - `success_mask=False`。
  - interval loss 仍然训练。
  - success loss 被 mask 掉。

当前 annotation fallback 路径包括：

```text
arm_reward/exports/arm_interval_labels.labeled.jsonl
arm_reward/chunks/chunk-000/labels.jsonl
arm_reward/labels.jsonl
arm_interval_labels.labeled.jsonl
```

和最初要求中的 common paths 不完全一致：当前代码没有 glob `arm_reward/chunks/**/labels.jsonl`，而是显式检查了 `chunk-000`。这在当前数据上可用，但如果后续有多个 chunk，可以扩展为 glob。

### 3.6 dataset 和视频读取

已完成：

- `data/dataset.py` 负责 dataset、collate、OpenCV 解码。
- `__getitem__` 返回：
  - `images`: `[5, 4, 3, H, W]`
  - `interval_targets`: `[4]`
  - `success_label`
  - `success_mask`
  - `task_text`
  - `episode_index`
  - `frame_indices`
  - `sample_id`
- `collate_reward_batch()` 返回 batch：
  - `images`: `[B, 5, 4, 3, H, W]`
  - `task_text`: `list[str]`
- OpenCV 用 `CAP_PROP_POS_FRAMES` 精确 seek。
- BGR 转 RGB。
- resize 到 `image_size`。
- 使用 CLIP mean/std normalize。
- 缺相机或解码失败时错误信息包含：
  - `episode_index`
  - `camera_name`
  - `frame_index`
  - `video_path`

与最初文件名要求不同：

- 没有单独 `video_reader.py`。
- 没有单独 `collate.py`。
- 两者合并在 `data/dataset.py`。

功能上已经覆盖。

### 3.7 split 逻辑

已完成：

- `debug_overfit=True` 时全部样本进入 train，无 val。
- annotated episode 数量大于等于 2 时走 episode-level split。
- 只有 1 个 annotated episode 时走 sample-level split，除非 debug-overfit。
- val 为空且配置允许时继续。
- 样本数小于 50 时打印精确 warning：

```text
This dataset is for smoke/overfit only, not for real ARM training.
```

当前 debug 配置因为 `debug.overfit_single_episode=true`，实际 split policy 是 `debug_overfit`，train=20，val=0。

### 3.8 模型

已完成：

- `models/reward_model.py` 实现独立的 `ARMVideoOnlyRewardModel`。
- 使用 Hugging Face `CLIPModel`，本地 `local_files_only=True` 加载。
- CLIP checkpoint 缺失时清晰报错，不静默下载。
- 支持 debug random CLIP init，但默认关闭。
- 图像输入 `[B, 5, 4, 3, H, W]` flatten 为 `[B*T*V, 3, H, W]`。
- CLIP image features reshape 为 `[B, T, V, D_clip]`。
- 加 learned view embedding。
- 采用 mean view fusion。
- task text 通过 CLIP text encoder 编码并投影后加到每个 timestep。
- 加 temporal positional embedding。
- 用 Transformer Encoder 建模时间。
- interval head 对相邻 pair `concat(h_i, h_{i+1})` 输出 `[B, 4, 3]`。
- success head 用第五帧 hidden state 输出 `[B]`。
- 支持 `freeze_clip=true/false`。

与最初文件名要求不同：

- 没有单独 `clip_backbone.py`。
- 没有单独 `multiview_fusion.py`。
- 这些逻辑合并在 `models/reward_model.py`。

功能上已经覆盖 MVP。

### 3.9 loss

已完成：

- interval loss：CrossEntropy。
- success loss：masked focal BCE with logits。
- `success_mask` 全 false 时 success loss 返回 0。
- total loss：

```text
total = interval_weight * interval_loss + success_weight * success_loss
```

其中新配置里的：

- `lambda_interval -> interval_weight`
- `lambda_success -> success_weight`

额外修复：

- 最初 debug config 使用 `focal_alpha=2.0`。
- 如果按传统 `alpha * target + (1-alpha) * negative` 写法，负类权重会变成 `-1`，导致 success loss 变负。
- 当前实现将 `focal_alpha` 解释为正类权重，负类权重保持 1，保证 success loss 非负。
- 测试 `test_focal_alpha_above_one_keeps_success_loss_non_negative` 已覆盖这个问题。

### 3.10 训练

已完成：

- `scripts/train_video_only.py` 支持：
  - `--config`
  - `--dataset-root`
  - `--annotation-path`
  - `--manifest-path`
  - `--work-dir`
  - `--clip-model-path`
  - `--max-steps`
  - `--batch-size`
  - `--num-workers`
  - `--debug-overfit`
  - `--device`
  - `--resume`
  - `--fps`
  - `--debug-random-init`
  - `--build-manifest-if-missing`
- trainer 支持：
  - AdamW。
  - warmup + cosine scheduler。
  - fp32/fp16/bf16 autocast fallback。
  - NaN/Inf loss 检测。
  - checkpoint `latest.pt`。
  - 有 val 时保存 `best_val.pt`。
  - 没 val 时打印说明，不保存 `best_val.pt`。
  - `config_resolved.yaml`。
  - `metrics.jsonl`。
  - debug sample grid。
  - debug prediction visualizations。
  - resume optimizer/scheduler/model/step。

metrics 当前包含：

- `step`
- `epoch`
- `train_loss`
- `train_interval_loss`
- `train_success_loss`
- `val_loss`
- `val_interval_acc`
- `val_success_acc`
- `lr`
- 兼容旧字段 `loss_total`、`loss_interval`、`loss_success`。

### 3.11 eval 和 visualization

已完成：

- `scripts/eval_video_only.py` 支持 `--ckpt` 作为 `--checkpoint` 别名。
- eval 输出：
  - interval confusion matrix。
  - interval overall accuracy。
  - per-class interval accuracy。
  - masked success confusion matrix。
  - masked success accuracy。
  - `eval_metrics.json`。
- debug no-val 时，val split 会 fallback 到 train，并写 `split=train_fallback_no_val`。
- `scripts/visualize_predictions.py` 支持：
  - `--ckpt`
  - `--num-samples`
  - `--device`
  - `--output-dir`
- prediction images 标注：
  - camera name。
  - `p:` predicted interval。
  - `t:` target interval。
  - fifth frame success logit。
- `visualizations/predictions.jsonl` 保存每个样本的预测记录。

### 3.12 progress reconstruction

已完成：

- 新增 `scripts/compute_progress.py`。
- 新增 `train/progress.py`。
- `utils/visualization.py` 增加 `write_progress_curve()`。

当前默认：

- window gap：1 秒。
- inference stride：1 秒。
- fps=50 时窗口为 `[t-200, t-150, t-100, t-50, t]`。
- 开头不足的 frame clamp 到 0。

推理逻辑：

- 对每个 keyframe 解码 5x4 frames。
- 模型 forward。
- interval class 映射到 delta：
  - class 0 -> -1
  - class 1 -> 0
  - class 2 -> +1
- 使用最后一个 interval delta 作为当前 keyframe 的局部进度变化。
- success probability 使用 `sigmoid(success_logit)`。
- `success_prob >= 0.5` 作为 done prediction。
- 累积 delta。
- 如果有 first success anchor，则用它归一化到完成点。
- 如果没有 success anchor，则用累计值 min-max 归一化。
- 插值到每一帧。

输出：

```text
progress/raw_keyframes.jsonl
progress/arm_progress.parquet
progress/progress_summary.json
progress/curves/episode_000000_progress.png
```

当前验收结果：

- episode 0 keyframes：57。
- dense progress rows：2792。
- progress min/max：0.0 / 1.0。
- finite：true。
- `has_success_anchor=false`。

`has_success_anchor=false` 的含义是：当前 20-window 小模型没有在整条 episode progress 推理中预测出 `success_prob >= 0.5` 的完成锚点。脚本仍然会基于累计 interval delta 输出归一化曲线。

## 4. 当前真实数据验收结果

使用 repo-local 数据：

```text
train_data/cleandesk
```

默认服务器路径仍然是：

```text
/train_data/cleandesk
```

本地验证通过 CLI 覆盖 `--dataset-root train_data/cleandesk`。

### 4.1 manifest

命令已跑通：

```bash
conda run -n robotwin python arm_train/scripts/build_manifest.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --camera-map arm_train/configs/camera_map.yaml \
  --output arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --task-default "clean the desk" \
  --fps 30
```

输出事实：

- manifest entries：55。
- camera video counts：
  - `observation.images.chest_view`: 55
  - `observation.images.ego_view`: 55
  - `observation.images.left_wrist`: 55
  - `observation.images.right_wrist`: 55
- episode 0:
  - fps=50.0。
  - num_video_frames=2792。

### 4.2 check dataset

命令已跑通：

```bash
conda run -n robotwin python arm_train/scripts/check_dataset.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --max-samples 20 \
  --work-dir arm_train/work_dirs/g1_video_only_debug
```

输出事实：

```json
{
  "num_annotated_episodes": 1,
  "num_labeled_samples": 20,
  "num_train_samples": 20,
  "num_val_samples": 0,
  "split_policy": "debug_overfit",
  "interval_target_distribution": {
    "0": 1,
    "1": 8,
    "2": 71
  },
  "success_label_distribution": {
    "0": 17,
    "1": 2,
    "null": 1
  },
  "manifest_episode_count": 55
}
```

产物：

```text
arm_train/work_dirs/g1_video_only_debug/dataset_stats.json
arm_train/work_dirs/g1_video_only_debug/sample_grid.png
```

### 4.3 20 step debug-overfit

命令已用 GPU 跑通：

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/train_video_only.py \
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

最终 step 20：

```json
{
  "step": 20,
  "train_loss": 0.5272668600082397,
  "train_interval_loss": 0.29207611083984375,
  "train_success_loss": 0.23519077897071838,
  "val_loss": null,
  "val_interval_acc": null,
  "val_success_acc": null
}
```

结果：

- 20 step 跑满。
- loss 没有 NaN。
- 修复 focal alpha 后 loss 非负。
- `latest.pt` 已保存。
- `best_val.pt` 没有保存，这是预期行为，因为 debug-overfit 无 val split。

产物：

```text
arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt
arm_train/work_dirs/g1_video_only_debug/config_resolved.yaml
arm_train/work_dirs/g1_video_only_debug/metrics.jsonl
```

### 4.4 prediction visualization

命令已跑通：

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/visualize_predictions.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --num-samples 20 \
  --device cuda
```

结果：

- 生成 20 张 prediction PNG。
- `visualizations/predictions.jsonl` 有 20 行。

目录：

```text
arm_train/work_dirs/g1_video_only_debug/visualizations/
```

### 4.5 eval

命令已跑通：

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/eval_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --device cuda
```

结果：

```json
{
  "split": "train_fallback_no_val",
  "num_samples": 20,
  "interval_accuracy": 0.8875,
  "interval_per_class_accuracy": {
    "0": 0.0,
    "1": 0.0,
    "2": 1.0
  },
  "success_accuracy": 0.8947368421052632,
  "success_confusion_matrix": {
    "tn": 17,
    "fp": 0,
    "fn": 2,
    "tp": 0
  }
}
```

解释：

- 因为 debug-overfit 无 val，所以 eval 自动 fallback 到 train。
- interval 目前基本预测 class 2，所以总体准确率高主要来自标签极度不平衡，不能代表真实泛化。
- success 当前没有预测出 positive success，`tp=0`，`fn=2`。

### 4.6 progress reconstruction

命令已跑通：

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/compute_progress.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --work-dir arm_train/work_dirs/g1_video_only_debug \
  --episode-index 0 \
  --device cuda
```

结果：

```json
{
  "num_keyframes": 57,
  "num_rows": 2792,
  "stride_seconds": 1.0,
  "gap_seconds": 1.0,
  "episodes": {
    "0": {
      "num_keyframes": 57,
      "has_success_anchor": false,
      "first_done_frame_index": null,
      "constant_progress_warning": false,
      "min_progress": 0.0,
      "max_progress": 1.0
    }
  }
}
```

parquet 检查：

```json
{
  "rows": 2792,
  "min": 0.0,
  "max": 1.0,
  "finite": true,
  "episodes": [0]
}
```

产物：

```text
arm_train/work_dirs/g1_video_only_debug/progress/raw_keyframes.jsonl
arm_train/work_dirs/g1_video_only_debug/progress/arm_progress.parquet
arm_train/work_dirs/g1_video_only_debug/progress/progress_summary.json
arm_train/work_dirs/g1_video_only_debug/progress/curves/episode_000000_progress.png
```

## 5. 静态检查和单元测试

已跑通过：

```bash
python -m py_compile $(find arm_train -name '*.py' | sort)
```

已跑通过：

```bash
conda run -n robotwin python -m unittest discover arm_train/tests
```

测试结果：

```text
Ran 20 tests in 2.001s
OK
```

测试覆盖范围：

- annotation latest wins、label mapping、null success mask、bad window length。
- manifest v1 schema 读写、缺 camera key 报错、相对视频路径和 metadata。
- split 策略：debug overfit、single episode sample split、multi episode episode split。
- config 新旧 schema 兼容、warning 文案、dataset-root override。
- loss 权重和 focal alpha 非负。
- metrics confusion matrix。
- progress window index、success anchor、constant no-anchor fallback。

## 6. 对最初要求中发生变化的地方

### 6.1 目录结构变化

最初要求是：

```text
arm_train/
  arm_train/
    data/
    models/
    train/
    utils/
```

当前实现是：

```text
arm_train/
  data/
  models/
  train/
  utils/
```

这是一个结构差异。原因是早期实现已经采用平铺 package，并且脚本、测试、README、验收都围绕该结构运行。为了避免大规模移动文件带来 import 风险，保留了平铺结构。

影响：

- 功能不受影响。
- 脚本能从 repo root 直接运行。
- 所有新增代码仍在 `arm_train/` 下。
- 如果后续严格要求目录形态，可以增加兼容 wrapper 或迁移到嵌套 package。

### 6.2 文件名合并

最初要求的若干文件没有逐字创建，而是合并实现：

| 最初要求 | 当前实现 |
| --- | --- |
| `annotation_reader.py` | `data/annotations.py` |
| `video_reader.py` | `data/dataset.py` |
| `collate.py` | `data/dataset.py` |
| `clip_backbone.py` | `models/reward_model.py` |
| `multiview_fusion.py` | `models/reward_model.py` |
| `reward_model.py` | `models/reward_model.py` |

功能上覆盖了 MVP，但文件名不完全一致。

### 6.3 requirements 变化

最初列表中包含或提到：

- `torch`
- `torchvision`
- `transformers`
- `pillow`
- `opencv-python` 或 `decord`
- `pandas`
- `pyarrow`
- `pyyaml`
- `tqdm`
- `numpy`
- `matplotlib`
- `scikit-learn` 可选

当前 `requirements.txt` 是：

```text
torch>=2.1
transformers>=4.40
opencv-python>=4.8
numpy>=1.24
PyYAML>=6.0
pandas>=2.0
pyarrow>=14.0
matplotlib>=3.7
tqdm>=4.66
```

没有加入：

- `torchvision`：当前没有 torchvision transform。
- `pillow`：当前图像读写走 OpenCV/matplotlib。
- `decord`：当前视频后端选择 OpenCV。
- `scikit-learn`：confusion matrix 当前自己实现。

### 6.4 manifest 字段变化

当前 v1 manifest 在最初要求基础上额外保留了 `camera_keys`。

原因：

- 方便追踪 logical camera 到 physical video key 的映射。
- 调试 camera map 错误时更直接。

### 6.5 focal alpha 语义变化

最初配置给了 `focal_alpha=2.0`。传统二分类 focal loss 中 `alpha` 常用在 `[0,1]`，如果按 `1-alpha` 给负类权重，`2.0` 会让负类权重为负，实际训练中已观察到 negative success loss。

当前实现将 `focal_alpha` 解释为正类权重：

- positive target 权重为 `alpha`。
- negative target 权重为 `1`。

这更符合当前配置想表达的“提高正类 success 样本权重”，也避免 loss 为负。

### 6.6 progress 是新增能力

最初最小 MVP 主要要求训练、评估、可视化。后续讨论中明确增加了：

- 完整 progress reconstruction。
- 整体完成进度曲线。
- 默认 1 秒窗口间隔和 1 秒推理 stride。

当前已经实现 `compute_progress.py` 并跑通 episode 0。

### 6.7 当前工作区外部改动

当前 `git diff -- .gitignore` 显示：

```diff
+# Ignore local training datasets
+train_data/
```

这不是 `arm_train/` 内的实现代码，但属于当前工作区 tracked 修改。报告中明确列出，后续如果要求“完全不改 arm_train 外文件”，需要决定是否保留或回滚这条 ignore 规则。

## 7. 当前没有完成或还不应认为完成的点

### 7.1 还没有训练出可用 reward model

原因：

- 只有 20 条 labeled windows。
- 只有 1 个 annotated episode。
- interval 标签高度不平衡，class 2 有 71 个 interval，class 0 只有 1 个。
- eval 结果显示 interval 目前几乎都预测 progressive。
- success positive 只有 2 条，当前模型没有预测出 positive success。

结论：

- 当前只能证明 pipeline 能跑。
- 不能用于真实 reward 或 VLA 加权训练。

### 7.2 没有 validation split

debug-overfit 使用全部 20 条样本训练：

- train=20。
- val=0。
- `best_val.pt` 不保存。
- eval fallback 到 train。

这是当前小数据 debug 模式的预期行为。

### 7.3 没有接入 pi0.5

当前没有修改 `/mnt/openpi`，也没有改 FluxVLA 或 openpi 训练代码。

当前 progress parquet 只是一个可供后续使用的 export，不会自动进入 pi0.5 训练。

### 7.4 没有实现 per-sample 标注权重

当前支持的是：

- 全局 `lambda_interval`。
- 全局 `lambda_success`。
- success 正类 focal weight。

还没有实现：

- 每条 annotation 的 confidence weight。
- uncertain 样本低权重训练。
- interval class weights。
- sample-level loss weighting。

### 7.5 annotation fallback glob 还可加强

当前显式检查 `arm_reward/chunks/chunk-000/labels.jsonl`，没有递归 glob `arm_reward/chunks/**/labels.jsonl`。

当前数据可用，但多 chunk 数据建议补上 glob 并在有多个 label file 时明确报出发现列表。

## 8. 下一步实现的大体思路

### 8.1 让 reward model 真正可训练

目标：

- 从 smoke/overfit 进入可泛化 reward model 训练。

建议步骤：

1. 扩大标注数据：
   - 至少 10-20 episodes、500-1500 windows。
   - 更稳妥为 30-50 episodes、2000-5000 windows。
   - 主动覆盖 regressive、stagnant、progressive 三类。
   - 主动覆盖成功附近和成功后稳定阶段的 `success_label=1`。
2. 使用 `g1_video_only_4cam_train.yaml` 做 episode-level split。
3. 增加 class balance：
   - interval class weights。
   - success positive weight。
   - 按标签分布打印 imbalance warning。
4. 增加 validation 质量检查：
   - 按 episode split。
   - 检查每个 split 的 class distribution。
   - 避免 val 中没有 success positive。

### 8.2 实现“不同标注权重”

目标：

- 让确定标签权重大。
- 不确定标签权重小。
- 不同 interval class 或 success class 可单独调权重。

建议实现：

1. 扩展 annotation reader：
   - 支持 JSONL 中可选字段 `sample_weight`。
   - 支持 `interval_weight`。
   - 支持 `success_weight`。
   - 支持 `status=uncertain` 时自动赋低权重，例如 0.3。
2. 扩展 dataset 返回：
   - `interval_weight`: `[4]` 或 scalar。
   - `success_weight`: scalar。
3. 扩展 collate：
   - batch 内 stack 权重。
4. 扩展 loss：
   - CrossEntropy 设置 `reduction=none`。
   - 每个 interval 乘权重再归一化。
   - success focal BCE 每样本乘权重再归一化。
5. 增加 config：
   - `train.interval_class_weights`
   - `train.status_weights`
   - `train.uncertain_weight`
6. 增加测试：
   - uncertain 样本 include 时权重低。
   - masked success 不参与 success loss。
   - 权重为 0 的样本不影响对应 loss。

### 8.3 提升 progress reconstruction 质量

当前 progress 曲线已经能输出，但它只是按 argmax class 的最后一个 interval delta 做累计。下一步可以提升为：

1. 使用 interval 概率的期望 delta：

```text
expected_delta = P(progressive) - P(regressive)
```

这样比 argmax 更平滑。

2. 加 temporal smoothing：
   - moving average。
   - monotonic optional clamp。
   - success anchor 前后分段归一化。

3. 更好地使用 success head：
   - success probability 连续超过阈值才认为 done。
   - 支持 `--success-threshold` 调参。
   - 输出 success probability 曲线。

4. 支持批量 episode：
   - 当前 `compute_progress.py` 已支持 `--max-episodes` 和多次 `--episode-index`。
   - 后续可以在 README 中补全大规模离线重建命令。

5. 输出更接近下游使用的数据：
   - 保留当前 `arm_progress.parquet`。
   - 另存 LeRobot index 对齐格式。
   - 加 `delta_progress` 字段。
   - 加 chunk-level reward weight 字段。

### 8.4 接入 pi0.5 的建议路径

当前还没有接 pi0.5。后续如果要接，需要分两步，不建议直接把 reward model 放进 VLA 在线训练里。

第一步：离线 progress / reward 生成。

1. 用 `compute_progress.py` 对所有 episode 生成 `arm_progress.parquet`。
2. 对每个 action chunk 计算：

```text
progress_delta = progress[t + chunk_size] - progress[t]
```

3. 将 `progress_delta` 映射为样本权重：

```text
weight = clip(base + scale * progress_delta, min_weight, max_weight)
```

4. 写成 openpi/pi0.5 数据加载可以读取的 sidecar。

第二步：修改 pi0.5 训练数据管线。

1. 在 openpi dataset loader 中读取每个 timestep 或 chunk 的 weight。
2. 将当前 `model.compute_loss()` 返回的 per-token/per-chunk loss 乘上 sample weight。
3. 再做 mean。
4. 保持没有 weight 时行为完全不变。
5. 先用 10 step smoke test 验证不会破坏原训练。

需要注意：

- 这一步会修改 `/mnt/openpi` 或对应 VLA 训练工程，当前任务明确没有做。
- 应先完成 reward model 数据规模和 progress 质量验证，否则接入 VLA 会把 reward model 的偏差放大。

### 8.5 是否要严格重排目录

如果后续验收必须逐字满足最初目录结构，可以做一次纯结构迁移：

```text
arm_train/arm_train/data/...
arm_train/arm_train/models/...
arm_train/arm_train/train/...
arm_train/arm_train/utils/...
```

推荐做法：

1. 先保留现有平铺 import。
2. 创建嵌套 package。
3. 移动模块。
4. 更新 `_bootstrap.py` 和脚本 import。
5. 给旧路径留兼容 shim 或一次性改完。
6. 跑全部测试和真实数据 smoke。

当前不建议马上做这个迁移，因为功能已经跑通，迁移主要是形式一致性收益。

## 9. 当前可直接使用的命令

### 构建 manifest

```bash
conda run -n robotwin python arm_train/scripts/build_manifest.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --camera-map arm_train/configs/camera_map.yaml \
  --output arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --task-default "clean the desk" \
  --fps 30
```

### 检查数据

```bash
conda run -n robotwin python arm_train/scripts/check_dataset.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --max-samples 20 \
  --work-dir arm_train/work_dirs/g1_video_only_debug
```

### 20 step debug-overfit

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/train_video_only.py \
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

### 可视化预测

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/visualize_predictions.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --num-samples 20 \
  --device cuda
```

### 评估

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/eval_video_only.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --device cuda
```

### 生成 progress 和整体进度曲线

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n robotwin python arm_train/scripts/compute_progress.py \
  --config arm_train/configs/g1_video_only_4cam_debug.yaml \
  --dataset-root train_data/cleandesk \
  --manifest-path arm_train/work_dirs/g1_video_only_debug/arm_video_manifest.jsonl \
  --ckpt arm_train/work_dirs/g1_video_only_debug/checkpoints/latest.pt \
  --work-dir arm_train/work_dirs/g1_video_only_debug \
  --episode-index 0 \
  --device cuda
```

## 10. 当前判断

`arm_train/` 当前已经达到 video-only ARM reward training MVP 的 smoke/overfit 验收标准：

- 能读当前 1 episode + 20 window 小数据。
- 能生成 manifest。
- 能做数据检查。
- 能 GPU debug-overfit 20 step。
- loss 不为 NaN。
- 能保存 `latest.pt`。
- 能保存 `sample_grid.png`。
- 能生成 prediction visualizations。
- 能 eval。
- 能 reconstruct progress 并画整体完成进度曲线。

但它还没有达到“可用于真实 VLA 训练权重”的阶段。下一阶段应优先扩大标注数据、解决类别不平衡、验证 progress 曲线质量，再考虑接入 pi0.5。
