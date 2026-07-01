from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from arm_train.utils.imports import require_package
from arm_train.utils.config import normalize_config

torch = require_package("torch", package_name="torch", purpose="reward model")
nn = require_package("torch.nn", package_name="torch", purpose="reward model")


@dataclass(frozen=True)
class RewardModelConfig:
    clip_model_path: str
    num_views: int = 4
    hidden_dim: int = 256
    transformer_layers: int = 2
    transformer_heads: int = 4
    dropout: float = 0.1
    freeze_clip: bool = True
    max_frames: int = 5
    debug_random_init: bool = False


class ARMVideoOnlyRewardModel(nn.Module):
    def __init__(self, config: RewardModelConfig) -> None:
        super().__init__()
        self.config = config
        self.clip, self.tokenizer = _load_clip_and_tokenizer(config)
        clip_dim = int(self.clip.config.projection_dim)
        self.view_embeddings = nn.Embedding(config.num_views, clip_dim)
        self.visual_proj = nn.Linear(clip_dim, config.hidden_dim)
        self.text_proj = nn.Linear(clip_dim, config.hidden_dim)
        self.temporal_pos = nn.Parameter(
            torch.zeros(1, config.max_frames, config.hidden_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.transformer_layers,
        )
        self.interval_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim * 2),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 3),
        )
        self.success_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )
        if config.freeze_clip:
            for parameter in self.clip.parameters():
                parameter.requires_grad_(False)

    def forward(self, images, task_text: Sequence[str]) -> dict[str, object]:
        if images.ndim != 6:
            raise ValueError(
                "Expected images with shape [B, T, V, 3, H, W], "
                f"got {tuple(images.shape)}"
            )
        batch, timesteps, views, channels, height, width = images.shape
        if timesteps > self.config.max_frames:
            raise ValueError(
                f"Model max_frames={self.config.max_frames}, got timesteps={timesteps}"
            )
        if views != self.config.num_views:
            raise ValueError(f"Model num_views={self.config.num_views}, got {views}")
        if channels != 3:
            raise ValueError(f"Expected RGB channel dimension 3, got {channels}")

        flat_images = images.reshape(batch * timesteps * views, channels, height, width)
        with torch.set_grad_enabled(not self.config.freeze_clip):
            image_features = self.clip.get_image_features(pixel_values=flat_images)
            text_inputs = _tokenize(self.tokenizer, task_text, images.device)
            text_features = self.clip.get_text_features(**text_inputs)
        image_features = image_features.reshape(batch, timesteps, views, -1)
        view_ids = torch.arange(views, device=images.device)
        image_features = image_features + self.view_embeddings(view_ids).view(
            1,
            1,
            views,
            -1,
        )
        hidden = self.visual_proj(image_features.mean(dim=2))
        hidden = hidden + self.text_proj(text_features).unsqueeze(1)
        hidden = hidden + self.temporal_pos[:, :timesteps, :]
        hidden = self.temporal_encoder(hidden)
        interval_pairs = torch.cat([hidden[:, :-1, :], hidden[:, 1:, :]], dim=-1)
        return {
            "interval_logits": self.interval_head(interval_pairs),
            "success_logits": self.success_head(hidden[:, -1, :]).squeeze(-1),
        }


class SimpleHashTokenizer:
    def __init__(self, vocab_size: int = 49408, context_length: int = 77) -> None:
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.bos_token_id = 0
        self.eos_token_id = 2
        self.pad_token_id = 1

    def __call__(
        self,
        texts: Sequence[str],
        *,
        padding: bool,
        truncation: bool,
        return_tensors: str,
    ) -> dict[str, object]:
        del padding, truncation, return_tensors
        input_ids = []
        attention_mask = []
        for text in texts:
            ids = [self.bos_token_id]
            for token in str(text).lower().split():
                ids.append(3 + (abs(hash(token)) % (self.vocab_size - 3)))
            ids.append(self.eos_token_id)
            ids = ids[: self.context_length]
            mask = [1] * len(ids)
            while len(ids) < self.context_length:
                ids.append(self.pad_token_id)
                mask.append(0)
            input_ids.append(ids)
            attention_mask.append(mask)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def _load_clip_and_tokenizer(config: RewardModelConfig):
    transformers = require_package(
        "transformers",
        package_name="transformers",
        purpose="CLIP reward model",
    )
    clip_model_cls = getattr(transformers, "CLIPModel")
    if config.debug_random_init:
        clip_config_cls = getattr(transformers, "CLIPConfig")
        return clip_model_cls(clip_config_cls()), SimpleHashTokenizer()

    _validate_checkpoint_reference(config.clip_model_path)
    try:
        clip = clip_model_cls.from_pretrained(
            config.clip_model_path,
            local_files_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load CLIP checkpoint from "
            f"{config.clip_model_path!r} with local_files_only=True. "
            "No download was attempted; prepare the checkpoint locally or set "
            "model.debug_random_init=true for debug-only smoke tests."
        ) from exc

    tokenizer = _load_tokenizer(transformers, config.clip_model_path)
    return clip, tokenizer


def _load_tokenizer(transformers, model_path: str):
    processor_cls = getattr(transformers, "CLIPProcessor", None)
    if processor_cls is not None:
        try:
            processor = processor_cls.from_pretrained(model_path, local_files_only=True)
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is not None:
                return tokenizer
        except Exception:
            pass
    for name in ("CLIPTokenizerFast", "CLIPTokenizer"):
        tokenizer_cls = getattr(transformers, name, None)
        if tokenizer_cls is None:
            continue
        try:
            return tokenizer_cls.from_pretrained(model_path, local_files_only=True)
        except Exception:
            continue
    raise RuntimeError(
        f"Failed to load CLIP tokenizer from {model_path!r} with local_files_only=True"
    )


def _validate_checkpoint_reference(model_path: str) -> None:
    path = Path(model_path).expanduser()
    looks_local = model_path.startswith((".", "/", "~"))
    if looks_local and not path.exists():
        raise RuntimeError(
            f"CLIP checkpoint path does not exist: {path}. "
            "No silent download is allowed; prepare the checkpoint locally."
        )


def _tokenize(tokenizer, task_text: Sequence[str], device):
    tokens = tokenizer(
        list(task_text),
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in tokens.items()}


def build_model_from_config(config: dict) -> ARMVideoOnlyRewardModel:
    config = normalize_config(config)
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    reward_config = RewardModelConfig(
        clip_model_path=str(model_cfg.get("clip_model_path", "./checkpoints/clip-vit-base-patch32")),
        num_views=len(data_cfg.get("logical_cameras", ["head", "chest", "left_wrist", "right_wrist"])),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        transformer_layers=int(model_cfg.get("transformer_layers", 2)),
        transformer_heads=int(model_cfg.get("transformer_heads", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        freeze_clip=bool(model_cfg.get("freeze_clip", True)),
        max_frames=int(model_cfg.get("max_frames", 5)),
        debug_random_init=bool(model_cfg.get("debug_random_init", False)),
    )
    return ARMVideoOnlyRewardModel(reward_config)
