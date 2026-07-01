from __future__ import annotations

from dataclasses import dataclass

from arm_train.utils.imports import require_package

torch = require_package("torch", package_name="torch", purpose="training losses")
F = require_package(
    "torch.nn.functional",
    package_name="torch",
    purpose="training losses",
)


@dataclass(frozen=True)
class LossBreakdown:
    total: object
    interval: object
    success: object


def compute_reward_loss(
    interval_logits,
    success_logits,
    interval_targets,
    success_targets,
    success_mask,
    *,
    interval_weight: float = 1.0,
    success_weight: float = 1.0,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> LossBreakdown:
    interval_loss = F.cross_entropy(
        interval_logits.reshape(-1, interval_logits.shape[-1]),
        interval_targets.reshape(-1),
    )
    success_loss = masked_focal_bce_with_logits(
        success_logits,
        success_targets,
        success_mask,
        alpha=focal_alpha,
        gamma=focal_gamma,
    )
    total = float(interval_weight) * interval_loss + float(success_weight) * success_loss
    return LossBreakdown(total=total, interval=interval_loss, success=success_loss)


def masked_focal_bce_with_logits(
    logits,
    targets,
    mask,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
):
    mask = mask.bool()
    if int(mask.sum().item()) == 0:
        return logits.sum() * 0.0
    logits = logits[mask]
    targets = targets[mask].float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    pt = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    alpha_factor = torch.where(
        targets > 0.5,
        torch.full_like(targets, float(alpha)),
        torch.ones_like(targets),
    )
    focal_weight = alpha_factor * (1.0 - pt).pow(gamma)
    return (focal_weight * bce).mean()
