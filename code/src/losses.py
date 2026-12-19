import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        fov_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        targets = targets.float()
        bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        if fov_mask is not None:
            mask = (fov_mask > 0.5).float()
            mask_sum = mask.sum().clamp_min(1.0)
            bce = (bce_map * mask).sum() / mask_sum

            probs_m = probs * mask
            targets_m = targets * mask
            inter = (probs_m * targets_m).sum(dim=(1, 2, 3))
            denom = probs_m.sum(dim=(1, 2, 3)) + targets_m.sum(dim=(1, 2, 3))
        else:
            bce = bce_map.mean()
            inter = (probs * targets).sum(dim=(1, 2, 3))
            denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))

        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce + self.dice_weight * dice_loss
