from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dims = tuple(range(1, probabilities.ndim))
    intersection = torch.sum(probabilities * targets, dim=dims)
    denominator = torch.sum(probabilities + targets, dim=dims)
    dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    return 1.0 - dice.mean()


def soft_tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dims = tuple(range(1, probabilities.ndim))
    true_positive = torch.sum(probabilities * targets, dim=dims)
    false_positive = torch.sum(probabilities * (1.0 - targets), dim=dims)
    false_negative = torch.sum((1.0 - probabilities) * targets, dim=dims)
    score = (true_positive + 1e-5) / (
        true_positive + alpha * false_positive + beta * false_negative + 1e-5
    )
    return 1.0 - score.mean()



def _soft_skel(probabilities: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Differentiable skeletonization by soft morphology (clDice recipe).

    erode = -max_pool(-x), dilate = max_pool(x), open = dilate(erode(x));
    the skeleton is what survives repeated opening. Works for 4D and 5D inputs.
    """
    is3d = probabilities.dim() == 5
    max_pool = torch.nn.functional.max_pool3d if is3d else torch.nn.functional.max_pool2d
    kernel = 3

    def erode(x: torch.Tensor) -> torch.Tensor:
        return -max_pool(-x, kernel, 1, kernel // 2)

    def dilate(x: torch.Tensor) -> torch.Tensor:
        return max_pool(x, kernel, 1, kernel // 2)

    def opening(x: torch.Tensor) -> torch.Tensor:
        return dilate(erode(x))

    image = probabilities.clamp(0.0, 1.0)
    skeleton = torch.relu(image - opening(image))
    for _ in range(max(iterations - 1, 0)):
        image = erode(image)
        delta = torch.relu(image - opening(image))
        skeleton = skeleton + torch.relu(delta - skeleton * delta)
    return skeleton.clamp(0.0, 1.0)


def soft_cl_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    iterations: int = 5,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Centreline Dice: rewards *connected* thin structures, not just overlap.

    Voxel Dice is happy with a fragmented membrane that covers the same voxels;
    clDice compares skeletons and scores topology, which is what a shell target
    actually needs.
    """
    probabilities = torch.sigmoid(logits)
    skel_pred = _soft_skel(probabilities, iterations)
    skel_true = _soft_skel(targets, iterations)
    dims = tuple(range(1, probabilities.ndim))

    tprec = ((skel_pred * targets).sum(dim=dims) + smooth) / (
        skel_pred.sum(dim=dims) + smooth
    )
    tsens = ((skel_true * probabilities).sum(dim=dims) + smooth) / (
        skel_true.sum(dim=dims) + smooth
    )
    cl_dice = (2.0 * tprec * tsens + smooth) / (tprec + tsens + smooth)
    return 1.0 - cl_dice.mean()


class ShellLoss(nn.Module):
    """Loss for thin, highly imbalanced vesicle membrane shells."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        tversky_weight: float = 1.0,
        positive_weight: float = 5.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        cldice_weight: float = 0.0,
        cldice_iterations: int = 5,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.tversky_weight = float(tversky_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.cldice_weight = float(cldice_weight)
        self.cldice_iterations = int(cldice_iterations)
        self.register_buffer(
            "positive_weight",
            torch.tensor([positive_weight], dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.positive_weight.to(logits.device),
        )
        dice = soft_dice_loss(logits, targets)
        tversky = soft_tversky_loss(
            logits,
            targets,
            alpha=self.tversky_alpha,
            beta=self.tversky_beta,
        )
        total = (
            self.bce_weight * bce
            + self.dice_weight * dice
            + self.tversky_weight * tversky
        )
        if self.cldice_weight > 0.0:
            total = total + self.cldice_weight * soft_cl_dice_loss(
                logits, targets, iterations=self.cldice_iterations
            )
        return total
