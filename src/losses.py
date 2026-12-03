import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, targets):
        if targets.dim() == logits.dim():
            targets = targets.squeeze(1)

        num_classes = logits.shape[1]
        targets_one_hot = F.one_hot(targets.long(), num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        probas = F.softmax(logits, dim=1)

        if not self.include_background and num_classes > 1:
            probas = probas[:, 1:]
            targets_one_hot = targets_one_hot[:, 1:]

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probas * targets_one_hot, dims)
        cardinality = torch.sum(probas + targets_one_hot, dims)

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        if targets.dim() == logits.dim():
            targets = targets.squeeze(1)

        ce_loss = F.cross_entropy(logits, targets.long(), reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class BraTSCombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5, gamma=2.0, config=None):
        super().__init__()
        if config is not None and "loss" in config:
            dice_weight = config["loss"].get("dice_weight", dice_weight)
            focal_weight = config["loss"].get("focal_weight", focal_weight)
            gamma = config["loss"].get("focal_gamma", gamma)

        self.dice_loss = DiceLoss(include_background=False)
        self.focal_loss = FocalLoss(gamma=gamma)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits, targets):
        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        return (self.dice_weight * dice) + (self.focal_weight * focal)