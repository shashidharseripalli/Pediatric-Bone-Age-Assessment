from __future__ import annotations

"""YOLACT-inspired prototype-mask detector with parallel bone-grade heads.

This is an educational architecture scaffold, not a reproduced or clinically
validated implementation of the paper's YOLACT/ResNet system.
"""
from typing import Dict, Optional
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models
from torchvision.ops import roi_align


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class PrototypeMaskNet(nn.Module):
    """ResNet feature pyramid with prototype masks and per-cell coefficients."""
    def __init__(self, num_bone_classes: int = 3, num_prototypes: int = 32,
                 backbone: str = "resnet50"):
        super().__init__()
        if backbone not in {"resnet50", "resnet101"}:
            raise ValueError("backbone must be resnet50 or resnet101")
        net = getattr(models, backbone)(weights=None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.lat2 = nn.Conv2d(512, 128, 1)
        self.lat3 = nn.Conv2d(1024, 128, 1)
        self.lat4 = nn.Conv2d(2048, 128, 1)
        self.smooth2, self.smooth3, self.smooth4 = (
            ConvBNReLU(128, 128), ConvBNReLU(128, 128), ConvBNReLU(128, 128)
        )
        self.proto = nn.Sequential(ConvBNReLU(128, 128), ConvBNReLU(128, 128),
                                   nn.Conv2d(128, num_prototypes, 1))
        self.det_shared = nn.Sequential(ConvBNReLU(128, 128), ConvBNReLU(128, 128))
        self.class_head = nn.Conv2d(128, num_bone_classes, 3, padding=1)
        self.box_head = nn.Conv2d(128, 4, 3, padding=1)
        self.coeff_head = nn.Conv2d(128, num_prototypes, 3, padding=1)
        self.num_prototypes = num_prototypes

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(images)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p5 = self.lat4(c5)
        p4 = self.smooth3(self.lat3(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.smooth2(self.lat2(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
        prototypes = self.proto(p3).relu()
        shared = self.det_shared(p3)
        # Flatten spatial cells to [batch, candidates, channels].
        def flatten(head):
            z = head(shared)
            return z.permute(0, 2, 3, 1).contiguous().view(z.shape[0], -1, z.shape[1])
        return {
            "prototypes": prototypes,
            "class_logits": flatten(self.class_head),
            "box_offsets": flatten(self.box_head),
            "mask_coefficients": flatten(self.coeff_head).tanh(),
            "feature_map": p3,
        }


class BoneGradeHead(nn.Module):
    """Independent ResNet-18 classifier for one anatomical group."""
    def __init__(self, num_grades: int = 8):
        super().__init__()
        net = models.resnet18(weights=None)
        net.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(net.fc.in_features, num_grades))
        self.net = net

    def forward(self, roi: torch.Tensor) -> torch.Tensor:
        return self.net(roi)


class CascadedBoneAgeNet(nn.Module):
    """Segmentation proposals plus separate radius, ulna and hand-bone grade heads.

    roi_boxes format: Tensor[K, 5] with rows [batch_index, x1, y1, x2, y2]
    in original input-image pixel coordinates. region_ids: Tensor[K] where
    0=radius, 1=ulna, 2=metacarpal/phalangeal group.
    """
    REGION_NAMES = ("radius", "ulna", "hand_bones")

    def __init__(self, num_bone_classes: int = 3, num_prototypes: int = 32,
                 num_grades: int = 8, backbone: str = "resnet50", roi_size: int = 64):
        super().__init__()
        self.segmenter = PrototypeMaskNet(num_bone_classes, num_prototypes, backbone)
        self.grade_heads = nn.ModuleList([BoneGradeHead(num_grades) for _ in range(3)])
        self.roi_size = roi_size

    def forward(self, images: torch.Tensor, roi_boxes: Optional[torch.Tensor] = None,
                region_ids: Optional[torch.Tensor] = None) -> Dict[str, object]:
        result = self.segmenter(images)
        result["grade_logits"] = None
        result["roi_regions"] = None
        if roi_boxes is None:
            return result
        if region_ids is None or len(region_ids) != len(roi_boxes):
            raise ValueError("region_ids must contain one region index per ROI.")
        if roi_boxes.ndim != 2 or roi_boxes.shape[1] != 5:
            raise ValueError("roi_boxes must have shape [K, 5]: batch_idx,x1,y1,x2,y2.")
        crops = roi_align(images, roi_boxes.to(images.dtype), output_size=self.roi_size,
                          spatial_scale=1.0, aligned=True)
        logits = [None] * len(crops)
        for region, head in enumerate(self.grade_heads):
            indices = torch.where(region_ids.to(images.device) == region)[0]
            if indices.numel():
                region_logits = head(crops.index_select(0, indices))
                for local_i, original_i in enumerate(indices.tolist()):
                    logits[original_i] = region_logits[local_i]
        result["grade_logits"] = logits
        result["roi_regions"] = region_ids
        return result


def prototype_mask_logits(prototypes: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """Combine one image's prototypes [H,W,P] with coefficients [N,P] -> [N,H,W]."""
    if prototypes.ndim != 3 or coefficients.ndim != 2:
        raise ValueError("Expected prototypes [H,W,P] and coefficients [N,P].")
    return torch.einsum("hwp,np->nhw", prototypes, coefficients)


def dice_bce_loss(mask_logits: torch.Tensor, target_masks: torch.Tensor,
                  eps: float = 1e-6) -> torch.Tensor:
    """Binary mask loss for matched predicted/ground-truth instances."""
    probs = mask_logits.sigmoid()
    target = target_masks.to(probs.dtype)
    bce = F.binary_cross_entropy_with_logits(mask_logits, target)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dims)
    denominator = probs.sum(dims) + target.sum(dims)
    dice = 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()
    return bce + dice
