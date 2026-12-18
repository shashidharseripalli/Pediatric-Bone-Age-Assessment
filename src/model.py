from __future__ import annotations
import torch
from torch import nn
from torchvision import models

class BoneAgeRegressor(nn.Module):
    """ResNet-18 baseline regressor; predicts bone age in years."""
    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        n = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(n, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).squeeze(1)

def load_model(checkpoint: str, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = BoneAgeRegressor()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.to(device).eval()
    return model, device
