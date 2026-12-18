import torch
from torch import nn
from torchvision import models

class BoneAgeSexNet(nn.Module):
    """ResNet-18 shared encoder with bone-age regression and dataset-sex heads."""
    def __init__(self, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.dropout = nn.Dropout(0.30)
        self.age_head = nn.Linear(features, 1)
        self.sex_head = nn.Linear(features, 1)
    def forward(self, x):
        z = self.dropout(self.backbone(x))
        return {"bone_age_years": self.age_head(z).squeeze(1), "male_logit": self.sex_head(z).squeeze(1)}

def load_model(checkpoint, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = BoneAgeSexNet()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state))
    model.to(device).eval()
    return model, device

@torch.no_grad()
def predict_with_uncertainty(model, images, samples=20):
    """MC-dropout spread is an uncertainty proxy, not a calibrated confidence interval."""
    if samples < 2: raise ValueError("samples must be at least 2")
    model.eval()
    model.dropout.train()
    ages, sexes = [], []
    for _ in range(samples):
        out = model(images)
        ages.append(out["bone_age_years"])
        sexes.append(out["male_logit"].sigmoid())
    model.dropout.eval()
    ages, sexes = torch.stack(ages), torch.stack(sexes)
    return {"bone_age_mean": ages.mean(0), "bone_age_std": ages.std(0, unbiased=True),
            "male_probability": sexes.mean(0)}
