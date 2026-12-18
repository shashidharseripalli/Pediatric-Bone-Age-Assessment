import torch
from src.cascade_model import CascadedBoneAgeNet, prototype_mask_logits

def test_cascade_shapes():
    model = CascadedBoneAgeNet(num_grades=8, backbone="resnet50").eval()
    images = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = model(images)
    assert out["prototypes"].shape[0] == 1
    assert out["class_logits"].shape[-1] == 3
    assert out["box_offsets"].shape[-1] == 4
    assert out["mask_coefficients"].shape[-1] == 32

def test_prototype_combination():
    proto = torch.randn(16, 16, 32)
    coeff = torch.randn(5, 32)
    assert prototype_mask_logits(proto, coeff).shape == (5, 16, 16)
