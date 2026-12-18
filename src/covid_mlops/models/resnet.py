"""ResNet50 adapted to one-channel chest X-rays."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


def build_model() -> nn.Module:
    """Return the ResNet50 architecture expected by the checkpoint, without its weights."""
    model = models.resnet50(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)  # 0 = non-COVID, 1 = COVID
    return model


def load_model(checkpoint: Path, device: str = "cpu") -> nn.Module:
    """Load the trained weights and return the model ready for inference."""
    model = build_model()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device).eval()
