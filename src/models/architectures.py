"""Custom and torchvision CNN architectures for 100-way classification."""

from __future__ import annotations

from itertools import pairwise

import torch
from torch import nn

MODEL_NAMES = (
    "custom_cnn",
    "lenet5",
    "alexnet",
    "vgg16",
    "resnet18",
    "resnet50",
    "densenet121",
    "mobilenet_v3",
    "efficientnet_b0",
)


class CustomCNN(nn.Module):
    """Compact convolutional baseline with batch normalization and global pooling."""

    def __init__(self, num_classes: int = 100, dropout: float = 0.35) -> None:
        super().__init__()
        blocks = []
        channels = (3, 32, 64, 128, 256)
        for source, target in pairwise(channels):
            blocks.extend(
                [
                    nn.Conv2d(source, target, 3, padding=1, bias=False),
                    nn.BatchNorm2d(target),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class LeNet5(nn.Module):
    """LeNet-5 adapted to RGB images and 100 output classes."""

    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, 5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 120, 5),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class AlexNetSmall(nn.Module):
    """AlexNet-style model scaled for 128px images and small datasets."""

    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(
    name: str,
    num_classes: int = 100,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.35,
) -> nn.Module:
    """Create one of the nine documented architectures."""
    if name == "custom_cnn":
        return CustomCNN(num_classes, dropout=dropout)
    if name == "lenet5":
        return LeNet5(num_classes)
    if name == "alexnet":
        return AlexNetSmall(num_classes)
    from torchvision import models

    constructors = {
        "vgg16": (models.vgg16, "VGG16_Weights"),
        "resnet18": (models.resnet18, "ResNet18_Weights"),
        "resnet50": (models.resnet50, "ResNet50_Weights"),
        "densenet121": (models.densenet121, "DenseNet121_Weights"),
        "mobilenet_v3": (models.mobilenet_v3_large, "MobileNet_V3_Large_Weights"),
        "efficientnet_b0": (models.efficientnet_b0, "EfficientNet_B0_Weights"),
    }
    if name not in constructors:
        raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
    constructor, weights_name = constructors[name]
    weights = getattr(models, weights_name).DEFAULT if pretrained else None
    model = constructor(weights=weights)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "vgg16":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model
