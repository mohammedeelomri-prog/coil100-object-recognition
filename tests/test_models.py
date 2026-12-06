"""Shape smoke tests for locally implemented models."""

import pytest
import torch

from src.models.architectures import AlexNetSmall, CustomCNN, LeNet5


@pytest.mark.parametrize("model", [CustomCNN(), LeNet5(), AlexNetSmall()])
def test_custom_models_produce_100_logits(model):
    assert model(torch.randn(2, 3, 128, 128)).shape == (2, 100)
