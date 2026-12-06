"""Feature-map, filter, and embedding visualization helpers."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.manifold import TSNE


def capture_feature_maps(model, layer, image: torch.Tensor) -> torch.Tensor:
    """Return detached activations from a chosen layer for one image batch."""
    activations = []
    handle = layer.register_forward_hook(lambda _m, _i, output: activations.append(output.detach()))
    try:
        with torch.inference_mode():
            model(image)
    finally:
        handle.remove()
    if not activations:
        raise RuntimeError("Target layer did not run during the forward pass")
    return activations[0]


def first_layer_filters(model) -> np.ndarray:
    """Return normalized weights of the first convolution for plotting."""
    first_conv = next(module for module in model.modules() if isinstance(module, torch.nn.Conv2d))
    weights = first_conv.weight.detach().cpu().numpy()
    minimum = weights.min(axis=(1, 2, 3), keepdims=True)
    span = np.ptp(weights, axis=(1, 2, 3), keepdims=True).clip(min=1e-8)
    return (weights - minimum) / span


def tsne_embeddings(features: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Project feature vectors to 2D using deterministic t-SNE."""
    features = np.asarray(features)
    if len(features) < 3:
        raise ValueError("t-SNE requires at least three feature vectors")
    perplexity = min(30.0, float(len(features) - 1) / 3)
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    ).fit_transform(features)
