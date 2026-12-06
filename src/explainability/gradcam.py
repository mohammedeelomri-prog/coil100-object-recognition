"""Grad-CAM heatmap generation for convolutional classifiers."""

import torch
import torch.nn.functional as F


class GradCAM:
    """Compute a normalized Grad-CAM map for a selected target layer."""

    def __init__(self, model, target_layer):
        self.model, self.activations, self.gradients = model, None, None
        self.handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output):
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image: torch.Tensor, class_index: int | None = None) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        class_index = int(logits.argmax(1)[0]) if class_index is None else class_index
        logits[:, class_index].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        return cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    def close(self):
        for handle in self.handles:
            handle.remove()
