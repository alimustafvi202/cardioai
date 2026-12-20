"""ECG explainability utilities."""

import numpy as np
import torch


def grad_cam_1d(model, sample, target_class=None):
    """Generate a 1D Grad-CAM map for the final convolutional block."""
    model.eval()
    activations = None
    gradients = None

    def forward_hook(_, __, output):
        nonlocal activations
        activations = output

    def backward_hook(_, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    target = model.features[-1]
    handle_f = target.register_forward_hook(forward_hook)
    handle_b = target.register_full_backward_hook(backward_hook)
    sample = sample.detach().clone().unsqueeze(0).requires_grad_(True)
    if sample.ndim == 2:
        sample = sample.unsqueeze(1)
    logits = model(sample)
    if target_class is None:
        target_class = logits.argmax(1).item()
    logits[0, target_class].backward()
    weights = gradients.mean(dim=-1, keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1)).squeeze(0)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    handle_f.remove()
    handle_b.remove()
    return cam.detach().cpu().numpy(), logits.detach().cpu().numpy()[0]


def integrated_gradients(model, sample, target_class, baseline=None, steps=50):
    """Integrated Gradients implementation using a documented baseline."""
    sample = sample.detach().clone()
    if baseline is None:
        baseline = torch.zeros_like(sample)
    baseline = baseline.detach().clone()
    scaled = baseline + (sample - baseline).unsqueeze(0) * torch.linspace(
        0.0, 1.0, steps + 1, device=sample.device)[1:, None]
    scaled.requires_grad_(True)
    model.zero_grad()
    logits = model(scaled)
    logits[:, target_class].sum().backward()
    gradients = scaled.grad
    attribution = (sample - baseline) * gradients.mean(dim=0)
    if attribution.ndim == 2:
        attribution = attribution.squeeze(0)
    return attribution.detach().cpu().numpy()
