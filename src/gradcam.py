"""
Grad-CAM: highlights which regions of the retina most influenced the
model's prediction, by backpropagating the predicted class score to the
last convolutional layer and weighting its activation maps by their
gradients (Selvaraju et al., 2017).

This is the one explanation method in this project that's a real,
published, widely-validated technique — if you add more explanation
overlays later, validate them against IDRiD's pixel-level lesion masks
before showing them as "lesion detection," or label them clearly as
unvalidated heuristics (see build_lesion_candidate_overlay below).
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.model import get_target_layer


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or get_target_layer(model)
        self.activations = None
        self.gradients = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """input_tensor: shape (1, 3, H, W), already normalized."""
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        score = output[0, class_idx]
        score.backward()

        # Global-average-pool the gradients to get per-channel importance weights.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return cam, class_idx, probs


def overlay_heatmap(original_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    h, w = original_bgr.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap, alpha, original_bgr, 1 - alpha, 0)
    return overlay


def build_lesion_candidate_overlay(original_bgr: np.ndarray) -> np.ndarray:
    """Circles bright, high-contrast blobs (candidate exudates/glare) using
    plain CLAHE + thresholding — a fast heuristic, NOT a trained lesion
    detector. It has not been validated against ground-truth lesion masks,
    and it will also pick up the optic disc and camera glare. Show it as
    "possible bright regions", never claim it finds hemorrhages or
    microaneurysms (those are dark, not bright, and this method can't see
    them at all). For a real validated version, train a segmentation model
    on IDRiD's pixel-level lesion masks instead."""
    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    _, thresh = cv2.threshold(enhanced, 220, 255, cv2.THRESH_BINARY)
    thresh = cv2.medianBlur(thresh, 5)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = original_bgr.copy()
    for c in contours:
        if cv2.contourArea(c) > 15:
            (x, y), radius = cv2.minEnclosingCircle(c)
            cv2.circle(overlay, (int(x), int(y)), int(radius) + 2, (0, 255, 255), 2)

    return overlay
