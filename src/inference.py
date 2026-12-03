"""
The single function the backend calls: given an image path + patient info,
runs the quality gate, prediction, Grad-CAM, lesion-candidate overlay,
clinical info lookup, and PDF report generation, and returns one dict.

The model is loaded once at import time (not on every request) — reloading
a model from disk per request was one of the slowdowns in the earlier
version of this project.
"""

import os
import cv2
import torch
import numpy as np
from torchvision import transforms

from src.config import (
    MODEL_PATH, IMG_SIZE, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD,
    HEATMAP_DIR, LESION_OVERLAY_DIR, OUTPUT_DIR,
)
from src.model import get_model
from src.gradcam import GradCAM, overlay_heatmap, build_lesion_candidate_overlay
from src.preprocessing import preprocess_image
from src.quality_check import check_image_quality
from src.clinical_info import get_clinical_info, is_referable
from src.report import generate_pdf_report

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

_model = None
_gradcam = None
_model_load_error = None


def _load_model():
    global _model, _gradcam, _model_load_error
    if _model is not None or _model_load_error is not None:
        return
    try:
        model = get_model(pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
        model.eval()
        _model = model
        _gradcam = GradCAM(model)
    except Exception as e:  # noqa: BLE001 — surfaced to the API response, not swallowed
        _model_load_error = str(e)


def run_full_analysis(image_path: str, age: int, gender: str) -> dict:
    """Returns a dict describing everything about this screening. Raises
    ValueError only for unreadable files; a bad-quality photo still returns
    a result dict with passed_quality_check=False and no prediction, so the
    caller can show the reasons to the user instead of a raw error."""

    original_bgr = cv2.imread(image_path)
    if original_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    quality = check_image_quality(original_bgr)

    results = {
        "quality": quality,
        "passed_quality_check": quality["passed"],
    }

    if not quality["passed"]:
        return results  # don't run the model on an unusable image

    _load_model()
    if _model_load_error is not None:
        results["error"] = (
            f"Model weights not found or failed to load ({_model_load_error}). "
            f"Train the model first (see README) or place a checkpoint at {MODEL_PATH}."
        )
        return results

    # ---------------------------------------------------------------
    # Preprocess + predict
    # ---------------------------------------------------------------
    processed_bgr = preprocess_image(original_bgr, IMG_SIZE)
    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    tensor = _transform(processed_rgb).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(False)

    cam, class_idx, probs = _gradcam.generate(tensor)

    prediction = CLASS_NAMES[class_idx]
    confidence = float(probs[class_idx])

    results["prediction"] = prediction
    results["confidence"] = confidence
    results["probabilities"] = {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}

    # ---------------------------------------------------------------
    # Explainability images
    # ---------------------------------------------------------------
    filename = os.path.splitext(os.path.basename(image_path))[0]

    heatmap_img = overlay_heatmap(processed_bgr, cam)
    heatmap_abs_path = os.path.join(HEATMAP_DIR, f"gradcam_{filename}.jpg")
    cv2.imwrite(heatmap_abs_path, heatmap_img)
    # Store the path relative to OUTPUT_DIR (e.g. "heatmaps/gradcam_x.jpg") so the
    # frontend can build a URL as `${API_URL}/outputs/<this path>` — the backend
    # mounts OUTPUT_DIR at /outputs. Keep the absolute path too, for the PDF report.
    results["heatmap_path"] = os.path.relpath(heatmap_abs_path, OUTPUT_DIR)
    _heatmap_abs_path_for_pdf = heatmap_abs_path

    lesion_overlay_img = build_lesion_candidate_overlay(processed_bgr)
    lesion_overlay_abs_path = os.path.join(LESION_OVERLAY_DIR, f"lesions_{filename}.jpg")
    cv2.imwrite(lesion_overlay_abs_path, lesion_overlay_img)
    results["lesion_candidate_overlay_path"] = os.path.relpath(lesion_overlay_abs_path, OUTPUT_DIR)
    results["lesion_overlay_disclaimer"] = (
        "Heuristic bright-region detector, not a validated lesion detector. "
        "Rely on the Grad-CAM heatmap and clinical judgement, not this overlay, for diagnosis."
    )

    # ---------------------------------------------------------------
    # Clinical info
    # ---------------------------------------------------------------
    results["clinical_info"] = get_clinical_info(prediction)
    results["is_referable"] = is_referable(prediction)

    # ---------------------------------------------------------------
    # PDF report
    # ---------------------------------------------------------------
    patient = {"age": age, "gender": gender}
    # Give the PDF generator the absolute heatmap path (it reads the file directly),
    # but keep the relative one in `results` for the frontend's URL building.
    pdf_input_results = dict(results)
    pdf_input_results["heatmap_path"] = _heatmap_abs_path_for_pdf
    report_abs_path = generate_pdf_report(image_path, pdf_input_results, patient)
    results["report_pdf"] = os.path.relpath(report_abs_path, OUTPUT_DIR)
    results["patient"] = patient

    return results
