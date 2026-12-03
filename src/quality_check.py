"""
Image quality gate.

In a rural screening setting, a meaningful fraction of photos will be
blurry, poorly lit, or glare-affected (handheld cameras, non-mydriatic
capture, unpracticed operators). Running a DR model on an unusable photo
and reporting a confident grade is worse than useless — it's actively
misleading. This module gives a fast, explainable pass/fail before the
image ever reaches the model.
"""

import cv2
import numpy as np

from src.config import BLUR_VARIANCE_THRESHOLD, DARK_MEAN_THRESHOLD, BRIGHT_MEAN_THRESHOLD


def _laplacian_variance(gray: np.ndarray) -> float:
    """Standard blur metric: the variance of the Laplacian. Sharp images
    have a lot of high-frequency edge content -> high variance. Blurry
    images don't."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def check_image_quality(img_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Fundus photos are a bright circle on a black background. Measuring
    # brightness/blur over the whole frame punishes every photo for its black
    # border (a normal photo can average well below the "too dark" cut-off),
    # so all checks look only at the retina area.
    retina = gray > 15
    retina_fraction = float(retina.mean())
    if retina_fraction < 0.05:  # almost nothing but black
        return {
            "passed": False, "blur_score": 0.0, "mean_brightness": 0.0,
            "glare_fraction": 0.0, "failed_checks": ["dark"],
            "reasons": ["Image is too dark — improve lighting or flash settings."],
        }
    # Erode so the sharp circle edge doesn't count as image detail.
    inner = cv2.erode(retina.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    if inner.sum() < 100:
        inner = retina

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(lap[inner].var())
    mean_brightness = float(gray[retina].mean())
    glare_fraction = float((gray[retina] > 245).mean())

    reasons, failed = [], []
    if blur_score < BLUR_VARIANCE_THRESHOLD:
        failed.append("blurry")
        reasons.append("Image appears blurry — hold the camera steady and refocus.")
    if mean_brightness < DARK_MEAN_THRESHOLD:
        failed.append("dark")
        reasons.append("Image is too dark — improve lighting or flash settings.")
    if mean_brightness > BRIGHT_MEAN_THRESHOLD:
        failed.append("overexposed")
        reasons.append("Image is overexposed — reduce flash intensity or reposition.")
    if glare_fraction > 0.15:
        failed.append("glare")
        reasons.append("Significant glare detected — reposition to avoid reflections.")

    return {
        "passed": len(reasons) == 0,
        "blur_score": round(blur_score, 1),
        "mean_brightness": round(mean_brightness, 1),
        "glare_fraction": round(glare_fraction, 3),
        "failed_checks": failed,
        "reasons": reasons,
    }


def check_image_quality_from_path(path: str) -> dict:
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        return {
            "passed": False,
            "blur_score": None,
            "mean_brightness": None,
            "glare_fraction": None,
            "reasons": ["Could not read this file as an image."],
        }
    return check_image_quality(img_bgr)
