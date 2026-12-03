"""
Preprocessing steps for retinal fundus images.

IMPORTANT: these exact same functions are used both when preparing the
training dataset (scripts/prepare_presplit_dataset.py) and at inference time
(src/inference.py). If those two ever preprocess images differently, the
model sees a different data distribution at inference than it was trained
on, which silently tanks accuracy. Don't duplicate this logic elsewhere —
import from here.
"""

import cv2
import numpy as np


def downsize_if_large(img_bgr: np.ndarray, max_dim: int = 800) -> np.ndarray:
    """EyePACS images can be several thousand pixels on a side (much larger
    than most other datasets), which makes border-cropping and CLAHE needlessly
    slow when everything gets resized down to IMG_SIZE (224) at the end
    anyway. Shrinks early if the longer side exceeds max_dim; a no-op for
    images already smaller than that."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img_bgr
    scale = max_dim / longest
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(img_bgr, new_size, interpolation=cv2.INTER_AREA)


def crop_black_borders(img_bgr: np.ndarray, tol: int = 7) -> np.ndarray:
    """Fundus photos usually sit inside a black square/circle. Crop it away
    so the retina fills the frame, which matters a lot for a 224x224 resize."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > tol

    if mask.sum() == 0:
        return img_bgr  # fully black image — nothing to crop, caller should reject it

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return img_bgr[y0:y1, x0:x1]


def clahe_enhance(img_bgr: np.ndarray) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalization on the L channel
    (LAB color space), which boosts local contrast without blowing out
    color — helps lesions stand out on darker or unevenly lit photos,
    common with handheld/rural fundus cameras."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def ben_graham_normalize(img_bgr: np.ndarray, sigma_frac: float = 10.0) -> np.ndarray:
    """Ben Graham's preprocessing from the original Kaggle DR competition:
    subtract a heavily-blurred version of the image (the local average
    color) and re-center at mid-gray. This flattens uneven illumination
    across the retina and is a well-known trick for this exact task."""
    h, w = img_bgr.shape[:2]
    sigma = max(h, w) / sigma_frac
    blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigma)
    normalized = cv2.addWeighted(img_bgr, 4, blurred, -4, 128)
    return normalized


def preprocess_image(img_bgr: np.ndarray, size: int, apply_ben_graham: bool = True) -> np.ndarray:
    """Full pipeline: crop borders -> CLAHE -> (optional) Ben Graham norm -> resize.
    Returns a BGR uint8 image of shape (size, size, 3), ready for the
    torchvision transforms (ToTensor + Normalize) applied on top of this.
    """
    img = crop_black_borders(img_bgr)
    img = clahe_enhance(img)
    if apply_ben_graham:
        img = ben_graham_normalize(img)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def load_and_preprocess(path: str, size: int, apply_ben_graham: bool = True) -> np.ndarray:
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return preprocess_image(img_bgr, size, apply_ben_graham)
