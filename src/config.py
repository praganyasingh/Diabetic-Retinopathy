"""
Central configuration. Every other module imports from here instead of
hardcoding paths/sizes, so training and inference can never drift out of
sync with each other (a real bug in a lot of student projects: the training
script uses one image size and the inference script uses another).
"""

import os

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "trained")
MODEL_PATH = os.path.join(MODEL_DIR, "dr_model_best.pth")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
HEATMAP_DIR = os.path.join(OUTPUT_DIR, "heatmaps")
LESION_OVERLAY_DIR = os.path.join(OUTPUT_DIR, "lesion_overlay")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "backend", "uploads")

ANALYTICS_DB_PATH = os.path.join(PROJECT_ROOT, "data", "analytics.db")

for d in [MODEL_DIR, HEATMAP_DIR, LESION_OVERLAY_DIR, REPORT_DIR, UPLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------
# Model / image settings
# ---------------------------------------------------------------------
IMG_SIZE = 224  # EfficientNet-B0's native input size
NUM_CLASSES = 2

CLASS_NAMES = ["Not Referable", "Referable DR"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# In this dataset, label 1 = referable diabetic retinopathy (moderate-or-worse
# on the ICDR scale, i.e. needs an ophthalmologist) and 0 = not referable
# (no DR or mild DR, routine annual screening is enough). This binary framing
# — rather than the full 5-grade scale — is what the underlying dataset
# provides, and it also matches how a lot of real deployed DR screening tools
# work: the actual decision a health worker needs is "refer or don't", not
# the finer-grained stage. See README.md for why this project uses it.
REFERABLE_GRADES = {1}

# ---------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 42

# ---------------------------------------------------------------------
# Image quality gate thresholds (tuned loosely — adjust after looking at
# a batch of your own rural/field images; see quality_check.py)
# ---------------------------------------------------------------------
BLUR_VARIANCE_THRESHOLD = 60.0   # below this, image is considered too blurry
DARK_MEAN_THRESHOLD = 40.0       # below this mean brightness (0-255), too dark
BRIGHT_MEAN_THRESHOLD = 210.0    # above this, likely overexposed / glare
