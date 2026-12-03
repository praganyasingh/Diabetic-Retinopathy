"""
Prepares data/processed/test/{0,1} from a dataset that is organised as
folders of images instead of a CSV — e.g. the Kaggle dataset
"binary-classification-data-aptos-and-messidor", whose images sit in
class_0 / class_1 folders (possibly inside train/val/test subfolders).

The script walks everything under --root, treats every image whose parent
folder is named class_0 / class_1 (or 0 / 1) as that label, and writes it
through the same preprocessing + quality gate used for the training data.
Ignore any train/val/test subfolders: ALL images found are used as the test
set, since none of this data is used for training.

IMPORTANT: this dataset mixes APTOS and Messidor images, so it is a
"different sources than EyePACS" test, not a Messidor-only one. Also confirm
on the dataset's Kaggle page what class_1 means (it should be the
referable / DR-present side) before trusting the sensitivity numbers.

Usage:
    python scripts/prepare_folder_test.py --root data/raw/aptos_messidor
"""

import argparse
import os
import cv2
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import preprocess_image, downsize_if_large
from src.quality_check import check_image_quality
from src.config import DATA_PROCESSED_DIR, IMG_SIZE

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
LABELS = {"class_0": 0, "class_1": 1, "0": 0, "1": 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Folder containing the class_0 / class_1 image folders (any depth)")
    ap.add_argument("--no-skip-bad-quality", dest="skip_bad_quality", action="store_false")
    args = ap.parse_args()

    items = []
    for dirpath, _, files in os.walk(args.root):
        label = LABELS.get(os.path.basename(dirpath).lower())
        if label is None:
            continue
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                items.append((os.path.join(dirpath, f), label))

    if not items:
        raise SystemExit(f"No images found under class_0/class_1 folders in {args.root}. "
                         f"Run `dir {args.root}` and check the folder names.")
    print(f"Found {len(items)} images: " + ", ".join(
        f"class_{l}={sum(1 for _, x in items if x == l)}" for l in (0, 1)))

    out_root = os.path.join(DATA_PROCESSED_DIR, "test")
    written = unreadable = bad_quality = 0
    for i, (path, label) in enumerate(tqdm(items)):
        out_dir = os.path.join(out_root, str(label))
        os.makedirs(out_dir, exist_ok=True)
        # index prefix keeps names unique when different subfolders reuse filenames
        out_path = os.path.join(out_dir, f"{i}_{os.path.splitext(os.path.basename(path))[0]}.png")
        if os.path.exists(out_path):
            written += 1
            continue
        img = cv2.imread(path)
        if img is None:
            unreadable += 1
            continue
        img = downsize_if_large(img)
        if args.skip_bad_quality and not check_image_quality(img)["passed"]:
            bad_quality += 1
            continue
        cv2.imwrite(out_path, preprocess_image(img, IMG_SIZE))
        written += 1

    print(f"\nWrote {written} images to {out_root}; {unreadable} unreadable, {bad_quality} failed quality gate.")
    for cls in sorted(os.listdir(out_root)):
        print(f"  test/{cls}: {len(os.listdir(os.path.join(out_root, cls)))}")
    print("\nNext: python -m src.evaluate")


if __name__ == "__main__":
    main()
