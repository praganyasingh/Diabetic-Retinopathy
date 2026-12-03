"""
Prepares data/processed/test/{0,1} from Messidor, used as this project's
real held-out TEST set — deliberately a different dataset from training
(EyePACS-derived), so the reported test metrics reflect a different
hospital, camera and patient population instead of just a same-provider
train/test split. That's a much more honest check of whether the model
generalizes, which matters a lot for a tool meant for a rural clinic whose
camera and patients won't look like EyePACS's either.

Messidor publishes its own 0-3 DR grading (not the EyePACS 0-4 scale):
    R0 - no DR
    R1 - mild (microaneurysms only)
    R2 - moderate (more than microaneurysms, less than severe)
    R3 - severe (extensive hemorrhages / venous beading / IRMA)
This script converts that to this project's binary "referable" label the
same way the rest of the project does: referable = moderate-or-worse,
i.e. grade >= --referable-min-grade (default 2). That default follows the
threshold used in the DR screening literature this project's binary
framing is itself based on (e.g. Gulshan et al. 2016, JAMA) — "referable"
meaning an ophthalmologist needs to look at it, not just routine annual
screening. Pass --referable-min-grade 1 if you'd rather match "any DR" as
referable instead.

Messidor's own metadata files vary by mirror/release (an .xls per image
subset, a combined .csv, sometimes named "Annotation" or "Diagnosis"), and
you may need to point this script at your actual file and column names —
it does NOT assume a fixed schema the way prepare_presplit_dataset.py can,
since this project's own CSVs already had a known shape. Re-run with
--list-columns if your Messidor file's columns don't match the defaults
below and the script stops asking you to confirm them.

Usage (adjust column names to what your Messidor CSV actually has):
    python scripts/prepare_messidor_test.py \\
        --csv data/raw/messidor/messidor_data.csv \\
        --images data/raw/messidor/images \\
        --id-col image_id --grade-col adjudicated_dr_grade --ext .tif
"""

import argparse
import os
import cv2
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import preprocess_image, downsize_if_large
from src.quality_check import check_image_quality
from src.config import DATA_PROCESSED_DIR, IMG_SIZE
from src.patient_id import strip_known_extension

# Common column-name variants seen across Messidor mirrors/releases, tried
# in order if the user doesn't pass --id-col/--grade-col explicitly.
CANDIDATE_ID_COLS = ["id_code", "image_id", "Image name", "image", "name", "filename"]
CANDIDATE_GRADE_COLS = [
    "adjudicated_dr_grade", "diagnosis", "Retinopathy grade",
    "retinopathy_grade", "dr_grade", "grade",
]


def autodetect_column(df, candidates, kind):
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if c.strip() in candidates:
            return c.strip() if c.strip() in df.columns else c
    raise SystemExit(
        f"\nCouldn't auto-detect the {kind} column. Your CSV has columns: "
        f"{list(df.columns)}\nPass it explicitly, e.g. "
        f"--{'id-col' if kind == 'id' else 'grade-col'} <column name>.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="Messidor labels/metadata CSV")
    parser.add_argument("--images", required=True, help="Folder containing the Messidor images")
    parser.add_argument("--id-col", default=None, help="Column with the image filename/id. Auto-detected if omitted.")
    parser.add_argument("--grade-col", default=None, help="Column with the 0-3 DR grade. Auto-detected if omitted.")
    parser.add_argument("--ext", default=".tif", help="Image extension if --id-col values don't already include one (Messidor is commonly .tif).")
    parser.add_argument("--referable-min-grade", type=int, default=2,
                         help="Messidor grade >= this is labeled referable (1). Default 2 = moderate-or-worse.")
    parser.add_argument("--skip-bad-quality", action="store_true", default=True)
    parser.add_argument("--no-skip-bad-quality", dest="skip_bad_quality", action="store_false")
    parser.add_argument("--list-columns", action="store_true", help="Print the CSV's columns and first rows, then exit — use this first if you're not sure of the column names.")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.list_columns:
        print(f"Columns in {args.csv}:")
        print(list(df.columns))
        print("\nFirst 5 rows:")
        print(df.head())
        return

    id_col = args.id_col or autodetect_column(df, CANDIDATE_ID_COLS, "id")
    grade_col = args.grade_col or autodetect_column(df, CANDIDATE_GRADE_COLS, "grade")
    print(f"Using id column '{id_col}' and grade column '{grade_col}'. "
          f"(Re-run with --list-columns if these look wrong.)")

    df = df.dropna(subset=[id_col, grade_col])
    df[grade_col] = df[grade_col].astype(int)
    df["_referable"] = (df[grade_col] >= args.referable_min_grade).astype(int)

    print(f"{len(df)} images. Grade distribution: {df[grade_col].value_counts().sort_index().to_dict()}")
    print(f"Binary (referable >= grade {args.referable_min_grade}): {df['_referable'].value_counts().to_dict()}")

    out_root = os.path.join(DATA_PROCESSED_DIR, "test")
    skipped_unreadable = 0
    skipped_missing = 0
    first_missing = None
    skipped_bad_quality = 0
    written = 0

    for _, row in tqdm(df.iterrows(), total=len(df)):
        image_id = str(row[id_col])
        label = int(row["_referable"])

        src_path = os.path.join(args.images, image_id)
        if not os.path.exists(src_path):
            src_path = os.path.join(args.images, image_id + args.ext)
            if not os.path.exists(src_path):
                skipped_missing += 1
                first_missing = first_missing or os.path.join(args.images, image_id + args.ext)
                continue

        out_dir = os.path.join(out_root, str(label))
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, strip_known_extension(image_id) + ".png")

        if os.path.exists(out_path):
            written += 1
            continue

        img_bgr = cv2.imread(src_path)
        if img_bgr is None:
            skipped_unreadable += 1
            continue

        img_bgr = downsize_if_large(img_bgr)

        if args.skip_bad_quality:
            quality = check_image_quality(img_bgr)
            if not quality["passed"]:
                skipped_bad_quality += 1
                continue

        processed = preprocess_image(img_bgr, IMG_SIZE)
        cv2.imwrite(out_path, processed)
        written += 1

    print(f"\nWrote {written} images to {out_root}, skipped {skipped_missing} not found, "
          f"{skipped_unreadable} unreadable, {skipped_bad_quality} failed quality gate.")
    if skipped_missing and first_missing:
        print(f"\nImage files not found, e.g. {first_missing}\n"
              f"Check that --images points at the right folder and that --ext matches your files (.png, .jpg, .tif ...).")
    for cls in sorted(os.listdir(out_root)) if os.path.isdir(out_root) else []:
        cls_dir = os.path.join(out_root, cls)
        if os.path.isdir(cls_dir):
            print(f"  test/{cls}: {len(os.listdir(cls_dir))}")

    print("\nRun `python -m src.evaluate` next to score the trained model "
          "against this Messidor-based test set.")


if __name__ == "__main__":
    main()
