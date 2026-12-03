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
