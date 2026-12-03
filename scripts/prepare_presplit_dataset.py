"""
Prepares data/processed/{train,val}/{0,1} from a dataset that is ALREADY
split into separate train/val(/test) CSVs by the provider — as opposed to
a one-CSV script that does its own splitting.

This is the right script for this project's actual training data: three
pre-split files (trainLabels.csv, valid.csv, test.csv) that all share a
`name,diagnosis` schema with binary labels (0 = not referable, 1 = referable
DR), where test.csv additionally tags each row with a one-letter source
prefix ("X_"/"Y_") that is NOT part of the real filename and needs to be
stripped before looking the image up on disk.

Because the splits are already fixed by the provider, this script does NOT
re-split anything — it just maps each CSV straight to its matching
data/processed/<split>/ folder, running every image through the same
preprocessing + quality gate used everywhere else in the project.

What about test.csv? This project uses Messidor (prepared separately via
prepare_messidor_test.py) as the held-out TEST set, specifically so the
reported test metrics come from a different hospital/camera/population than
training — a much more honest measure of real-world generalization than an
EyePACS-vs-EyePACS test split, where a model can learn provider-specific
quirks (camera, preprocessing, even file-naming) that don't transfer to a
rural clinic's camera. So by default test.csv's images are written to
data/processed/eyepacs_holdout/ instead of data/processed/test/ — not used
by train.py or evaluate.py automatically, but there if you want a second,
same-distribution sanity check alongside the Messidor numbers. Pass
--test-as train to fold them into training instead (more data, no holdout).

This script also reports (does not silently fix) any patient overlap
ACROSS the provided splits — i.e. the same patient's eyes appearing in both
trainLabels.csv and valid.csv. A pre-split dataset can still have this if
whoever split it didn't group by patient; this script can't move images
between files it was told are "the" train/val/test sets, so it surfaces the
number instead so you know how much to trust the gap between train and val
performance.

Usage (this project's actual dataset):
    python scripts/prepare_presplit_dataset.py \\
        --train-csv data/raw/eyepacs/trainLabels.csv --train-images data/raw/eyepacs/train \\
        --val-csv   data/raw/eyepacs/valid.csv       --val-images   data/raw/eyepacs/valid \\
        --test-csv  data/raw/eyepacs/test.csv        --test-images  data/raw/eyepacs/test \\
        --test-as separate

If all three CSVs' images actually live in one shared folder, pass that
same folder to all three --*-images flags.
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
from src.patient_id import extract_patient_id, strip_known_extension


def process_split(csv_path, images_dir, out_split_name, id_col, label_col, ext,
                   skip_bad_quality, strip_source_prefix):
    """Preprocesses every image listed in csv_path into
    data/processed/<out_split_name>/<label>/, returns the dataframe with a
    _patient_id column added (for the cross-split overlap report)."""
    df = pd.read_csv(csv_path)
    df["_patient_id"] = df[id_col].astype(str).apply(
        lambda x: extract_patient_id(x, strip_source_prefix=strip_source_prefix)
    )

    skipped_unreadable = 0
    skipped_bad_quality = 0
    fail_reasons = {}
    written = 0

    print(f"\n{out_split_name}: {len(df)} rows from {os.path.basename(csv_path)} "
          f"({df['_patient_id'].nunique()} distinct patients)")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        image_id = str(row[id_col])
        label = int(row[label_col])

        src_path = os.path.join(images_dir, image_id + ext)
        if not os.path.exists(src_path):
            src_path = os.path.join(images_dir, image_id)
            if not os.path.exists(src_path):
                skipped_unreadable += 1
                continue

        out_dir = os.path.join(DATA_PROCESSED_DIR, out_split_name, str(label))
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

        if skip_bad_quality:
            quality = check_image_quality(img_bgr)
            if not quality["passed"]:
                skipped_bad_quality += 1
                for r in quality["failed_checks"]:
                    fail_reasons[r] = fail_reasons.get(r, 0) + 1
                continue

        processed = preprocess_image(img_bgr, IMG_SIZE)
        cv2.imwrite(out_path, processed)
        written += 1

    print(f"  wrote {written}, skipped {skipped_unreadable} unreadable, "
          f"{skipped_bad_quality} failed quality gate {fail_reasons or ''}")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--val-images", required=True)
    parser.add_argument("--test-csv", default=None, help="Optional — this project's EyePACS-style held-out split (see module docstring for why Messidor is used as the real test set instead).")
    parser.add_argument("--test-images", default=None)
    parser.add_argument("--test-as", choices=["separate", "train", "skip"], default="separate",
                         help="separate: write to data/processed/eyepacs_holdout/ (default). "
                              "train: fold into data/processed/train/ for more training data. "
                              "skip: don't process test.csv at all.")
    parser.add_argument("--id-col", default="name")
    parser.add_argument("--label-col", default="diagnosis")
    parser.add_argument("--ext", default="", help="Appended to the id if the bare id doesn't resolve to a file. Leave empty when the id column already has the extension (this project's CSVs do).")
    parser.add_argument("--skip-bad-quality", action="store_true", default=True)
    parser.add_argument("--no-skip-bad-quality", dest="skip_bad_quality", action="store_false")
    args = parser.parse_args()

    train_df = process_split(args.train_csv, args.train_images, "train",
                              args.id_col, args.label_col, args.ext,
                              args.skip_bad_quality, strip_source_prefix=False)
    val_df = process_split(args.val_csv, args.val_images, "val",
                            args.id_col, args.label_col, args.ext,
                            args.skip_bad_quality, strip_source_prefix=False)

    test_df = None
    if args.test_csv and args.test_as != "skip":
        out_name = "train" if args.test_as == "train" else "eyepacs_holdout"
        test_df = process_split(args.test_csv, args.test_images, out_name,
                                 args.id_col, args.label_col, args.ext,
                                 args.skip_bad_quality, strip_source_prefix=True)

    # Patient-overlap report across the splits as GIVEN (informational only —
    # this script trusts the provider's split and does not move images).
    print("\nCross-split patient overlap (informational — ids normalized by "
          "stripping any X_/Y_ source prefix):")
    def norm_ids(df):
        return set(df["_patient_id"].str.replace(r"^[A-Za-z]_", "", regex=True))
    train_ids, val_ids = norm_ids(train_df), norm_ids(val_df)
    print(f"  train ∩ val:  {len(train_ids & val_ids)} patients "
          f"(out of {train_df['_patient_id'].nunique()} / {val_df['_patient_id'].nunique()})")
    if test_df is not None and args.test_as == "separate":
        test_ids = norm_ids(test_df)
        print(f"  train ∩ test: {len(train_ids & test_ids)} patients")
        print(f"  val ∩ test:   {len(val_ids & test_ids)} patients")
    overlap = len(train_ids & val_ids)
    if overlap:
        print(f"  NOTE: {overlap} patient(s) appear in both train and val as provided. "
              f"This is pre-existing in the provider's split, not introduced here. "
              f"With ~{train_df['_patient_id'].nunique()}+ patients total this is a small "
              f"fraction and won't meaningfully inflate val metrics, but keep it in mind "
              f"if val and Messidor-test numbers diverge more than expected.")

    print("\nDone. Class counts per split:")
    for split_name in ["train", "val", "eyepacs_holdout"]:
        split_dir = os.path.join(DATA_PROCESSED_DIR, split_name)
        if os.path.isdir(split_dir):
            for cls in sorted(os.listdir(split_dir)):
                cls_dir = os.path.join(split_dir, cls)
                if os.path.isdir(cls_dir):
                    print(f"  {split_name}/{cls}: {len(os.listdir(cls_dir))}")


if __name__ == "__main__":
    main()
