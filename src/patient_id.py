"""
Shared patient-identity helpers used by every dataset-prep script, so the
grouping logic (and its bugs/fixes) lives in exactly one place instead of
being copy-pasted and drifting out of sync.

Why this exists: EyePACS-style filenames encode a patient id plus which eye
("16_left.jpeg", "16_right.jpeg"), and a few real-world mirrors complicate
that in ways a naive split would get wrong:

  - A stray extra dot before the extension ("eyepacs_0_1000_left..jpg").
  - Offline-augmented copies with an extra suffix AFTER the eye marker
    ("eyepacs_3_level_3_10153_left_shear0.jpg" — the oversampled minority
    classes in this dataset are shear-augmented, and the augmented copy's
    filename keeps "_left"/"_right" in the middle of the stem, not at the
    end).
  - A source-marker prefix on some ids, e.g. this dataset's test.csv uses
    "X_"/"Y_" prefixes to tag where each row originally came from.

A naive `stem.endswith("_left")` check only catches the first case. For the
second case ("..._left_shear0.jpg") it silently fails to match at all, so
each augmented image would be treated as its OWN patient instead of being
grouped with its un-augmented sibling — which defeats the entire point of
patient-grouped splitting for exactly the images (the oversampled minority
/ referable class) where leakage matters most. Matching "_left"/"_right"
with a regex ANYWHERE in the stem (not just at the end) and cutting
everything from that point on fixes this.
"""

import os
import re

_EYE_MARKER = re.compile(r"(_left|_right)")
_SOURCE_PREFIX = re.compile(r"^[A-Za-z]_")  # e.g. "X_", "Y_" in test.csv


def strip_known_extension(image_id: str) -> str:
    """Strips a trailing extension (and any stray extra dot before it)
    without touching _left/_right or anything else. Used to build clean
    output filenames."""
    stem = str(image_id)
    while True:
        root, ext = os.path.splitext(stem)
        if ext and root:
            stem = root
        else:
            break
    return stem


def extract_patient_id(image_id: str, strip_source_prefix: bool = False) -> str:
    """'16_left' -> '16', '16_right' -> '16'.

    Handles ids that already include a file extension, a stray extra dot
    before it, and an augmentation suffix after the eye marker (see module
    docstring). Anything without an eye marker (ids that are already one
    image per patient) is returned unchanged, so it becomes its own
    group.

    strip_source_prefix: when True, also drops a leading single-letter
    source tag like "X_"/"Y_" (seen in this dataset's test.csv) before
    matching, so e.g. "X_eyepacs_0_2356_left..jpg" and a differently-tagged
    copy of the same patient still group together. Off by default so
    train/val splits that don't use such prefixes aren't affected.
    """
    stem = strip_known_extension(image_id)
    if strip_source_prefix:
        stem = _SOURCE_PREFIX.sub("", stem)
    match = _EYE_MARKER.search(stem)
    if match:
        return stem[: match.start()]
    return stem
