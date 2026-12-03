"""
Evaluation script — run this on your held-out test set, and ideally again
on a completely different dataset (this project trains on EyePACS and
evaluates on Messidor) to get an honest estimate of how the model will behave on
images it wasn't tuned on. That's the number worth reporting, not
validation accuracy.

Usage:
    python -m src.evaluate
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, cohen_kappa_score

from src.config import MODEL_PATH, CLASS_NAMES, NUM_CLASSES, REFERABLE_GRADES
from src.dataset import get_dataloaders
from src.model import get_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    _, _, test_loader = get_dataloaders()

    model = get_model(pretrained=False).to(DEVICE)
    # weights_only=True: we trust this checkpoint (it's our own), and this
    # silences a FutureWarning from newer PyTorch about torch.load's default
    # changing. Harmless either way, just noisy without it.
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    all_class_ids = list(range(NUM_CLASSES))
    present_classes = sorted(set(all_labels.tolist()) | set(all_preds.tolist()))
    missing = [CLASS_NAMES[c] for c in all_class_ids if c not in present_classes]
    if missing:
        print(
            f"NOTE: {', '.join(missing)} did not appear in the test set at all "
            f"(0 true examples and 0 predictions). This usually means your test "
            f"split is too small, or --max-per-class was applied unevenly. The "
            f"report below still lists all 5 classes, with 0 support for these."
        )

    print("\nConfusion matrix (rows = true, cols = predicted, in class order "
          f"{CLASS_NAMES}):")
    # labels=all_class_ids forces a full 5x5 matrix even if some classes are
    # missing from this particular test set, instead of shrinking to however
    # many classes happen to be present (which is what crashed before).
    print(confusion_matrix(all_labels, all_preds, labels=all_class_ids))

    print("\nClassification report:")
    print(classification_report(
        all_labels, all_preds,
        labels=all_class_ids, target_names=CLASS_NAMES,
        zero_division=0,  # a missing class would otherwise print a divide-by-zero warning
    ))

    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    print(f"Quadratic Weighted Kappa: {kappa:.4f}")

    # Referable DR (grade >= 2) sensitivity and specificity — the clinical
    # decision that actually matters for a screening tool.
    true_referable = np.isin(all_labels, list(REFERABLE_GRADES))
    pred_referable = np.isin(all_preds, list(REFERABLE_GRADES))

    tp = (true_referable & pred_referable).sum()
    fn = (true_referable & ~pred_referable).sum()
    tn = (~true_referable & ~pred_referable).sum()
    fp = (~true_referable & pred_referable).sum()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    print(f"\nReferable DR (grade >= 2) sensitivity: {sensitivity:.3f}")
    print(f"Referable DR (grade >= 2) specificity: {specificity:.3f}")


if __name__ == "__main__":
    main()
