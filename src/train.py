"""
Training script.

Key choices that matter for this specific task, not just boilerplate:
  - Checkpoints are selected by validation Quadratic Weighted Kappa (QWK),
    not accuracy. This project's classifier is binary (referable / not
    referable — see config.py), so QWK here is mathematically equivalent to
    standard Cohen's Kappa; it's kept as QWK rather than switched to plain
    accuracy because kappa correctly discounts the accuracy you'd get for
    free just by always predicting the majority class ("Not Referable"),
    which plain accuracy doesn't.
  - The dataloader already oversamples rare classes (see src/dataset.py),
    so plain CrossEntropyLoss is fine here.
  - Referable-DR sensitivity (grade >= 2) is logged every epoch alongside
    kappa, because that's the number a clinician actually cares about: of
    the patients who need a referral, how many did we catch?

Run from the project root:
    python -m src.train
"""

import os
import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

from src.config import MODEL_PATH, EPOCHS, LEARNING_RATE, WEIGHT_DECAY, SEED, REFERABLE_GRADES
from src.dataset import get_dataloaders
from src.model import get_model

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def referable_sensitivity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Of the patients who truly need referral (grade >= 2), what fraction
    did the model also flag as grade >= 2? Missing these is the costly
    error in a screening tool."""
    true_referable = np.isin(y_true, list(REFERABLE_GRADES))
    if true_referable.sum() == 0:
        return float("nan")
    pred_referable = np.isin(y_pred, list(REFERABLE_GRADES))
    caught = (true_referable & pred_referable).sum()
    return caught / true_referable.sum()


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        loop = tqdm(loader, desc="Train" if is_train else "Val", leave=False)
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader.dataset)
    kappa = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    sens = referable_sensitivity(np.array(all_labels), np.array(all_preds))
    return avg_loss, kappa, sens


def main():
    print(f"Device: {DEVICE}")

    train_loader, val_loader, _ = get_dataloaders()

    model = get_model(pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_kappa = -1.0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_kappa, train_sens = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_kappa, val_sens = run_epoch(model, val_loader, criterion)

        scheduler.step()

        print(f"Train  loss={train_loss:.3f}  QWK={train_kappa:.3f}  referable-sens={train_sens:.3f}")
        print(f"Val    loss={val_loss:.3f}  QWK={val_kappa:.3f}  referable-sens={val_sens:.3f}")

        if val_kappa > best_kappa:
            best_kappa = val_kappa
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"New best model saved (val QWK={val_kappa:.3f}) -> {MODEL_PATH}")

    print(f"\nTraining complete. Best validation QWK: {best_kappa:.3f}")


if __name__ == "__main__":
    main()
