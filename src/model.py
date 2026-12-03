"""
Model definition: EfficientNet-B0 with an ImageNet-pretrained backbone and a
fresh classification head for this project's binary referral decision
(Not Referable vs Referable DR — see config.py for why it's binary).

B0 rather than a bigger EfficientNet on purpose — it runs comfortably on a
laptop CPU, which is the realistic hardware at a rural PHC or screening camp.
If you have GPU budget and want a small accuracy bump, swap in
efficientnet_b3 the same way; nothing else in this project needs to change
except IMG_SIZE in config.py (300 is the usual choice for B3).
"""

import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from src.config import NUM_CLASSES


def get_model(pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, NUM_CLASSES),
    )
    return model


def get_target_layer(model: nn.Module):
    """The last convolutional block — what Grad-CAM hooks into."""
    return model.features[-1]
