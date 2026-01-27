# Wrapper for APAN_Final.ipynb to allow import of Mode12Loss, BINARY_KEYS, MULTI_KEYS from Python code

from nbformat import read
import os
import sys
import types
import torch
import torch.nn as nn

# --- Copy-paste the relevant code from the notebook here ---
# (This is a minimal bridge; for full features, refactor notebook to .py)

BINARY_KEYS = [
    "gender", "hair", "sleeve", "down_length", "lower_type",
    "hat", "backpack", "bag", "handbag"
]
MULTI_KEYS = {
    "age": 4,
    "upper_color": 8,
    "lower_color": 9
}

class Mode12Loss(nn.Module):
    def __init__(self, binary_weight: float = 1.0, multi_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.ce = nn.CrossEntropyLoss()
        self.binary_weight = float(binary_weight)
        self.multi_weight = float(multi_weight)

    def forward(self, outputs, targets):
        loss_dict = {}
        total = 0.0
        # Binary losses
        bin_total = 0.0
        for k in BINARY_KEYS:
            l = self.bce(outputs[k], targets[k])
            loss_dict[f"loss_{k}"] = float(l.detach().cpu())
            bin_total = bin_total + l
        bin_total = bin_total / len(BINARY_KEYS)
        total = total + self.binary_weight * bin_total
        loss_dict["loss_binary_mean"] = float(bin_total.detach().cpu())
        # Multiclass losses
        multi_total = 0.0
        for k, num_classes in MULTI_KEYS.items():
            l = self.ce(outputs[k], targets[k])
            loss_dict[f"loss_{k}"] = float(l.detach().cpu())
            multi_total = multi_total + l
        multi_total = multi_total / len(MULTI_KEYS)
        total = total + self.multi_weight * multi_total
        loss_dict["loss_multi_mean"] = float(multi_total.detach().cpu())
        loss_dict["loss_total"] = float(total.detach().cpu())
        return total, loss_dict
