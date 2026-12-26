"""Common default device. Set VIRT_KNOCK_DEVICE before importing the package."""
import os

import torch


def select_device(value):
    value = value.strip().lower()
    if value in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Expected cpu, cuda or cuda:N")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise RuntimeError(f"Requested device {device} is unavailable")
    return device


DEVICE = select_device(os.environ.get("VIRT_KNOCK_DEVICE", "auto"))
