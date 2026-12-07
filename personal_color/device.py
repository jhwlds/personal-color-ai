"""Pick CPU or Apple MPS for PyTorch."""

import torch


def get_torch_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    return str(device)