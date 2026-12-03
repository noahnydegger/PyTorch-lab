"""Save and restore runoff models from Lesson 6, so Lesson 7 and later lessons can reuse them."""

from pathlib import Path

import torch

from pytorch_lab.nn.runoff_lstm import RunoffSequenceModel


def save_checkpoint(checkpoint, path):
    """Write a checkpoint dict (weights, architecture settings, scaling statistics) to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path, device="cpu"):
    """Read a checkpoint dict with tensors placed on `device`. Only plain data and tensors are unpickled."""
    return torch.load(path, map_location=device, weights_only=True)


def restore_model(checkpoint, device="cpu"):
    """Rebuild the model described by `checkpoint`, load its weights, move it to `device`, set evaluation mode."""
    model = RunoffSequenceModel(checkpoint["kind"], checkpoint["width"])
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
