"""Device selection, batch placement and timing helpers for Lesson 7."""

import time

import torch


def available_devices():
    """Return {"cpu", "cuda", "mps"} -> whether this PyTorch installation can use it."""
    return {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }


def select_device(choice="auto", available=None):
    """Return a torch.device for "auto", "cpu", "cuda" or "mps".

    "auto" prefers CUDA, then MPS, then CPU. An unavailable choice raises ValueError.
    """
    available = available_devices() if available is None else available
    if choice == "auto":
        choice = next(name for name in ("cuda", "mps", "cpu") if available.get(name, False))
    if not available.get(choice, False):
        raise ValueError(f"Choose an available backend: {available}")
    return torch.device(choice)


def move_batch(batch, device):
    """Return every tensor of `batch` on `device`, in the same order."""
    return tuple(tensor.to(device) for tensor in batch)


@torch.no_grad()
def predict_on_cpu(model, weather, attributes):
    """Run inference on the model's own device and return the prediction on CPU."""
    device = next(model.parameters()).device
    model.eval()
    return model(weather.to(device), attributes.to(device)).cpu()


def synchronize(device):
    """Wait for queued work on an accelerator, so a timer measures finished work."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_call(function, device, repeats=5):
    """Return the median seconds per call of `function()`, after one warm-up call."""
    function()
    synchronize(device)
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        synchronize(device)
        seconds.append(time.perf_counter() - start)
    return sorted(seconds)[len(seconds) // 2]
