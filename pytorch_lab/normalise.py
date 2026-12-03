"""Training-split scaling statistics, stored as plain tensors so they can travel in a checkpoint."""


def fit_stats(values, dims):
    """Return {"mean", "std"} of `values` over `dims`, keeping those axes with length one.

    Fit on the training split only. For dynamic inputs (HRU, day, feature) use dims=(0, 1),
    which gives statistics of shape (1, 1, feature). For static inputs (HRU, feature) use dims=(0,).
    """
    mean = values.mean(dim=dims, keepdim=True)
    std = values.std(dim=dims, keepdim=True).clamp_min(1e-6)
    return {"mean": mean, "std": std}


def apply_stats(values, stats):
    """Scale `values` to zero mean and unit variance with statistics from the training split."""
    return (values - stats["mean"]) / stats["std"]


def invert_stats(values, stats):
    """Undo `apply_stats` to return values in physical units."""
    return values * stats["std"] + stats["mean"]
