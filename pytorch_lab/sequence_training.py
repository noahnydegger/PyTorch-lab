"""Reference training functions for the runoff project in Lessons 5–7."""

import torch


def scored_errors(predictions, targets, context_days):
    """Return squared errors on scored days, preserving batch and output axes."""
    if predictions.shape != targets.shape or targets.ndim != 3:
        raise ValueError("Expected matching (batch, day, output) tensors.")
    if not 0 <= context_days < targets.shape[1]:
        raise ValueError("Context must leave at least one scored day.")
    return (predictions[:, context_days:] - targets[:, context_days:]).square()


def run_epoch(model, loader, context_days, optimizer=None, device=None, max_grad_norm=None):
    """Return per-value MSE, updating parameters once per batch if training.

    Args:
        device: If given, each batch is moved there before the forward pass.
        max_grad_norm: If given, gradients are clipped to this global norm before each update.
    """
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for weather, static, targets in loader:
            if device is not None:
                weather, static, targets = weather.to(device), static.to(device), targets.to(device)
            if training:
                optimizer.zero_grad()
            errors = scored_errors(model(weather, static), targets, context_days)
            if training:
                errors.mean().backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            # Count values, not batches, so a shorter final batch is weighted correctly.
            total += errors.detach().sum().item()
            count += errors.numel()
    if count == 0:
        raise ValueError("The loader did not yield any scored targets.")
    return total / count
