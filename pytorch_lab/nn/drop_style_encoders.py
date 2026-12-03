"""Shared feature encoding and fusion for the runoff models."""

from torch import nn


def make_encoder(num_features, width):
    """Map the last axis from num_features to width, then apply ReLU."""
    return nn.Sequential(nn.Linear(num_features, width), nn.ReLU())


def fuse(weather_encoded, static_encoded):
    """Add each window's static encoding to every day of its weather encoding."""
    # (batch, width) becomes (batch, 1, width) and broadcasts over days.
    return weather_encoded + static_encoded.unsqueeze(1)
