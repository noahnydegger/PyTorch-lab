"""One runoff model with a feed-forward, RNN or LSTM core, following DROP's encode -> combine -> predict order."""

from torch import nn

from pytorch_lab.nn.drop_style_encoders import fuse, make_encoder

KINDS = ("ann", "rnn", "lstm")


class RunoffSequenceModel(nn.Module):
    """Predict one runoff value per day from weather (batch, days, dynamic) and attributes (batch, static).

    `kind` selects the layer between fusion and the head. "ann" has no memory.
    DROP's counterpart is `project/nn/layers/lstm.py::LSTM`.
    """

    def __init__(self, kind="lstm", width=16, num_dynamic=2, num_static=2):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self.weather_encoder = make_encoder(num_dynamic, width)
        self.static_encoder = make_encoder(num_static, width)
        if kind == "rnn":
            self.sequence = nn.RNN(width, width, batch_first=True)
        elif kind == "lstm":
            self.sequence = nn.LSTM(width, width, batch_first=True)
        else:
            self.sequence = None
        self.head = nn.Linear(width, 1)

    def forward(self, weather, attributes):
        """Return (batch, days, 1), one prediction per input day."""
        features = fuse(self.weather_encoder(weather), self.static_encoder(attributes))
        if self.sequence is not None:
            features, _ = self.sequence(features)
        return self.head(features)


def count_parameters(model):
    """Return the number of trainable values in `model`."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
