"""Time-window datasets for the runoff lessons."""

from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """Completed time-window dataset from Lesson 5."""

    # Each split supplies weather and targets for its own dates.
    def __init__(self, weather, attributes, target, steps):
        self.weather, self.attributes, self.target = weather, attributes, target
        self.steps = steps
        # Use complete, non-overlapping windows for a visible split boundary.
        self.windows_per_hru = weather.shape[1] // steps

    def __len__(self):
        return self.weather.shape[0] * self.windows_per_hru

    def __getitem__(self, index):
        hru, window = divmod(index, self.windows_per_hru)
        start = window * self.steps
        stop = start + self.steps
        return self.weather[hru, start:stop], self.attributes[hru], self.target[hru, start:stop]


class ContextWindowDataset(Dataset):
    """Windows whose last `horizon` days are scored and whose first `context` days only warm up the state.

    This mirrors DROP's sampling: a long weather history, then a short scored period.
    Different `context` values with the same `starts` score exactly the same days.

    Args:
        weather: Tensor (HRU, days, dynamic_features) for the whole period.
        attributes: Tensor (HRU, static_features), in the same HRU order.
        target: Tensor (HRU, days, outputs), aligned with `weather`.
        starts: Day indices (along the day axis of `weather`) of the first scored day of each window.
        context: Number of days before each start that the model reads without being scored.
        horizon: Number of scored days per window.

    Each item is (weather (context + horizon, features), attributes (features,), target (context + horizon, outputs)).
    """

    def __init__(self, weather, attributes, target, starts, context, horizon):
        starts = [int(start) for start in starts]
        if not starts:
            raise ValueError("Need at least one window start.")
        if min(starts) - context < 0 or max(starts) + horizon > weather.shape[1]:
            raise ValueError(
                f"Windows [{min(starts) - context}, {max(starts) + horizon}) do not fit in {weather.shape[1]} days."
            )
        self.weather, self.attributes, self.target = weather, attributes, target
        self.starts, self.context, self.horizon = starts, context, horizon

    def __len__(self):
        return self.weather.shape[0] * len(self.starts)

    def __getitem__(self, index):
        hru, window = divmod(index, len(self.starts))
        first = self.starts[window] - self.context
        stop = self.starts[window] + self.horizon
        return self.weather[hru, first:stop], self.attributes[hru], self.target[hru, first:stop]
