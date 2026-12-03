"""Read the lab's small, aligned teaching slices from the processed DROP store."""

import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
import zarr

DEFAULT_DAYS = slice(3400, 3700)
DEFAULT_HRUS = (100125, 101258)


def open_store(drop_root="../drop-ch"):
    """Open the harmonized HRU Zarr store read-only."""
    store = Path(drop_root) / "drop_ch_data" / "harmonized_hru_data.zarr"
    if not (store / "zarr.json").is_file():
        raise FileNotFoundError(f"Set drop_root to your local DROP checkout. Missing {store}")
    return zarr.open_group(store, mode="r")


def _epoch(data):
    """Read the start date of the `time` axis from its CF `units` attribute."""
    units = str(data["time"].attrs.get("units", ""))
    match = re.match(r"days since (\d{4})-(\d{2})-(\d{2})", units)
    return date(*(int(part) for part in match.groups())) if match else date(1992, 1, 1)


def pick_hrus(n, drop_root="../drop-ch", days=slice(3400, 5000), seed=0):
    """Return `n` HRU IDs with finite PREVAH runoff and attributes on `days`.

    The choice is a seeded random sample, so every run of the lab uses the same HRUs.
    """
    data = open_store(drop_root)
    ids = data["hru"][:]
    has_prevah = np.asarray(data["has_prevah"][:]).astype(bool)
    candidates = np.random.default_rng(seed).permutation(np.flatnonzero(has_prevah))[: 4 * n]
    candidates = np.sort(candidates)
    positions = candidates.tolist()
    runoff = np.asarray(data["q_prevah_mmd"].oindex[days, positions])
    area = np.asarray(data["area"].oindex[positions])
    height = np.asarray(data["height_mean"].oindex[positions])
    usable = np.isfinite(runoff).all(axis=0) & (runoff.max(axis=0) > 0) & np.isfinite(area) & np.isfinite(height)
    chosen = candidates[usable][:n]
    if len(chosen) < n:
        raise ValueError(f"Only {len(chosen)} of the requested {n} HRUs have complete data on {days}.")
    return tuple(int(ids[i]) for i in chosen)


def load_prevah(drop_root="../drop-ch", hru_ids=DEFAULT_HRUS, days=DEFAULT_DAYS):
    """Return dates, HRU IDs, dynamic inputs, static inputs, and runoff targets.

    Units: precipitation mm/day, air temperature degC, area km2, mean elevation m,
    PREVAH runoff mm/day. The store has daily time steps.

    Shapes: dynamic (HRU, day, 2) with features (precipitation, temperature),
    static (HRU, 2) with features (area, elevation), target (HRU, day, 1).
    """
    data = open_store(drop_root)
    hru_ids = tuple(int(hru_id) for hru_id in hru_ids)
    index_of = {int(hru_id): position for position, hru_id in enumerate(data["hru"][:].tolist())}
    positions = [index_of[hru_id] for hru_id in hru_ids]

    # Orthogonal indexing selects every requested day for every requested HRU.
    # The store is (day, HRU). Transpose to (HRU, day) before adding channels.
    rain = torch.tensor(data["prec"].oindex[days, positions].T, dtype=torch.float32)
    temperature = torch.tensor(data["tair"].oindex[days, positions].T, dtype=torch.float32)
    dynamic = torch.stack((rain, temperature), dim=-1)  # (HRU, day, feature)
    area = torch.tensor(data["area"].oindex[positions], dtype=torch.float32)
    elevation = torch.tensor(data["height_mean"].oindex[positions], dtype=torch.float32)
    static = torch.stack((area, elevation), dim=-1)  # (HRU, feature)
    target = torch.tensor(data["q_prevah_mmd"].oindex[days, positions].T, dtype=torch.float32)
    target = target.unsqueeze(-1)  # (HRU, day, output)

    if not all(torch.isfinite(values).all() for values in (dynamic, static, target)):
        raise ValueError("The selected teaching slice must contain finite inputs and targets.")
    epoch = _epoch(data)
    dates = [epoch + timedelta(days=int(day)) for day in data["time"][days]]
    return dates, hru_ids, dynamic, static, target
