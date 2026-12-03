"""Compute DROP's KGE, correlation and NSE with its own metric code. Run with DROP's interpreter.

Payload: {"obs": [[time x hru]], "sim": [[time x hru]]}; NaN marks missing values.
Result: per-HRU lists "kge", "r", "alpha", "beta", "nse".
"""

import json
import sys

drop_root = sys.argv[2]
sys.path.insert(0, drop_root)

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from project.utils.metrics import compute_metrics  # noqa: E402

payload = json.loads(sys.argv[1])
obs = xr.DataArray(np.array(payload["obs"], dtype=float), dims=("time", "hru"))
sim = xr.DataArray(np.array(payload["sim"], dtype=float), dims=("time", "hru"))
metrics = compute_metrics(obs, sim, metrics=["kge", "r", "kge_alpha", "kge_beta", "nse"], dim="time")
result = {
    "kge": metrics["kge"].values.tolist(),
    "r": metrics["r"].values.tolist(),
    "alpha": metrics["kge_alpha"].values.tolist(),
    "beta": metrics["kge_beta"].values.tolist(),
    "nse": metrics["nse"].values.tolist(),
}
print("RESULT_JSON:" + json.dumps(result))
