"""Recompute the median KGE of the published DROP predictions with DROP's own metric code. Run with DROP's interpreter.

Payload: {"start": "1993", "subset": 3}. Reads drop_ch_data/outputs/predictions_combined.zarr (read-only), keeps the
gauged HRUs, computes the KGE of Q_pred_m3s against Q_obs_m3s over time, and keeps the HRUs of the chosen subset
(3 = test set) separately for every model, as analysis/performance.ipynb does.
Result: {"models": [...], "median": {model: float}, "count": {model: int}, "kge": {model: [floats]}}.
"""

import json
import sys
from pathlib import Path

drop_root = sys.argv[2]
sys.path.insert(0, drop_root)

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from project.utils.metrics import compute_metrics  # noqa: E402

payload = json.loads(sys.argv[1])
store = Path(drop_root) / "drop_ch_data" / "outputs" / "predictions_combined.zarr"
ds = xr.open_zarr(store).sel(time=slice(payload.get("start", "1993"), None))
models = [str(m) for m in ds["model"].values if str(m).split("_")[0] in ("lumped", "instant", "routed")]
ds = ds.sel(model=models)
gauged = np.flatnonzero(ds["has_obs"].load().values.astype(bool))
ds = ds.isel(hru=gauged)[["Q_obs_m3s", "Q_pred_m3s", "subset"]]

kge = compute_metrics(ds["Q_obs_m3s"], ds["Q_pred_m3s"], metrics=["kge"], dim="time")["kge"].load()
subset = ds["subset"].load()

result = {"models": models, "median": {}, "count": {}, "kge": {}}
for model in models:
    values = kge.sel(model=model).where(subset.sel(model=model) == payload.get("subset", 3)).values
    values = values[np.isfinite(values)]
    result["median"][model] = float(np.median(values))
    result["count"][model] = int(values.size)
    result["kge"][model] = values.tolist()
print("RESULT_JSON:" + json.dumps(result))
