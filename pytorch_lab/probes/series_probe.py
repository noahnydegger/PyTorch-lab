"""Return observed and predicted discharge of one gauged test HRU from the published predictions. Run with DROP's interpreter.

Payload: {"split": "random", "start": "2005-01-01", "stop": "2006-12-31", "hru": null}.
Without "hru", the gauged test HRU of the routed model with the largest upstream area is used.
Result: hru, area and upstream_area (km2), dates, "obs" (m3/s) and "pred" {model: m3/s series}.
"""

import json
import sys
from pathlib import Path

drop_root = sys.argv[2]
sys.path.insert(0, drop_root)

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

payload = json.loads(sys.argv[1])
split = payload.get("split", "random")
store = Path(drop_root) / "drop_ch_data" / "outputs" / "predictions_combined.zarr"
ds = xr.open_zarr(store)
models = [f"{kind}_{split}" for kind in ("lumped", "instant", "routed")]

if payload.get("hru") is None:
    flags = ds["has_obs"].load().values.astype(bool) & (ds["subset"].sel(model=f"routed_{split}").load().values == 3)
    candidates = np.flatnonzero(flags)
    area = ds["upstream_area"].load().values[candidates]
    position = int(candidates[np.argmax(area)])
else:
    position = int(np.flatnonzero(ds["hru"].load().values == payload["hru"])[0])

one = ds.isel(hru=position).sel(time=slice(payload.get("start", "2005-01-01"), payload.get("stop", "2006-12-31")))
result = {
    "hru": int(one["hru"].values),
    "area": float(one["area"].values),
    "upstream_area": float(one["upstream_area"].values),
    "dates": [str(t)[:10] for t in one["time"].values],
    "obs": one["Q_obs_m3s"].values.astype(float).tolist(),
    "pred": {model: one["Q_pred_m3s"].sel(model=model).values.astype(float).tolist() for model in models},
}
print("RESULT_JSON:" + json.dumps(result))
