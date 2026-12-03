"""Report what DROP's environment can do on this machine. Run with DROP's interpreter."""

import importlib
import json
import platform
import sys
from pathlib import Path

drop_root = Path(sys.argv[2])

versions = {}
for name in ("torch", "torch_geometric", "torch_sparse", "lightning", "xarray", "zarr", "pytest"):
    try:
        versions[name] = importlib.import_module(name).__version__
    except Exception as error:  # noqa: BLE001
        versions[name] = f"missing ({type(error).__name__})"

import torch  # noqa: E402

data_store = drop_root / "drop_ch_data" / "harmonized_hru_data.zarr"
models = drop_root / "drop_ch_data" / "models"
result = {
    "python": platform.python_version(),
    "platform": f"{platform.system()} {platform.machine()}",
    "versions": versions,
    "cuda": torch.cuda.is_available(),
    "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    "paths_yaml": (drop_root / "experiments" / "paths.yaml").is_file(),
    "data_store": data_store.is_dir(),
    "model_dirs": sorted(p.name for p in models.iterdir()) if models.is_dir() else [],
}
print("RESULT_JSON:" + json.dumps(result))
