"""Run DROP.predict_step on DROP's synthetic tributary network with fixed runoff. Run with DROP's interpreter.

Payload: {"instant": bool, "area_km2": float, "q_mmd": [[6 nodes x T days]]}
Result: the names, shapes and units of everything DROP saves, plus the outlet flow.
"""

import json
import sys

drop_root = sys.argv[2]
sys.path.insert(0, drop_root)

import torch  # noqa: E402

from project.nn.drop_model import DROP  # noqa: E402
from project.utils.unit_conversion import convert_mmd_to_m3s  # noqa: E402
from tests.synthetic import TRIBUTARY_EDGES, TRIBUTARY_NUM_NODES, TRIBUTARY_OUTLET, make_river_batch  # noqa: E402

payload = json.loads(sys.argv[1])
q_mmd = torch.tensor(payload["q_mmd"], dtype=torch.float32).unsqueeze(-1)  # (N, T, 1)
steps = q_mmd.shape[1]

torch.manual_seed(0)
model = DROP(
    num_stat_features=2,
    num_stat_routing_features=3,
    num_dynamic_features=2,
    evaporation_enabled=True,
    use_instant_routing=payload["instant"],
    prediction_length=2,
)
batch = make_river_batch(TRIBUTARY_EDGES, TRIBUTARY_NUM_NODES, num_steps=steps, num_routing_features=3)
batch.hru_area = torch.full((TRIBUTARY_NUM_NODES,), float(payload["area_km2"]))
batch.water_freq = torch.full((TRIBUTARY_NUM_NODES,), 0.2)
batch.tair = torch.full((TRIBUTARY_NUM_NODES, steps, 1), 20.0)
model.runoff_net.chunked_forward = lambda **kwargs: q_mmd.clone()

with torch.no_grad():
    data = model.predict_step(batch, batch_idx=0)["data"]

saved = {}
for name, entry in data.items():
    values = torch.as_tensor(entry["ds"])
    saved[name] = {"shape": list(values.shape), "obs_counterpart": entry.get("obs_counterpart")}

routed = torch.as_tensor(data["Q_pred_m3s"]["ds"])
runoff_m3s = convert_mmd_to_m3s(q_mmd, batch.hru_area[:, None, None])
result = {
    "saved": saved,
    "outlet_flow_m3s": routed[TRIBUTARY_OUTLET].reshape(-1).tolist(),
    "runoff_sum_m3s": runoff_m3s.sum(dim=0).reshape(-1).tolist(),
}
print("RESULT_JSON:" + json.dumps(result))
