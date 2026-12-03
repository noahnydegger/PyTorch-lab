"""Run DROP's RoutingModel on a small network with chosen retention. Run with DROP's interpreter.

Payload: {"edges": [[up, down], ...], "num_nodes": N, "retention": float or [N floats], "q": [[N rows of T days]]}
Result: DROP's routed flow Q and storage S (N, T), its instant-routed flow, the retention it used,
and its dense transport matrices T and D.
"""

import json
import math
import sys

drop_root = sys.argv[2]
sys.path.insert(0, drop_root)

import torch  # noqa: E402

from project.nn.models.routing_model import RoutingModel  # noqa: E402
from tests.synthetic import make_river_batch  # noqa: E402

payload = json.loads(sys.argv[1])
edges, nodes = payload["edges"], payload["num_nodes"]
retention = payload["retention"]
retention = [retention] * nodes if isinstance(retention, (int, float)) else retention
q = torch.tensor(payload["q"], dtype=torch.float32).unsqueeze(-1)  # (N, T, 1)

batch = make_river_batch(edges, num_nodes=nodes, num_steps=q.shape[1])
model = RoutingModel(num_inputs=3, hidden_size=8)

# DROP predicts retention with a small network. Fix its weights so that
# retention = sigmoid(x_routing[:, 0] - 6), then choose x_routing to get the requested values.
with torch.no_grad():
    tnet = model.tnet
    tnet.x_enc_0.weight.zero_()
    tnet.x_enc_0.weight[0, 0] = 1.0
    tnet.x_enc_0.bias.zero_()
    final = tnet.final_transform[1]
    final.weight.zero_()
    final.weight[0, 0] = 1.0
    final.bias.fill_(-6.0)
    batch.x_routing[:, 0] = torch.tensor([math.log(r / (1 - r)) + 6.0 for r in retention])

    flow, storage, _, T, D, _, used = model.route(
        batch, q=q.clone(), e=torch.zeros_like(q), return_diagnostics=True
    )
    instant = model.instant_route(batch, q)

result = {
    "Q": flow.squeeze(-1).tolist(),
    "S": storage.squeeze(-1).tolist(),
    "instant_Q": instant.squeeze(-1).tolist(),
    "retention": used.reshape(-1).tolist(),
    "T": T.to_dense().tolist(),
    "D": D.to_dense().tolist(),
}
print("RESULT_JSON:" + json.dumps(result))
