"""Try DROP's sparse routing operation on an accelerator. Run with DROP's interpreter.

Payload: {"device": "mps" or "cuda"}. Result: whether a sparse matrix product ran there, or the error text.
"""

import json
import sys

import torch
from torch_sparse import SparseTensor

device = json.loads(sys.argv[1]).get("device", "mps")
result = {"device": device, "torch": torch.__version__}
try:
    row = torch.tensor([0, 1, 1])
    col = torch.tensor([0, 0, 1])
    matrix = SparseTensor(row=row, col=col, value=torch.tensor([0.5, 0.25, 0.5]), sparse_sizes=(2, 2)).to(device)
    product = matrix @ torch.ones(2, 1, device=device)
    result.update(ok=True, product=product.cpu().reshape(-1).tolist())
except Exception as error:  # noqa: BLE001
    result.update(ok=False, error=f"{type(error).__name__}: {str(error)[:300]}")
print("RESULT_JSON:" + json.dumps(result))
