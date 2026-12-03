"""Dense reference routing for Lesson 8, written to match DROP's `RoutingModel.route` with static retention."""

import torch


def mmd_to_m3s(runoff_mmd, area_km2):
    """Convert runoff depth (mm/day) over an area (km2) to flow (m3/s)."""
    return runoff_mmd * area_km2 * 1000.0 / 86400.0


def downstream_of(edges, num_nodes):
    """Return, for each node, the node it drains into, or -1 at the outlet. Edges are (upstream, downstream)."""
    downstream = [-1] * num_nodes
    for upstream, receiving in edges:
        downstream[upstream] = receiving
    return downstream


def routing_matrices(retention, downstream):
    """Return dense (T, D), each (nodes, nodes), with rows receiving and columns source nodes.

    Water at a source node stays at each node on its way down with that node's retention
    and moves on otherwise. T[n, m] is the share of source m's water kept in storage at node n.
    D[n, m] is the share that still moves on after leaving node n.
    """
    nodes = len(retention)
    T = torch.zeros(nodes, nodes, dtype=retention.dtype)
    D = torch.zeros(nodes, nodes, dtype=retention.dtype)
    for source in range(nodes):
        passing, node = 1.0, source
        while node != -1:
            T[node, source] = retention[node] * passing
            passing = passing * (1 - retention[node])
            D[node, source] = passing
            node = downstream[node]
    return T, D


def route(q, e, T, D):
    """Route runoff q and subtract evaporation e. Both are (nodes, days), in the same flow units.

    Each day: available = relu(storage + q - e); flow = D @ available; storage = T @ available.
    Returns (flow, storage), both (nodes, days).
    """
    storage = torch.zeros(q.shape[0], dtype=q.dtype)
    flows, stored = [], []
    for day in range(q.shape[1]):
        available = torch.relu(storage + q[:, day] - e[:, day])
        flows.append(D @ available)
        storage = T @ available
        stored.append(storage)
    return torch.stack(flows, dim=1), torch.stack(stored, dim=1)
