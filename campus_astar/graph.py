"""Road-network builders.

* synthetic_campus(): offline, reproducible campus-like graph (default).
* osm_campus(): real OpenStreetMap data via osmnx (needs internet + `pip install osmnx`).

Every edge has `length` (metres, geometric) and `cost` (travel cost >= length),
so straight-line distance is always an admissible lower bound.
"""
import math
import random

import networkx as nx
import numpy as np


def coords(G):
    """Return an (N, 2) array of node (x, y) positions indexed by node id."""
    n = G.number_of_nodes()
    xy = np.empty((n, 2), dtype=float)
    for i in range(n):
        xy[i, 0] = G.nodes[i]["x"]
        xy[i, 1] = G.nodes[i]["y"]
    return xy


def synthetic_campus(n=30, seed=0, spacing=100.0, jitter=0.3, drop=0.12, diag=0.06):
    rng = random.Random(seed)
    G = nx.Graph()
    idx = lambda i, j: i * n + j
    for i in range(n):
        for j in range(n):
            G.add_node(idx(i, j),
                       x=j * spacing + rng.uniform(-jitter, jitter) * spacing,
                       y=i * spacing + rng.uniform(-jitter, jitter) * spacing)

    def add(a, b):
        d = math.dist((G.nodes[a]["x"], G.nodes[a]["y"]), (G.nodes[b]["x"], G.nodes[b]["y"]))
        # most roads are fast; some are slow (stairs, crowded quad, construction)
        factor = rng.choice([1.0, 1.0, 1.0, 1.4, 2.0, 3.0])
        G.add_edge(a, b, length=d, cost=d * factor)

    for i in range(n):
        for j in range(n):
            if j + 1 < n and rng.random() > drop:
                add(idx(i, j), idx(i, j + 1))
            if i + 1 < n and rng.random() > drop:
                add(idx(i, j), idx(i + 1, j))
            if i + 1 < n and j + 1 < n and rng.random() < diag:
                add(idx(i, j), idx(i + 1, j + 1))
    comp = max(nx.connected_components(G), key=len)
    G = G.subgraph(comp).copy()
    return nx.convert_node_labels_to_integers(G)
