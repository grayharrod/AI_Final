"""Road-network builders.

* synthetic_campus(): offline, reproducible campus-like graph.
* osm_campus() / load_campus(): real OpenStreetMap walk network for
  Oklahoma Christian University (Edmond, OK), with on-disk cache.

Every edge has `length` (metres, geometric) and `cost` (travel cost >= length),
so straight-line distance is always an admissible lower bound.
"""
from __future__ import annotations

import math
import pickle
import random
from pathlib import Path

import networkx as nx
import numpy as np

# Oklahoma Christian University — Edmond, Oklahoma
OC_PLACE = "Oklahoma Christian University, Edmond, Oklahoma, USA"
OC_LATLON = (35.6131, -97.4683)  # campus center approx
OC_DIST_M = 1000  # metres around the center
DEFAULT_CACHE = Path("data") / "oc_campus.pkl"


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


def _highway_factor(hwy) -> float:
    if isinstance(hwy, list):
        hwy = hwy[0] if hwy else ""
    return {
        "footway": 1.0, "path": 1.0, "pedestrian": 1.0, "steps": 2.5,
        "cycleway": 1.05, "living_street": 1.1, "residential": 1.15,
        "service": 1.2, "unclassified": 1.2, "tertiary": 1.3, "secondary": 1.4,
        "primary": 1.5,
    }.get(hwy, 1.15)


def _ox_to_simple(Gu) -> nx.Graph:
    """Convert a projected OSMnx MultiDiGraph into our undirected simple Graph."""
    G = nx.Graph()
    for n, data in Gu.nodes(data=True):
        G.add_node(n, x=float(data["x"]), y=float(data["y"]))

    for u, v, data in Gu.edges(data=True):
        if u == v or u not in G or v not in G:
            continue
        length = data.get("length")
        if length is None:
            length = math.dist(
                (G.nodes[u]["x"], G.nodes[u]["y"]),
                (G.nodes[v]["x"], G.nodes[v]["y"]),
            )
        length = float(length)
        cost = length * _highway_factor(data.get("highway", ""))
        if G.has_edge(u, v):
            if cost < G[u][v]["cost"]:
                G[u][v]["length"] = length
                G[u][v]["cost"] = cost
        else:
            G.add_edge(u, v, length=length, cost=cost)

    if G.number_of_nodes() == 0:
        raise RuntimeError("OSM returned an empty graph")
    comp = max(nx.connected_components(G), key=len)
    G = G.subgraph(comp).copy()
    return nx.convert_node_labels_to_integers(G)


def osm_campus(place=OC_PLACE, latlon=OC_LATLON, dist=OC_DIST_M, network_type="walk"):
    """Download Oklahoma Christian University walk network from OpenStreetMap.

    Requires: pip install osmnx (and an internet connection on first run).
    """
    try:
        import osmnx as ox
    except ImportError as e:
        raise ImportError(
            "osm_campus requires osmnx. Install with: pip install osmnx"
        ) from e

    ox.settings.use_cache = True
    ox.settings.log_console = False

    try:
        Gu = ox.graph_from_point(latlon, dist=dist, network_type=network_type, simplify=True)
    except Exception:
        Gu = ox.graph_from_place(place, network_type=network_type, simplify=True)

    Gu = ox.project_graph(Gu)
    G = _ox_to_simple(Gu)
    G.graph["campus"] = place
    G.graph["source"] = "openstreetmap"
    G.graph["latlon"] = latlon
    G.graph["dist_m"] = dist
    return G


def save_campus(G, path=DEFAULT_CACHE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # pickle keeps node attrs + graph metadata; GraphML also fine but pickle is simpler
    with path.open("wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_campus(path=DEFAULT_CACHE, download_if_missing=True):
    """Load cached OC campus graph, or download + cache on first use."""
    path = Path(path)
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    if not download_if_missing:
        raise FileNotFoundError(f"No cached campus at {path}")
    G = osm_campus()
    save_campus(G, path)
    return G
