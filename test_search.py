import numpy as np
import networkx as nx
from campus_astar.graph import synthetic_campus
from campus_astar.heuristics import Geometry, zero_factory, euclid_factory, alt_factory
from campus_astar.search import astar


def setup():
    G = synthetic_campus(12, seed=3)
    return G, Geometry(G, n_landmarks=4)


def test_admissible_heuristics_match_networkx():
    G, geo = setup()
    rng = np.random.default_rng(0)
    for _ in range(20):
        s, t = map(int, rng.choice(G.number_of_nodes(), 2, replace=False))
        ref = nx.dijkstra_path_length(G, s, t, weight="cost")
        for fac in (zero_factory(geo), euclid_factory(geo), alt_factory(geo)):
            assert abs(astar(G, s, t, fac(t)).cost - ref) < 1e-6


def test_alt_never_overestimates():
    G, geo = setup()
    for t in range(0, G.number_of_nodes(), 7):
        true = nx.single_source_dijkstra_path_length(G, t, weight="cost")
        base = geo.base_to(t)
        assert all(base[n] <= true[n] + 1e-6 for n in true)


def test_blocked_edge_is_avoided():
    G, geo = setup()
    s, t = 0, G.number_of_nodes() - 1
    r = astar(G, s, t, euclid_factory(geo)(t))
    e = frozenset(r.path[1:3])
    r2 = astar(G, s, t, euclid_factory(geo)(t), blocked={e})
    assert all(frozenset(p) != e for p in zip(r2.path, r2.path[1:]))
