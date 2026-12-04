import numpy as np
import networkx as nx
import pytest

from campus_astar.graph import coords, synthetic_campus
from campus_astar.heuristics import (
    Geometry, zero_factory, euclid_factory, alt_factory, learned_factory,
)
from campus_astar.search import astar, replan_after_closure
from campus_astar.train import train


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


def test_coords_shape_and_indexing():
    G = synthetic_campus(8, seed=0)
    xy = coords(G)
    assert xy.shape == (G.number_of_nodes(), 2)
    n = 0
    assert xy[n, 0] == pytest.approx(G.nodes[n]["x"])
    assert xy[n, 1] == pytest.approx(G.nodes[n]["y"])


def test_replan_after_closure_blocks_edge():
    G, geo = setup()
    s, t = 0, G.number_of_nodes() - 1
    first, second, closed, pos = replan_after_closure(G, s, t, euclid_factory(geo))
    assert first.path
    if second is not None and closed is not None:
        assert closed not in {frozenset(p) for p in zip(second.path, second.path[1:])}
        assert pos in first.path


def test_learned_training_smoke():
    G = synthetic_campus(10, seed=2)
    geo = Geometry(G, n_landmarks=3)
    model, gamma, history = train(
        geo, epochs=5, goals_per_epoch=4, verbose=False, seed=0,
    )
    assert len(history) == 5
    assert 0.0 <= gamma <= 1.0
    fac = learned_factory(geo, model, gamma)
    s, t = 0, G.number_of_nodes() - 1
    r = astar(G, s, t, fac(t))
    assert r.path[0] == s and r.path[-1] == t
    assert np.isfinite(r.cost)
