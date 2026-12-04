"""Compare heuristics on random queries, including re-planning after a road closure."""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from campus_astar.graph import synthetic_campus
from campus_astar.heuristics import (Geometry, zero_factory, euclid_factory, alt_factory, learned_factory)
from campus_astar.search import replan_after_closure
from campus_astar.train import train
from pathlib import Path


def run(size=30, queries=100, epochs=40, seed=1):
    G = synthetic_campus(size)
    geo = Geometry(G)
    print(f"graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    model, gamma, _ = train(geo, epochs=epochs)
    facs = {
        "Dijkstra (h=0)": zero_factory(geo),
        "Euclidean": euclid_factory(geo),
        "ALT landmarks": alt_factory(geo),
        "Learned (raw)": learned_factory(geo, model, 1.0),
        f"Learned (calibrated, g={gamma:.2f})": learned_factory(geo, model, gamma),
    }
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    rows = []
    for q in range(queries):
        s, t = rng.choice(N, 2, replace=False)
        opt = None
        for name, fac in facs.items():
            first, second, closed, pos = replan_after_closure(G, int(s), int(t), fac)
            if opt is None:  # Dijkstra is the optimal reference
                opt = (first.cost, second.cost if second else None)
            rows.append(dict(
                query=q, heuristic=name, expanded=first.expanded, ms=first.seconds * 1e3,
                subopt=first.cost / opt[0] - 1, optimal=first.cost <= opt[0] * (1 + 1e-9),
                replan_expanded=second.expanded if second else np.nan,
                replan_subopt=(second.cost / opt[1] - 1) if second and opt[1] else np.nan))
    df = pd.DataFrame(rows)
    summary = df.groupby("heuristic", sort=False).agg(
        expanded=("expanded", "mean"), ms=("ms", "mean"), optimal_pct=("optimal", "mean"),
        mean_subopt_pct=("subopt", "mean"), replan_expanded=("replan_expanded", "mean"),
        replan_subopt_pct=("replan_subopt", "mean"))
    summary["optimal_pct"] *= 100
    summary["mean_subopt_pct"] *= 100
    summary["replan_subopt_pct"] *= 100
    summary = summary.round(2)
    print(summary.to_string())
    Path("results").mkdir(exist_ok=True)
    summary.to_csv("results/benchmark.csv")
    ax = summary[["expanded", "replan_expanded"]].plot.bar(figsize=(9, 4.5), rot=20)
    ax.set_ylabel("nodes expanded (mean)")
    ax.set_title("Search effort by heuristic (initial plan vs re-plan after closure)")
    plt.tight_layout()
    plt.savefig("results/benchmark.png", dpi=140)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=30)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    run(a.size, a.queries, a.epochs)
