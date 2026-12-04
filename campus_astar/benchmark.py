"""Compare heuristics on random queries, including re-planning after a road closure."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .graph import load_campus, synthetic_campus
from .heuristics import (
    Geometry, zero_factory, euclid_factory, alt_factory, learned_factory,
)
from .search import replan_after_closure
from .train import save_model, train


def build_graph(source="oc", size=30, refresh=False):
    if source == "synthetic":
        return synthetic_campus(size)
    if refresh:
        from .graph import DEFAULT_CACHE, osm_campus, save_campus
        print("Downloading Oklahoma Christian University (Edmond, OK) from OSM…")
        G = osm_campus()
        save_campus(G, DEFAULT_CACHE)
        return G
    print("Loading Oklahoma Christian University campus (Edmond, OK)…")
    return load_campus()


def run(size=30, queries=100, epochs=80, seed=1, out_dir="results",
        source="oc", refresh=False, landmarks=8):
    G = build_graph(source=source, size=size, refresh=refresh)
    geo = Geometry(G, n_landmarks=landmarks)
    label = G.graph.get("campus", f"synthetic n={size}")
    print(f"graph ({label}): {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    model, gamma, history = train(geo, epochs=epochs, seed=seed)

    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    save_model(model, out / "gapnet.pt")
    pd.Series(history, name="loss").to_csv(out / "train_loss.csv", index_label="epoch")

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
        s, t = map(int, rng.choice(N, 2, replace=False))
        opt = None
        for name, fac in facs.items():
            first, second, closed, pos = replan_after_closure(G, s, t, fac)
            if opt is None:  # Dijkstra is the optimal reference
                opt = (first.cost, second.cost if second else None)
            # Skip disconnected random pairs (shouldn't happen on largest component)
            if not np.isfinite(opt[0]) or opt[0] <= 0:
                break
            rows.append(dict(
                query=q, heuristic=name,
                expanded=first.expanded, ms=first.seconds * 1e3,
                subopt=first.cost / opt[0] - 1,
                optimal=first.cost <= opt[0] * (1 + 1e-9),
                replan_expanded=second.expanded if second else np.nan,
                replan_subopt=(second.cost / opt[1] - 1) if second and opt[1] else np.nan,
            ))

    df = pd.DataFrame(rows)
    summary = df.groupby("heuristic", sort=False).agg(
        expanded=("expanded", "mean"),
        ms=("ms", "mean"),
        optimal_pct=("optimal", "mean"),
        mean_subopt_pct=("subopt", "mean"),
        replan_expanded=("replan_expanded", "mean"),
        replan_subopt_pct=("replan_subopt", "mean"),
    )
    summary["optimal_pct"] *= 100
    summary["mean_subopt_pct"] *= 100
    summary["replan_subopt_pct"] *= 100
    summary = summary.round(2)
    print(summary.to_string())
    summary.to_csv(out / "benchmark.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    summary[["expanded", "replan_expanded"]].plot.bar(ax=axes[0], rot=20)
    axes[0].set_ylabel("nodes expanded (mean)")
    axes[0].set_title("Search effort (initial vs re-plan)")
    axes[1].plot(history, color="C0")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("train loss")
    axes[1].set_title("GapNet training")
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=140)
    plt.close(fig)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark campus A* heuristics")
    ap.add_argument("--source", choices=("oc", "synthetic"), default="oc",
                    help="oc = Oklahoma Christian University (Edmond, OK) from OSM")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download OSM campus instead of using cache")
    ap.add_argument("--size", type=int, default=30, help="synthetic grid size")
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--landmarks", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    run(a.size, a.queries, a.epochs, a.seed, a.out,
        source=a.source, refresh=a.refresh, landmarks=a.landmarks)


if __name__ == "__main__":
    main()
