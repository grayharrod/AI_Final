"""Sanity-check the Oklahoma Christian University campus graph and save a preview."""
import argparse

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx

from campus_astar.graph import load_campus, synthetic_campus
from campus_astar.visualize import draw_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="use synthetic grid instead of OC Edmond OSM campus")
    ap.add_argument("--size", type=int, default=30, help="synthetic grid size")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download OSM campus (ignore cache)")
    args = ap.parse_args()

    if args.synthetic:
        G = synthetic_campus(args.size)
        title = f"synthetic campus (n={args.size})"
        out = "check_graph.png"
    else:
        if args.refresh:
            from campus_astar.graph import osm_campus, save_campus, DEFAULT_CACHE
            print("Downloading Oklahoma Christian University (Edmond, OK) from OSM…")
            G = osm_campus()
            save_campus(G, DEFAULT_CACHE)
        else:
            print("Loading Oklahoma Christian University campus (Edmond, OK)…")
            G = load_campus()
        title = G.graph.get("campus", "Oklahoma Christian University, Edmond, OK")
        out = "check_graph.png"

    print("nodes:", G.number_of_nodes())
    print("edges:", G.number_of_edges())
    print("connected:", nx.is_connected(G))
    print("all cost >= length:", all(
        d["cost"] >= d["length"] - 1e-9 for _, _, d in G.edges(data=True)))
    if args.synthetic:
        print("deterministic:", nx.utils.graphs_equal(G, synthetic_campus(args.size)))

    # Headless-friendly if no display
    try:
        fig, ax = plt.subplots(figsize=(8, 8))
        draw_graph(G, ax=ax, node_size=3, linewidth=0.5)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out, dpi=140)
        print(f"saved {out}")
        plt.show()
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
