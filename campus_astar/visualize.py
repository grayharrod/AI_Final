"""Plot campus graphs, paths, and A* expansion order."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .graph import coords


def draw_graph(G, ax=None, edge_color="0.75", node_size=4, linewidth=0.6):
    xy = coords(G)
    ax = ax or plt.gca()
    segs = [(xy[u], xy[v]) for u, v in G.edges]
    ax.add_collection(LineCollection(segs, colors=edge_color, linewidths=linewidth))
    ax.scatter(xy[:, 0], xy[:, 1], s=node_size, c="0.35", zorder=2)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xticks([])
    ax.set_yticks([])
    return ax, xy


def draw_path(ax, xy, path, color="C3", linewidth=2.5, zorder=3):
    if len(path) < 2:
        return
    pts = xy[np.asarray(path)]
    ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=linewidth, zorder=zorder)
    ax.scatter(pts[0, 0], pts[0, 1], s=40, c="C2", zorder=zorder + 1, label="start")
    ax.scatter(pts[-1, 0], pts[-1, 1], s=40, c="C3", zorder=zorder + 1, label="goal")


def draw_expanded(ax, xy, order, cmap="viridis", s=8):
    if not order:
        return
    pts = xy[np.asarray(order)]
    t = np.linspace(0, 1, len(order))
    ax.scatter(pts[:, 0], pts[:, 1], c=t, cmap=cmap, s=s, zorder=2.5)


def plot_search(G, result, blocked=None, title=None, save=None, show=False):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax, xy = draw_graph(G, ax=ax)
    draw_expanded(ax, xy, result.order)
    draw_path(ax, xy, result.path)
    if blocked:
        for e in blocked:
            u, v = tuple(e)
            ax.plot([xy[u, 0], xy[v, 0]], [xy[u, 1], xy[v, 1]],
                    color="k", linewidth=3, linestyle="--", zorder=4)
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=140)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
