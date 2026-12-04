"""Slow PyTorch-only learning demo on the OC campus graph.

For each training epoch:
  1) show GapNet's heuristic error field
  2) animate every A* expansion step (the moves the search makes)
  3) animate the final path one hop at a time

Writes results/learning_demo.mp4 and .gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from matplotlib.collections import LineCollection

from campus_astar.graph import coords, load_campus
from campus_astar.heuristics import GapNet, Geometry, dijkstra_all, learned_factory
from campus_astar.search import astar
from campus_astar.train import _estimate_ts


def pick_demo_pair(G, geo, seed=0):
    rng = np.random.default_rng(seed)
    N = G.number_of_nodes()
    xy = geo.xy
    corner_idx = [
        int(np.argmin(xy[:, 0] + xy[:, 1])),
        int(np.argmax(xy[:, 0] + xy[:, 1])),
        int(np.argmin(xy[:, 0] - xy[:, 1])),
        int(np.argmax(xy[:, 0] - xy[:, 1])),
    ]
    candidates = [(s, t) for s in corner_idx for t in corner_idx if s != t]
    for _ in range(40):
        candidates.append(tuple(map(int, rng.choice(N, 2, replace=False))))

    best = None
    for s, t in candidates:
        try:
            ref = nx.dijkstra_path_length(G, s, t, weight="cost")
        except nx.NetworkXNoPath:
            continue
        if not np.isfinite(ref) or ref < geo.scale * 0.15:
            continue
        r = astar(G, s, t, lambda n: 0.0)
        # Prefer interesting but not huge searches so every step is watchable.
        if r.expanded < 12 or r.expanded > 120:
            continue
        score = (min(r.expanded, 80), ref)
        if best is None or score > best[0]:
            best = (score, s, t)
    if best is None:
        return 0, N - 1
    return best[1], best[2]


def train_one_epoch(model, geo, opt, rng, goals_per_epoch=20, over_penalty=6.0):
    model.train()
    N = geo.G.number_of_nodes()
    goals = rng.choice(N, size=min(goals_per_epoch, N), replace=False)
    ep_loss = 0.0
    for goal in goals:
        goal = int(goal)
        true = dijkstra_all(geo.G, goal)
        nodes = np.where(np.isfinite(true))[0]
        if len(nodes) > 256:
            nodes = rng.choice(nodes, size=256, replace=False)
        residual = np.maximum(true[nodes] - geo.base_to(goal)[nodes], 0.0)
        target = (residual / (float(model.ts) * geo.scale)).astype(np.float32)
        pred = model(torch.from_numpy(geo.features(goal, nodes)))
        y = torch.from_numpy(target)
        under = torch.relu(y - pred)
        over = torch.relu(pred - y)
        loss = torch.mean(under ** 2 + over_penalty * over ** 2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        ep_loss += float(loss.detach())
    model.eval()
    return ep_loss / max(len(goals), 1)


def heuristic_field(geo, model, goal):
    with torch.no_grad():
        gap = model(torch.from_numpy(geo.features(goal))).numpy() * float(model.ts) * geo.scale
    return geo.base_to(goal) + gap


def probe_loss(model, geo, goal, rng):
    model.eval()
    with torch.no_grad():
        true = dijkstra_all(geo.G, goal)
        nodes = np.where(np.isfinite(true))[0]
        if len(nodes) > 256:
            nodes = rng.choice(nodes, size=256, replace=False)
        residual = np.maximum(true[nodes] - geo.base_to(goal)[nodes], 0.0)
        target = (residual / (float(model.ts) * geo.scale)).astype(np.float32)
        pred = model(torch.from_numpy(geo.features(goal, nodes))).numpy()
        return float(np.mean((pred - target) ** 2))


def render_frame(
    xy, segs, start, goal, err_field, err_vmax,
    expanded_nodes, path_prefix, current_node,
    epoch, step_label, loss_hist, err_hist, out_path,
):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0],
                          wspace=0.22, hspace=0.30)
    ax = fig.add_subplot(gs[:, 0])
    ax_loss = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1])

    ax.add_collection(LineCollection(segs, colors="0.88", linewidths=0.35, zorder=1))
    sc = ax.scatter(
        xy[:, 0], xy[:, 1], c=err_field, cmap="hot", s=6,
        vmin=0.0, vmax=err_vmax, zorder=2, alpha=0.9,
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("|GapNet h − true|", fontsize=8)

    if expanded_nodes:
        pts = xy[np.asarray(expanded_nodes)]
        ax.scatter(
            pts[:, 0], pts[:, 1], s=18, c="#4fc3f7",
            edgecolors="white", linewidths=0.3, zorder=3, alpha=0.9, label="expanded",
        )

    if len(path_prefix) >= 2:
        p = xy[np.asarray(path_prefix)]
        ax.plot(p[:, 0], p[:, 1], color="#00e5a8", linewidth=3.0, zorder=4)
        ax.scatter(p[:, 0], p[:, 1], s=28, c="#00e5a8", zorder=4)
    elif len(path_prefix) == 1:
        ax.scatter([xy[path_prefix[0], 0]], [xy[path_prefix[0], 1]],
                   s=40, c="#00e5a8", zorder=4)

    if current_node is not None:
        ax.scatter(
            [xy[current_node, 0]], [xy[current_node, 1]],
            s=120, facecolors="none", edgecolors="#ffeb3b",
            linewidths=2.2, zorder=6, label="current step",
        )

    ax.scatter([xy[start, 0]], [xy[start, 1]], s=90, c="#00e676",
               edgecolors="k", linewidths=0.6, zorder=5, label="start")
    ax.scatter([xy[goal, 0]], [xy[goal, 1]], s=90, c="#ff5252",
               edgecolors="k", linewidths=0.6, zorder=5, label="goal")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        f"PyTorch GapNet on OC Edmond campus\n"
        f"epoch {epoch}   ·   {step_label}",
        fontsize=11,
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    xs = np.arange(len(loss_hist))
    ax_loss.plot(xs, loss_hist, color="#5b8cff", linewidth=2.4)
    if loss_hist:
        ax_loss.scatter([xs[-1]], [loss_hist[-1]], color="#5b8cff", s=40, zorder=3)
        ax_loss.fill_between(xs, loss_hist, color="#5b8cff", alpha=0.12)
    ax_loss.set_xlim(0, max(len(loss_hist) - 1, 1))
    ax_loss.set_ylim(0, (max(loss_hist) if loss_hist else 1.0) * 1.12 + 1e-6)
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("train loss")
    ax_loss.set_title("GapNet training loss", fontsize=11)
    ax_loss.grid(True, alpha=0.25)

    xe = np.arange(len(err_hist))
    ax_err.plot(xe, err_hist, color="#ff7043", linewidth=2.4)
    if err_hist:
        ax_err.scatter([xe[-1]], [err_hist[-1]], color="#ff7043", s=40, zorder=3)
        ax_err.fill_between(xe, err_hist, color="#ff7043", alpha=0.12)
    ax_err.set_xlim(0, max(len(err_hist) - 1, 1))
    ax_err.set_ylim(0, (max(err_hist) if err_hist else 1.0) * 1.12 + 1e-6)
    ax_err.set_xlabel("epoch")
    ax_err.set_ylabel("mean |h − true|")
    ax_err.set_title("Heuristic error", fontsize=11)
    ax_err.grid(True, alpha=0.25)

    fig.suptitle("Watching the PyTorch heuristic search step by step", fontsize=13, y=0.985)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.08, wspace=0.25, hspace=0.32)
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Slow PyTorch-only campus learning demo")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--fps", type=float, default=1.0, help="playback frames per second")
    ap.add_argument("--hold-epoch", type=int, default=2,
                    help="extra still frames at the start of each epoch")
    ap.add_argument("--hold-step", type=int, default=1,
                    help="repeat each expansion/path step this many times")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/learning_demo.mp4")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out.parent / "learning_frames"
    if frames_dir.exists():
        for old in frames_dir.glob("*.png"):
            old.unlink()
    frames_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Oklahoma Christian University campus…")
    G = load_campus()
    geo = Geometry(G, n_landmarks=8, seed=args.seed)
    xy = coords(G)
    segs = [(xy[u], xy[v]) for u, v in G.edges]

    start, goal = pick_demo_pair(G, geo, seed=args.seed)
    true_h = dijkstra_all(G, goal)
    mask = np.isfinite(true_h)
    print(f"demo route {start} → {goal}")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d_in = geo.features(0, nodes=np.array([0])).shape[1]
    model = GapNet(d_in)
    model.ts.fill_(_estimate_ts(geo, rng))
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    loss_hist = []
    err_hist = []
    frame_paths = []
    frame_i = 0
    err_vmax = None

    def add_frame(**kwargs):
        nonlocal frame_i
        path = frames_dir / f"frame_{frame_i:05d}.png"
        render_frame(out_path=path, **kwargs)
        for _ in range(max(args.hold_step, 1)):
            frame_paths.append(path)
        frame_i += 1

    for epoch in range(args.epochs + 1):
        h_field = heuristic_field(geo, model, goal)
        err_field = np.abs(h_field - true_h)
        err_field[~mask] = 0.0
        mean_err = float(np.mean(err_field[mask]))
        err_hist.append(mean_err)
        if epoch == 0:
            loss_hist.append(probe_loss(model, geo, goal, rng))
            err_vmax = max(float(np.percentile(err_field[mask], 95)), 1.0)

        result = astar(G, start, goal, learned_factory(geo, model, 1.0)(goal))
        print(f"epoch {epoch:3d}  expanded={result.expanded:4d}  "
              f"loss={loss_hist[-1]:.4f}  h_err={mean_err:.1f}  "
              f"path_len={len(result.path)}")

        # Epoch title card / overview
        for _ in range(max(args.hold_epoch, 1)):
            add_frame(
                xy=xy, segs=segs, start=start, goal=goal,
                err_field=err_field, err_vmax=err_vmax,
                expanded_nodes=[], path_prefix=[], current_node=None,
                epoch=epoch,
                step_label=f"epoch overview · loss {loss_hist[-1]:.4f}",
                loss_hist=loss_hist, err_hist=err_hist,
            )

        # Animate every expansion step GapNet-guided A* takes
        expanded = []
        for i, node in enumerate(result.order):
            expanded.append(node)
            add_frame(
                xy=xy, segs=segs, start=start, goal=goal,
                err_field=err_field, err_vmax=err_vmax,
                expanded_nodes=expanded, path_prefix=[], current_node=node,
                epoch=epoch,
                step_label=f"search step {i + 1}/{len(result.order)} · expanded node {node}",
                loss_hist=loss_hist, err_hist=err_hist,
            )

        # Animate the chosen path hop by hop
        path = result.path
        for i in range(len(path)):
            prefix = path[: i + 1]
            add_frame(
                xy=xy, segs=segs, start=start, goal=goal,
                err_field=err_field, err_vmax=err_vmax,
                expanded_nodes=result.order, path_prefix=prefix,
                current_node=path[i],
                epoch=epoch,
                step_label=f"path hop {i + 1}/{len(path)} · at node {path[i]}",
                loss_hist=loss_hist, err_hist=err_hist,
            )

        # Hold finished path
        for _ in range(max(args.hold_epoch, 1)):
            add_frame(
                xy=xy, segs=segs, start=start, goal=goal,
                err_field=err_field, err_vmax=err_vmax,
                expanded_nodes=result.order, path_prefix=path, current_node=goal,
                epoch=epoch,
                step_label=f"path complete · {len(path)} nodes · cost {result.cost:.1f}",
                loss_hist=loss_hist, err_hist=err_hist,
            )

        if epoch == args.epochs:
            break
        loss = train_one_epoch(model, geo, opt, rng)
        sched.step()
        loss_hist.append(loss)

    import imageio.v2 as imageio

    print(f"encoding {len(frame_paths)} frames at {args.fps} fps…")
    images = [imageio.imread(p) for p in frame_paths]
    # linger on the very end
    images = images + [images[-1]] * max(int(args.fps * 2), 2)
    imageio.mimsave(out, images, fps=args.fps)
    gif_path = out.with_suffix(".gif")
    imageio.mimsave(gif_path, images, fps=args.fps)
    print(f"saved {out}")
    print(f"saved {gif_path}")
    print(f"unique frames in {frames_dir}")


if __name__ == "__main__":
    main()
