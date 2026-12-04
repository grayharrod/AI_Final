"""Train GapNet to predict residual cost over the admissible base heuristic."""
import numpy as np
import networkx as nx
import torch

from .heuristics import GapNet, dijkstra_all, learned_factory
from .search import astar


def calibrate_gamma(geo, model, n_queries=80, target_optimal=0.95, seed=0):
    """Largest gamma in [0, 1] that keeps >= target_optimal of validation routes optimal.

    gamma = 0 is plain ALT (provably optimal); gamma = 1 is the raw network.
    """
    rng = np.random.default_rng(seed)
    N = geo.G.number_of_nodes()
    qs = [tuple(map(int, rng.choice(N, 2, replace=False))) for _ in range(n_queries)]
    ref = [nx.dijkstra_path_length(geo.G, s, t, weight="cost") for s, t in qs]

    def optimal_rate(gamma):
        fac = learned_factory(geo, model, float(gamma))
        return float(np.mean([
            astar(geo.G, s, t, fac(t)).cost <= r * (1 + 1e-9)
            for (s, t), r in zip(qs, ref)
        ]))

    # Binary search for the largest feasible gamma.
    lo, hi = 0.0, 1.0
    best = 0.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if optimal_rate(mid) >= target_optimal:
            best = mid
            lo = mid
        else:
            hi = mid
    return float(best)


def _estimate_ts(geo, rng, n_goals=8):
    N = geo.G.number_of_nodes()
    gaps = []
    for g in rng.choice(N, size=min(n_goals, N), replace=False):
        true = dijkstra_all(geo.G, int(g))
        base = geo.base_to(int(g))
        m = np.isfinite(true)
        gaps.append(np.maximum(true[m] - base[m], 0.0) / geo.scale)
    scale = float(np.mean(np.concatenate(gaps))) if gaps else 1.0
    return max(scale, 1e-3)


def train(geo, epochs=80, goals_per_epoch=24, lr=3e-4, seed=0, verbose=True,
          over_penalty=6.0):
    """Fit GapNet with an asymmetric loss that heavily penalizes overestimates."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = geo.G.number_of_nodes()
    d_in = geo.features(0, nodes=np.array([0])).shape[1]
    model = GapNet(d_in)
    model.ts.fill_(_estimate_ts(geo, rng))

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []
    model.train()

    for ep in range(epochs):
        goals = rng.choice(N, size=min(goals_per_epoch, N), replace=False)
        ep_loss = 0.0
        for goal in goals:
            goal = int(goal)
            true = dijkstra_all(geo.G, goal)
            nodes = np.where(np.isfinite(true))[0]
            # Subsample nodes on large graphs to keep training snappy.
            if len(nodes) > 256:
                nodes = rng.choice(nodes, size=256, replace=False)
            residual = np.maximum(true[nodes] - geo.base_to(goal)[nodes], 0.0)
            target = (residual / (float(model.ts) * geo.scale)).astype(np.float32)
            x = torch.from_numpy(geo.features(goal, nodes))
            y = torch.from_numpy(target)
            pred = model(x)
            under = torch.relu(y - pred)
            over = torch.relu(pred - y)
            loss = torch.mean(under ** 2 + over_penalty * over ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.detach())
        sched.step()
        history.append(ep_loss / max(len(goals), 1))
        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  train loss = {history[-1]:.4f}")

    model.eval()
    gamma = calibrate_gamma(geo, model, seed=seed + 7)
    if verbose:
        print(f"calibrated gamma = {gamma:.3f}")
    return model, gamma, history


def save_model(model, path):
    torch.save({"state_dict": model.state_dict(), "d_in": model.net[0].in_features,
                "ts": float(model.ts)}, path)


def load_model(path, map_location="cpu"):
    blob = torch.load(path, map_location=map_location, weights_only=False)
    model = GapNet(blob["d_in"])
    model.load_state_dict(blob["state_dict"])
    model.ts.fill_(blob.get("ts", 1.0))
    model.eval()
    return model
