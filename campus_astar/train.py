"""Train GapNet to predict the residual cost over the admissible base heuristic."""
import numpy as np
import networkx as nx
import torch

from .heuristics import GapNet, dijkstra_all, learned_factory
from .search import astar


def calibrate_gamma(geo, model, n_queries=80, target_optimal=0.97, seed=0):
    """Largest gamma in [0, 1] that keeps >= target_optimal of validation routes optimal.
    gamma = 0 is plain ALT (provably optimal); gamma = 1 is the raw network."""
    rng = np.random.default_rng(seed)
    N = geo.G.number_of_nodes()
    qs = [tuple(map(int, rng.choice(N, 2, replace=False))) for _ in range(n_queries)]
    ref = [nx.dijkstra_path_length(geo.G, s, t, weight="cost") for s, t in qs]
    best = 0.0
    for gamma in np.linspace(0, 1, 11):
        fac = learned_factory(geo, model, float(gamma))
        ok = np.mean([astar(geo.G, s, t, fac(t)).cost <= r * (1 + 1e-9)
                      for (s, t), r in zip(qs, ref)])
        if ok >= target_optimal:
            best = float(gamma)
    return best


def train(geo, epochs=150, goals_per_epoch=32, lr=1e-3, seed=0, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = geo.G.number_of_nodes()
    d_in = geo.features(0, nodes=np.array([0])).shape[1]
    model = GapNet(d_in)

    # Estimate a target scale from a few goals so Softplus outputs stay O(1).
    gaps = []
    for g in rng.choice(N, size=min(8, N), replace=False):
        true = dijkstra_all(geo.G, int(g))
        base = geo.base_to(int(g))
        m = np.isfinite(true)
        gaps.append(np.maximum(true[m] - base[m], 0.0) / geo.scale)
    scale = float(np.mean(np.concatenate(gaps))) if gaps else 1.0
    model.ts.fill_(max(scale, 1e-3))

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    model.train()
    for ep in range(epochs):
        goals = rng.choice(N, size=min(goals_per_epoch, N), replace=False)
        ep_loss = 0.0
        for goal in goals:
            goal = int(goal)
            true = dijkstra_all(geo.G, goal)
            nodes = np.where(np.isfinite(true))[0]
            target = np.maximum(true[nodes] - geo.base_to(goal)[nodes], 0.0)
            target = (target / (float(model.ts) * geo.scale)).astype(np.float32)
            x = torch.from_numpy(geo.features(goal, nodes))
            y = torch.from_numpy(target)
            loss = torch.mean((model(x) - y) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach())
        sched.step()
        history.append(ep_loss / max(len(goals), 1))
        if verbose and (ep % 25 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  train loss = {history[-1]:.4f}")

    # Pick gamma on held-out validation routes (different seed from training).
    model.eval()
    gamma = calibrate_gamma(geo, model, seed=seed + 7)
    return model, gamma, history