"""Heuristics: zero (Dijkstra), Euclidean, ALT landmarks, learned (PyTorch)."""
import numpy as np
import networkx as nx
import torch
from .graph import coords


def dijkstra_all(G, src):
    d = nx.single_source_dijkstra_path_length(G, src, weight="cost")
    out = np.full(G.number_of_nodes(), np.inf)
    for k, v in d.items():
        out[k] = v
    return out


def pick_landmarks(G, k=6, seed=0):
    """Farthest-point selection on the graph metric."""
    rng = np.random.default_rng(seed)
    lm = [int(rng.integers(G.number_of_nodes()))]
    mind = dijkstra_all(G, lm[0])
    for _ in range(k - 1):
        nxt = int(np.argmax(np.where(np.isfinite(mind), mind, -1)))
        lm.append(nxt)
        mind = np.minimum(mind, dijkstra_all(G, nxt))
    return lm


class Geometry:
    """Precomputed arrays shared by every heuristic (coords + landmark distances)."""

    def __init__(self, G, n_landmarks=6, seed=0):
        self.G = G
        self.xy = coords(G)
        self.landmarks = pick_landmarks(G, n_landmarks, seed)
        self.LD = np.stack([dijkstra_all(G, l) for l in self.landmarks])  # (K, N)
        self.scale = float(np.ptp(self.xy))  # characteristic length for normalisation

    def euclid_to(self, goal):
        return np.linalg.norm(self.xy - self.xy[goal], axis=1)

    def alt_to(self, goal):
        return np.abs(self.LD - self.LD[:, [goal]]).max(axis=0)

    def base_to(self, goal):
        """Strongest admissible bound we have without learning."""
        return np.maximum(self.euclid_to(goal), self.alt_to(goal))

    def features(self, goal, nodes=None):
        nodes = np.arange(self.G.number_of_nodes()) if nodes is None else nodes
        s = self.scale
        dxy = (self.xy[nodes] - self.xy[goal]) / s
        euc = np.linalg.norm(dxy, axis=1, keepdims=True)
        ld_n = self.LD[:, nodes].T / s
        ld_g = np.repeat(self.LD[:, [goal]].T / s, len(nodes), axis=0)
        alt = (self.alt_to(goal)[nodes] / s)[:, None]
        base = (self.base_to(goal)[nodes] / s)[:, None]
        return np.hstack([dxy, euc, alt, base, ld_n, ld_g, np.abs(ld_n - ld_g)]).astype(np.float32)


# ---- factories: goal -> callable(node) -> estimate -------------------------
def zero_factory(geo):
    return lambda goal: (lambda n: 0.0)


def euclid_factory(geo):
    def f(goal):
        a = geo.euclid_to(goal)
        return lambda n: a[n]
    return f


def alt_factory(geo):
    def f(goal):
        a = geo.base_to(goal)
        return lambda n: a[n]
    return f


class GapNet(torch.nn.Module):
    """Predicts the *gap* between the true cost-to-go and the admissible base bound."""

    def __init__(self, d_in, width=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width // 2), torch.nn.ReLU(),
            torch.nn.Linear(width // 2, 1), torch.nn.Softplus())  # gap >= 0
        self.register_buffer("ts", torch.tensor(1.0))  # target scale, set during training

    def forward(self, x):
        """Returns the gap in target-normalised units (multiply by self.ts for real units)."""
        return self.net(x).squeeze(-1)


def learned_factory(geo, model, gamma=1.0):
    """h(n) = base(n) + gamma * scale * net(features). gamma<1 shrinks toward admissible.
    One batched forward pass per goal, then O(1) lookups inside A*."""
    model.eval()

    def f(goal):
        with torch.no_grad():
            gap = model(torch.from_numpy(geo.features(goal))).numpy() * float(model.ts) * geo.scale
        h = geo.base_to(goal) + gamma * gap
        return lambda n: h[n]
    return f
