"""A* with pluggable heuristics, blocked edges and mid-route replanning."""
import heapq
import time
from dataclasses import dataclass, field


@dataclass
class Result:
    path: list
    cost: float
    expanded: int
    seconds: float
    order: list = field(default_factory=list)


def astar(G, start, goal, h, blocked=frozenset(), weight=1.0):
    """h: callable node -> estimate of remaining cost.
    blocked: set of frozenset({u, v}) closed edges. weight>1 gives weighted A*."""
    t0 = time.perf_counter()
    g = {start: 0.0}
    parent = {start: None}
    pq = [(weight * h(start), 0.0, start)]
    closed, order = set(), []
    while pq:
        _, gc, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        order.append(u)
        if u == goal:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return Result(path[::-1], gc, len(closed), time.perf_counter() - t0, order)
        for v, d in G[u].items():
            if v in closed or frozenset((u, v)) in blocked:
                continue
            ng = gc + d["cost"]
            if ng < g.get(v, float("inf")):
                g[v] = ng
                parent[v] = u
                heapq.heappush(pq, (ng + weight * h(v), ng, v))
    return Result([], float("inf"), len(closed), time.perf_counter() - t0, order)


def replan_after_closure(G, start, goal, heuristic_factory, close_fraction=0.4):
    """Plan, walk `close_fraction` of the path, close the next edge, re-plan.
    heuristic_factory(goal) -> callable. Returns (first, second, closed_edge, position)."""
    h = heuristic_factory(goal)
    first = astar(G, start, goal, h)
    if len(first.path) < 4:
        return first, None, None, start
    k = max(0, min(len(first.path) - 2, int(close_fraction * (len(first.path) - 1))))
    pos, nxt = first.path[k], first.path[k + 1]
    closed = frozenset((pos, nxt))
    second = astar(G, pos, goal, h, blocked={closed})
    return first, second, closed, pos
