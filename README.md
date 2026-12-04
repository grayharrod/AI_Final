# Campus A* — Oklahoma Christian University (Edmond, OK)

AI final project: **A\* search** on the real **Oklahoma Christian University**
walk network (OpenStreetMap), comparing

- Dijkstra (`h = 0`)
- Euclidean distance
- ALT landmarks (triangle inequality)
- a **PyTorch** residual network (`GapNet`) on top of the admissible base bound
- mid-route **road-closure re-planning**

A synthetic grid remains available for fast offline tests (`--source synthetic`).

## Setup

```powershell
pip install -r requirements.txt
```

First OSM download needs internet; afterward the graph is cached at
`data/oc_campus.pkl` for offline use.

## Quick checks

```powershell
python check_graph.py              # OC Edmond campus from OSM
python check_graph.py --synthetic  # offline grid
python -m pytest -q
```

## Benchmark (real campus by default)

```powershell
python -m campus_astar --queries 100 --epochs 80
python -m campus_astar --source synthetic --size 30   # offline fallback
python -m campus_astar --refresh                      # re-download OSM
```

Writes under `results/`:

- `benchmark.csv` / `benchmark.png` — expansion effort by heuristic
- `train_loss.csv` — GapNet training curve
- `gapnet.pt` — saved model weights

## Package layout

| Module | Role |
|--------|------|
| `campus_astar/graph.py` | `load_campus` (OC Edmond), `osm_campus`, `synthetic_campus` |
| `campus_astar/heuristics.py` | Geometry, ALT, GapNet, heuristic factories |
| `campus_astar/search.py` | A\*, blocked edges, re-planning |
| `campus_astar/train.py` | GapNet training + gamma calibration |
| `campus_astar/benchmark.py` | End-to-end comparison |
| `campus_astar/visualize.py` | Plot helpers |

## Example (library use)

```python
from campus_astar import load_campus, Geometry, alt_factory, astar

G = load_campus()  # Oklahoma Christian University, Edmond, OK
geo = Geometry(G)
h = alt_factory(geo)(goal=10)
result = astar(G, start=0, goal=10, h=h)
print(result.cost, result.expanded)
```
