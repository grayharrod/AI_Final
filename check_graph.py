import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.collections import LineCollection
from campus_astar.graph import synthetic_campus, coords

G = synthetic_campus(30)
xy = coords(G)

print("nodes:", G.number_of_nodes())
print("edges:", G.number_of_edges())
print("connected:", nx.is_connected(G))
print("all cost >= length:", all(d["cost"] >= d["length"] - 1e-9 for _, _, d in G.edges(data=True)))
print("deterministic:", nx.utils.graphs_equal(G, synthetic_campus(30)))

fig, ax = plt.subplots(figsize=(7, 7))
ax.add_collection(LineCollection([(xy[u], xy[v]) for u, v in G.edges], colors="gray", linewidths=0.6))
ax.scatter(*xy.T, s=4)
ax.set_aspect("equal"); ax.autoscale()
plt.savefig("check_graph.png", dpi=120)
plt.show()