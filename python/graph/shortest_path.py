"""Graph shortest path and centrality with pyscivex."""
import pyscivex as sv

# Build a small weighted graph
g = sv.graph.Graph()
for _ in range(6):
    g.add_node()

# Add edges (undirected weighted)
edges = [
    (0, 1, 1.0), (0, 2, 4.0), (1, 2, 2.0),
    (1, 3, 5.0), (2, 3, 1.0), (3, 4, 3.0),
    (4, 5, 1.0), (2, 5, 7.0),
]
for u, v, w in edges:
    g.add_edge(u, v, w)

print(f"Graph: {g.node_count} nodes, {g.edge_count} edges")

# Dijkstra shortest path from node 0
distances = g.dijkstra(0)
print(f"\nDijkstra from node 0:")
print(f"  Distances: {distances}")

# BFS traversal
bfs_order = g.bfs(0)
print(f"\nBFS from node 0: {bfs_order}")

# DFS traversal
dfs_order = g.dfs(0)
print(f"DFS from node 0: {dfs_order}")

# Connectivity
print(f"\nConnected: {g.is_connected}")

# Betweenness centrality
bc = g.betweenness_centrality()
print(f"\nBetweenness centrality:")
for i, c in enumerate(bc):
    print(f"  Node {i}: {c:.4f}")
