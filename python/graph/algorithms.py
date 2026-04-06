"""Graph Algorithms — BFS, DFS, Dijkstra, PageRank, and Components with pyscivex."""
import pyscivex as sv


def main():
    print("=== Graph Algorithms ===\n")

    # --- Build an Undirected Graph ---
    print("--- Building Undirected Graph (10 nodes) ---")
    g = sv.graph.Graph()
    for _ in range(10):
        g.add_node()
    edges = [
        (0, 1, 4.0), (0, 2, 1.0), (1, 3, 2.0), (1, 4, 5.0),
        (2, 3, 8.0), (2, 5, 3.0), (3, 6, 1.0), (4, 7, 6.0),
        (5, 6, 2.0), (6, 7, 3.0), (7, 8, 1.0), (8, 9, 2.0),
    ]
    for u, v, w in edges:
        g.add_edge(u, v, w)
    print(f"Nodes: {g.node_count}")
    print(f"Edges: {g.edge_count}\n")

    # --- BFS Traversal ---
    print("--- BFS from node 0 ---")
    bfs_order = g.bfs(0)
    print(f"Visit order: {bfs_order}\n")

    # --- DFS Traversal ---
    print("--- DFS from node 0 ---")
    dfs_order = g.dfs(0)
    print(f"Visit order: {dfs_order}\n")

    # --- Dijkstra Shortest Path ---
    print("--- Dijkstra shortest paths from node 0 ---")
    distances, predecessors = g.dijkstra(0)
    for node in range(10):
        print(f"  0 -> {node}: {distances[node]:.1f}")
    print()

    # --- Connected Components ---
    print("--- Connected Components ---")
    components = g.connected_components()
    print(f"Number of components: {len(components)}")
    for i, comp in enumerate(components):
        print(f"  Component {i}: {sorted(comp)}")
    print()

    # --- Betweenness Centrality ---
    print("--- Betweenness Centrality ---")
    bc = g.betweenness_centrality()
    for node in range(10):
        print(f"  Node {node}: {bc[node]:.4f}")
    print()

    # --- PageRank on a Directed Graph ---
    print("--- PageRank (Directed Graph) ---")
    dg = sv.graph.DiGraph()
    for _ in range(10):
        dg.add_node()
    directed_edges = [
        (0, 1), (0, 2), (1, 3), (2, 1), (2, 3),
        (3, 0), (3, 4), (4, 2), (4, 5), (5, 3),
        (6, 5), (6, 7), (7, 8), (8, 6), (9, 8),
    ]
    for u, v in directed_edges:
        dg.add_edge(u, v, 1.0)
    print(f"Directed nodes: {dg.node_count}")
    print(f"Directed edges: {dg.edge_count}")

    ranks = dg.pagerank()
    ranked = sorted(enumerate(ranks), key=lambda x: -x[1])
    print("PageRank scores:")
    for node, score in ranked:
        print(f"  Node {node}: {score:.4f}")


if __name__ == "__main__":
    main()
