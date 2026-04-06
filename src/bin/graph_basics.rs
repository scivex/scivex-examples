use scivex::graph::{Graph, traversal::{bfs, dfs}, connectivity::is_connected};

fn main() {
    println!("=== Graph Basics ===\n");

    // Create an undirected graph
    let mut g = Graph::<f64>::new();

    // Add nodes
    for _ in 0..6 {
        g.add_node();
    }

    // Add edges
    g.add_edge(0, 1, 1.0).unwrap();
    g.add_edge(0, 2, 1.0).unwrap();
    g.add_edge(1, 3, 1.0).unwrap();
    g.add_edge(2, 3, 1.0).unwrap();
    g.add_edge(3, 4, 1.0).unwrap();
    g.add_edge(4, 5, 1.0).unwrap();

    println!("Graph: {} nodes, {} edges", g.node_count(), g.edge_count());
    println!("Node 0 neighbors: {:?}", g.neighbors(0).unwrap());
    println!("Node 3 degree: {}\n", g.degree(3).unwrap());

    // BFS traversal from node 0
    let bfs_order = bfs(&g, 0).unwrap();
    println!("BFS from node 0: {:?}", bfs_order);

    // DFS traversal from node 0
    let dfs_order = dfs(&g, 0).unwrap();
    println!("DFS from node 0: {:?}", dfs_order);

    // Check connectivity
    println!("\nIs connected: {}", is_connected(&g));
}
