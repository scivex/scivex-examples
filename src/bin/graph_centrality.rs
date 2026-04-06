use scivex::graph::{Graph, DiGraph};
use scivex::graph::centrality::{degree_centrality, betweenness_centrality, pagerank};

fn main() {
    println!("=== Graph Centrality Measures ===\n");

    // Build a small social network (undirected)
    let mut g = Graph::<f64>::new();
    for _ in 0..7 { g.add_node(); }
    // Star-like topology centered on node 0
    let edges = vec![
        (0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0),
        (1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0), (5, 6, 1.0),
    ];
    for (u, v, w) in &edges {
        g.add_edge(*u, *v, *w).unwrap();
    }
    println!("Graph: {} nodes, {} edges\n", g.node_count(), g.edge_count());

    // 1. Degree centrality
    println!("--- Degree Centrality ---");
    let dc = degree_centrality(&g);
    for (i, c) in dc.iter().enumerate() {
        println!("  Node {}: {:.4}", i, c);
    }

    // 2. Betweenness centrality
    println!("\n--- Betweenness Centrality ---");
    let bc = betweenness_centrality(&g);
    for (i, c) in bc.iter().enumerate() {
        println!("  Node {}: {:.4}", i, c);
    }

    // 3. PageRank (on directed graph)
    println!("\n--- PageRank (Directed) ---");
    let mut dg = DiGraph::<f64>::new();
    for _ in 0..5 { dg.add_node(); }
    // Web-like link structure
    dg.add_edge(0, 1, 1.0).unwrap();
    dg.add_edge(0, 2, 1.0).unwrap();
    dg.add_edge(1, 2, 1.0).unwrap();
    dg.add_edge(2, 0, 1.0).unwrap();
    dg.add_edge(3, 2, 1.0).unwrap();
    dg.add_edge(4, 2, 1.0).unwrap();
    dg.add_edge(4, 3, 1.0).unwrap();

    // pagerank(graph, damping, max_iter, tol)
    let pr = pagerank(&dg, 0.85, 100, 1e-6).unwrap();
    println!("  DiGraph: {} nodes, {} edges", dg.node_count(), dg.edge_count());
    for (i, score) in pr.iter().enumerate() {
        println!("  Node {}: {:.6}", i, score);
    }
    println!("  Sum: {:.6}", pr.iter().sum::<f64>());
}
