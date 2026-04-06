use scivex::graph::{Graph, DiGraph};
use scivex::graph::shortest::dijkstra;
use scivex::graph::centrality::pagerank;
use scivex::graph::connectivity::connected_components;

fn main() {
    println!("=== Graph Algorithms ===\n");

    // Weighted directed graph for shortest paths and PageRank
    let mut dg = DiGraph::<f64>::new();
    for _ in 0..5 {
        dg.add_node();
    }
    dg.add_edge(0, 1, 4.0).unwrap();
    dg.add_edge(0, 2, 1.0).unwrap();
    dg.add_edge(2, 1, 2.0).unwrap();
    dg.add_edge(1, 3, 1.0).unwrap();
    dg.add_edge(2, 3, 5.0).unwrap();
    dg.add_edge(3, 4, 3.0).unwrap();

    // PageRank
    let pr = pagerank(&dg, 0.85, 50, 1e-6).unwrap();
    println!("PageRank (damping=0.85, 50 iters):");
    for (node, rank) in pr.iter().enumerate() {
        println!("  node {}: {:.4}", node, rank);
    }

    // Undirected graph for Dijkstra and connected components
    let mut g = Graph::<f64>::new();
    for _ in 0..6 {
        g.add_node();
    }
    g.add_edge(0, 1, 4.0).unwrap();
    g.add_edge(0, 2, 1.0).unwrap();
    g.add_edge(2, 1, 2.0).unwrap();
    g.add_edge(1, 3, 1.0).unwrap();
    g.add_edge(3, 4, 3.0).unwrap();
    // Node 5 is isolated

    // Dijkstra shortest path
    let result = dijkstra(&g, 0).unwrap();
    println!("\nDijkstra from node 0:");
    for (node, d) in result.distances.iter().enumerate() {
        println!("  -> node {}: distance = {:.1}", node, d);
    }

    // Connected components
    let components = connected_components(&g);
    println!("\nConnected components: {} components", components.len());
    for (i, comp) in components.iter().enumerate() {
        println!("  Component {}: {:?}", i, comp);
    }
}
