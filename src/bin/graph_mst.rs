use scivex::graph::prelude::*;

fn main() {
    println!("=== Minimum Spanning Tree ===\n");

    // Create a weighted undirected graph
    let mut g = Graph::<f64>::new();
    for _ in 0..6 {
        g.add_node();
    }

    // Add edges with weights
    let edges = [
        (0, 1, 7.0), (0, 2, 9.0), (0, 5, 14.0),
        (1, 2, 10.0), (1, 3, 15.0),
        (2, 3, 11.0), (2, 5, 2.0),
        (3, 4, 6.0),
        (4, 5, 9.0),
    ];
    for &(u, v, w) in &edges {
        g.add_edge(u, v, w).unwrap();
    }
    println!("Graph: {} nodes, {} edges", g.node_count(), g.edge_count());

    // Kruskal's algorithm
    let mst = scivex::graph::mst::kruskal(&g).unwrap();
    println!("\nKruskal's MST:");
    println!("  Total weight: {:.1}", mst.total_weight);
    println!("  Edges: {:?}", mst.edges);

    // Prim's algorithm
    let mst2 = scivex::graph::mst::prim(&g).unwrap();
    println!("\nPrim's MST:");
    println!("  Total weight: {:.1}", mst2.total_weight);
    println!("  Edges: {:?}", mst2.edges);
}
