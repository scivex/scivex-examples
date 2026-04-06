use scivex::graph::{Graph, DiGraph};
use scivex::graph::connectivity::{connected_components, is_connected, strongly_connected_components, is_strongly_connected};
use scivex::graph::community::label_propagation;

fn main() {
    println!("=== Graph Connectivity & Community Detection ===\n");

    // 1. Connected components (undirected)
    println!("--- Connected Components ---");
    let mut g = Graph::<f64>::new();
    for _ in 0..8 { g.add_node(); }
    // Two clusters: {0,1,2,3} and {4,5,6,7}
    g.add_edge(0, 1, 1.0).unwrap();
    g.add_edge(1, 2, 1.0).unwrap();
    g.add_edge(2, 3, 1.0).unwrap();
    g.add_edge(0, 3, 1.0).unwrap();
    g.add_edge(4, 5, 1.0).unwrap();
    g.add_edge(5, 6, 1.0).unwrap();
    g.add_edge(6, 7, 1.0).unwrap();

    println!("  Graph: {} nodes, {} edges", g.node_count(), g.edge_count());
    println!("  Connected: {}", is_connected(&g));

    let components = connected_components(&g);
    println!("  Components: {} found", components.len());
    for (i, comp) in components.iter().enumerate() {
        println!("    Component {}: {:?}", i, comp);
    }

    // Connect the two clusters
    g.add_edge(3, 4, 1.0).unwrap();
    println!("\n  After adding edge 3-4:");
    println!("  Connected: {}", is_connected(&g));
    let components2 = connected_components(&g);
    println!("  Components: {}", components2.len());

    // 2. Strongly connected components (directed)
    println!("\n--- Strongly Connected Components ---");
    let mut dg = DiGraph::<f64>::new();
    for _ in 0..5 { dg.add_node(); }
    dg.add_edge(0, 1, 1.0).unwrap();
    dg.add_edge(1, 2, 1.0).unwrap();
    dg.add_edge(2, 0, 1.0).unwrap(); // cycle: 0→1→2→0
    dg.add_edge(2, 3, 1.0).unwrap();
    dg.add_edge(3, 4, 1.0).unwrap();

    println!("  DiGraph: {} nodes, {} edges", dg.node_count(), dg.edge_count());
    println!("  Strongly connected: {}", is_strongly_connected(&dg));

    let sccs = strongly_connected_components(&dg);
    println!("  SCCs: {} found", sccs.len());
    for (i, scc) in sccs.iter().enumerate() {
        println!("    SCC {}: {:?}", i, scc);
    }

    // 3. Community detection
    println!("\n--- Community Detection (Label Propagation) ---");
    let communities = label_propagation(&g, 100);
    println!("  Communities found: {}", communities.n_communities);
    println!("  Labels: {:?}", communities.labels);
}
