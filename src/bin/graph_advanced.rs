use scivex::graph::prelude::*;

fn main() {
    println!("=== Advanced Graph Algorithms ===\n");

    // Directed graph for topological sort
    let mut dg = DiGraph::<f64>::new();
    for _ in 0..6 {
        dg.add_node();
    }
    // DAG edges: 5->2, 5->0, 4->0, 4->1, 2->3, 3->1
    dg.add_edge(5, 2, 1.0).unwrap();
    dg.add_edge(5, 0, 1.0).unwrap();
    dg.add_edge(4, 0, 1.0).unwrap();
    dg.add_edge(4, 1, 1.0).unwrap();
    dg.add_edge(2, 3, 1.0).unwrap();
    dg.add_edge(3, 1, 1.0).unwrap();

    let topo = scivex::graph::traversal::topological_sort(&dg).unwrap();
    println!("Topological sort: {:?}", topo);

    // Strongly connected components
    let mut dg2 = DiGraph::<f64>::new();
    for _ in 0..5 {
        dg2.add_node();
    }
    dg2.add_edge(0, 1, 1.0).unwrap();
    dg2.add_edge(1, 2, 1.0).unwrap();
    dg2.add_edge(2, 0, 1.0).unwrap(); // cycle: 0->1->2->0
    dg2.add_edge(1, 3, 1.0).unwrap();
    dg2.add_edge(3, 4, 1.0).unwrap();
    dg2.add_edge(4, 3, 1.0).unwrap(); // cycle: 3->4->3

    let sccs = scivex::graph::connectivity::strongly_connected_components(&dg2);
    println!("\nStrongly connected components: {:?}", sccs);

    // Bellman-Ford (handles negative weights)
    let mut g = Graph::<f64>::new();
    for _ in 0..4 {
        g.add_node();
    }
    g.add_edge(0, 1, 1.0).unwrap();
    g.add_edge(1, 2, 3.0).unwrap();
    g.add_edge(0, 2, 10.0).unwrap();
    g.add_edge(2, 3, 2.0).unwrap();

    let result = scivex::graph::shortest::bellman_ford(&g, 0).unwrap();
    println!("\nBellman-Ford from node 0:");
    println!("  Distances: {:?}", result.distances);
}
