use scivex::graph::DiGraph;
use scivex::graph::flow::max_flow;

fn main() {
    println!("=== Network Max Flow ===\n");

    // Classic max-flow example
    //   0 → 1 (cap 10)
    //   0 → 2 (cap 10)
    //   1 → 2 (cap 2)
    //   1 → 3 (cap 4)
    //   1 → 4 (cap 8)
    //   2 → 4 (cap 9)
    //   3 → 5 (cap 10)
    //   4 → 3 (cap 6)
    //   4 → 5 (cap 10)

    let mut g = DiGraph::<f64>::new();
    for _ in 0..6 { g.add_node(); }

    g.add_edge(0, 1, 10.0).unwrap();
    g.add_edge(0, 2, 10.0).unwrap();
    g.add_edge(1, 2, 2.0).unwrap();
    g.add_edge(1, 3, 4.0).unwrap();
    g.add_edge(1, 4, 8.0).unwrap();
    g.add_edge(2, 4, 9.0).unwrap();
    g.add_edge(3, 5, 10.0).unwrap();
    g.add_edge(4, 3, 6.0).unwrap();
    g.add_edge(4, 5, 10.0).unwrap();

    println!("DiGraph: {} nodes, {} edges", g.node_count(), g.edge_count());
    println!("Source: 0, Sink: 5\n");

    let result = max_flow(&g, 0, 5).unwrap();
    println!("Maximum flow: {:.1}", result.max_flow);
    println!("(Expected: 19.0)");
}
