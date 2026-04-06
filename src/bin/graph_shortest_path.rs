use scivex::graph::Graph;
use scivex::graph::shortest::{dijkstra, floyd_warshall};

fn main() {
    println!("=== Shortest Path Algorithms ===\n");

    // Build weighted graph
    let mut g = Graph::<f64>::new();
    for _ in 0..6 { g.add_node(); }

    // Weighted edges
    let edges = vec![
        (0, 1, 7.0), (0, 2, 9.0), (0, 5, 14.0),
        (1, 2, 10.0), (1, 3, 15.0),
        (2, 3, 11.0), (2, 5, 2.0),
        (3, 4, 6.0),
        (4, 5, 9.0),
    ];
    for (u, v, w) in &edges {
        g.add_edge(*u, *v, *w).unwrap();
    }
    println!("Graph: {} nodes, {} edges\n", g.node_count(), g.edge_count());

    // 1. Dijkstra from node 0
    println!("--- Dijkstra (source=0) ---");
    let result = dijkstra(&g, 0).unwrap();
    for (i, dist) in result.distances.iter().enumerate() {
        let pred = match result.predecessors[i] {
            Some(p) => format!("{}", p),
            None => "–".to_string(),
        };
        println!("  Node {}: dist={:.1}, parent={}", i, dist, pred);
    }

    // Reconstruct path from 0 to 4
    if let Some(path) = result.path_to(0, 4) {
        let path_str: Vec<String> = path.iter().map(|n| n.to_string()).collect();
        println!("  Path 0→4: {}", path_str.join(" → "));
    }

    // 2. Floyd-Warshall (all pairs)
    println!("\n--- Floyd-Warshall (All Pairs) ---");
    let dist_matrix = floyd_warshall(&g).unwrap();
    print!("     ");
    for j in 0..g.node_count() { print!("{:>6}", j); }
    println!();
    for i in 0..g.node_count() {
        print!("  {}: ", i);
        for j in 0..g.node_count() {
            let d = dist_matrix[i][j];
            if d == f64::INFINITY {
                print!("{:>6}", "inf");
            } else {
                print!("{:>6.1}", d);
            }
        }
        println!();
    }
}
