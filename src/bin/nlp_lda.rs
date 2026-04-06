use scivex::nlp::lda::{LdaConfig, LdaModel};

fn main() {
    println!("=== LDA Topic Modeling ===\n");

    // Corpus of documents (each document is a list of tokens)
    let documents: Vec<Vec<&str>> = vec![
        vec!["machine", "learning", "algorithm", "data", "model", "training"],
        vec!["neural", "network", "deep", "learning", "training", "model"],
        vec!["data", "science", "analysis", "statistics", "model"],
        vec!["cat", "dog", "pet", "animal", "food", "home"],
        vec!["dog", "park", "walk", "animal", "pet", "play"],
        vec!["cat", "home", "sleep", "food", "pet", "animal"],
        vec!["stock", "market", "trading", "price", "investment"],
        vec!["investment", "portfolio", "risk", "market", "trading"],
        vec!["economy", "market", "price", "growth", "stock"],
    ];

    let doc_refs: Vec<&[&str]> = documents.iter().map(|d| d.as_slice()).collect();

    let config = LdaConfig::new()
        .with_n_topics(3)
        .with_alpha(0.1)
        .with_beta(0.01)
        .with_iterations(100)
        .with_seed(42);

    let mut model = LdaModel::new(config);
    model.fit(&doc_refs).unwrap();

    // Top words per topic
    println!("--- Top Words per Topic ---");
    for topic in 0..model.n_topics() {
        let top_words = model.top_words(topic, 5).unwrap();
        let words: Vec<String> = top_words.iter()
            .map(|(w, p)| format!("{}({:.3})", w, p))
            .collect();
        println!("  Topic {}: {}", topic, words.join(", "));
    }

    // Document-topic distribution
    println!("\n--- Document-Topic Distribution ---");
    let doc_labels = [
        "ML algorithm", "Neural nets", "Data science",
        "Cat/dog/pet", "Dog park", "Cat home",
        "Stock market", "Investment", "Economy",
    ];
    for (i, label) in doc_labels.iter().enumerate() {
        let dist = model.document_topic_distribution(i).unwrap();
        let probs: Vec<String> = dist.iter().map(|p| format!("{:.3}", p)).collect();
        println!("  Doc {} ({}): [{}]", i, label, probs.join(", "));
    }
}
