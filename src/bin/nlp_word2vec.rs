use scivex::prelude::*;
use scivex::nlp::word2vec::{Word2VecTrainer, Word2VecModel};

fn main() {
    println!("=== Word2Vec Training ===\n");

    // Training corpus - each sentence is a slice of words
    let corpus: Vec<Vec<&str>> = vec![
        vec!["the", "cat", "sat", "on", "the", "mat"],
        vec!["the", "dog", "sat", "on", "the", "rug"],
        vec!["cats", "and", "dogs", "are", "pets"],
        vec!["the", "cat", "chased", "the", "dog"],
        vec!["the", "dog", "barked", "at", "the", "cat"],
        vec!["pets", "are", "wonderful", "companions"],
        vec!["the", "mat", "is", "on", "the", "floor"],
        vec!["cats", "like", "to", "sit", "on", "mats"],
        vec!["dogs", "like", "to", "run", "outside"],
        vec!["the", "rug", "is", "soft", "and", "warm"],
    ];

    let corpus_refs: Vec<&[&str]> = corpus.iter().map(|s| s.as_slice()).collect();

    println!("Training on {} sentences\n", corpus.len());

    // Configure Word2Vec
    let config = Word2VecConfig {
        model: Word2VecModel::SkipGram,
        embedding_dim: 16,
        window_size: 2,
        min_count: 1,
        learning_rate: 0.025,
        epochs: 50,
        negative_samples: 5,
        seed: 42,
    };

    let mut trainer = Word2VecTrainer::new(config);
    let embeddings = trainer.train(&corpus_refs).unwrap();

    println!("Vocabulary size: {}", embeddings.vocab_size());
    println!("Embedding dim:   {}", embeddings.embedding_dim());

    // Get embeddings
    println!("\n--- Word Embeddings ---");
    for word in &["cat", "dog", "mat", "rug"] {
        if let Some(vec) = embeddings.get(word) {
            let slice = vec.as_slice();
            let first5: Vec<String> = slice.iter().take(5).map(|v| format!("{:.3}", v)).collect();
            println!("  {:<5}: [{}...]", word, first5.join(", "));
        }
    }

    // Most similar words
    println!("\n--- Most Similar Words ---");
    for word in &["cat", "dog", "mat"] {
        if let Ok(similar) = embeddings.most_similar(word, 3) {
            let pairs: Vec<String> = similar.iter()
                .map(|(w, score)| format!("{}({:.3})", w, score))
                .collect();
            println!("  {} → {}", word, pairs.join(", "));
        }
    }
}
