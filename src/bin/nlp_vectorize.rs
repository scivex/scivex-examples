use scivex::prelude::*;
use scivex::nlp::vectorize::TfidfVectorizer;

fn main() {
    println!("=== Text Vectorization ===\n");

    let documents = vec![
        "the cat sat on the mat",
        "the dog sat on the log",
        "cats and dogs are friends",
    ];

    println!("Documents:");
    for (i, doc) in documents.iter().enumerate() {
        println!("  {}: \"{}\"", i, doc);
    }

    // TF-IDF vectorization
    let mut vectorizer = TfidfVectorizer::new();
    vectorizer.fit(&documents).unwrap();
    let tfidf: Tensor<f64> = vectorizer.transform(&documents).unwrap();

    println!("\nVocabulary ({} terms):", vectorizer.vocabulary().len());
    let mut vocab: Vec<_> = vectorizer.vocabulary().iter().collect();
    vocab.sort_by_key(|(_, idx)| **idx);
    for (term, idx) in &vocab {
        println!("  [{}] {}", idx, term);
    }

    println!("\nTF-IDF matrix shape: {:?}", tfidf.shape());
}
