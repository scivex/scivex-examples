use scivex::nlp::vectorize::TfidfVectorizer;

fn main() {
    println!("=== TF-IDF Vectorization ===\n");

    let documents = vec![
        "the cat sat on the mat",
        "the dog sat on the rug",
        "cats and dogs are pets",
        "the cat chased the dog",
        "pets are wonderful companions",
    ];

    println!("Documents:");
    for (i, doc) in documents.iter().enumerate() {
        println!("  {}: \"{}\"", i, doc);
    }

    // Fit and transform
    let mut vectorizer = TfidfVectorizer::new();
    vectorizer.fit(&documents).unwrap();
    let tfidf: scivex::prelude::Tensor<f64> = vectorizer.transform(&documents).unwrap();

    let vocab = vectorizer.vocabulary();
    println!("\nVocabulary size: {}", vocab.len());

    // Show vocabulary
    let mut words: Vec<(&String, &usize)> = vocab.iter().collect();
    words.sort_by_key(|&(_, idx)| *idx);
    println!("\nVocabulary:");
    for (word, idx) in &words {
        println!("  {}: {}", idx, word);
    }

    // Show TF-IDF matrix shape
    let shape = tfidf.shape();
    println!("\nTF-IDF matrix shape: {:?}", shape);

    // Top terms per document
    println!("\n--- Top 3 Terms per Document ---");
    let n_terms = shape[1];

    // Build word list from vocab
    let empty = String::new();
    let mut word_list: Vec<&String> = vec![&empty; vocab.len()];
    for (word, &idx) in vocab.iter() {
        word_list[idx] = word;
    }

    for doc_idx in 0..documents.len() {
        let row_start = doc_idx * n_terms;
        let mut row: Vec<(usize, f64)> = (0..n_terms)
            .map(|j| (j, tfidf.as_slice()[row_start + j]))
            .filter(|(_, v)| *v > 0.0)
            .collect();

        row.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let top3: Vec<String> = row.iter().take(3)
            .map(|(idx, score)| format!("{}({:.3})", word_list[*idx], score))
            .collect();
        println!("  Doc {}: {}", doc_idx, top3.join(", "));
    }
}
