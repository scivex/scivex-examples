use scivex::nlp::stem::PorterStemmer;

fn main() {
    println!("=== Porter Stemming ===\n");

    let stemmer = PorterStemmer;

    let words = vec![
        "running", "runs", "runner", "ran",
        "computing", "computer", "computed", "computation",
        "happily", "happiness", "happy",
        "organization", "organize", "organized", "organizing",
        "generalization", "generalize", "generalized",
        "effectively", "effective", "effectiveness",
    ];

    println!("{:<20} → {:<20}", "Word", "Stem");
    println!("{:-<20}---{:-<20}", "", "");

    for word in &words {
        let stem = stemmer.stem(word);
        println!("{:<20} → {:<20}", word, stem);
    }
}
