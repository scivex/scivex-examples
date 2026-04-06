use scivex::nlp::pos::HmmPosTagger;

fn main() {
    println!("=== Part-of-Speech Tagging ===\n");

    let tagger = HmmPosTagger::new();

    // 1. Tag individual sentences
    let sentences = vec![
        "the quick brown fox jumps over the lazy dog",
        "scientists discovered a new species in the ocean",
        "she ran quickly to the store and bought groceries",
    ];

    for sentence in &sentences {
        let tags = tagger.tag_str(sentence);
        println!("\"{}\"", sentence);
        let tagged: Vec<String> = tags.iter()
            .map(|(word, tag)| format!("{}/{:?}", word, tag))
            .collect();
        println!("  {}\n", tagged.join(" "));
    }

    // 2. Tag with token slice
    println!("--- Token-based Tagging ---");
    let tokens = vec!["cats", "are", "wonderful", "pets"];
    let tags = tagger.tag(&tokens);
    for (word, tag) in &tags {
        println!("  {:<15} → {:?}", word, tag);
    }

    // 3. Count POS distribution
    println!("\n--- POS Distribution ---");
    let long_text = "the cat sat on the mat and the dog barked loudly at the door";
    let all_tags = tagger.tag_str(long_text);
    let mut counts = std::collections::HashMap::new();
    for (_, tag) in &all_tags {
        *counts.entry(tag).or_insert(0) += 1;
    }
    let mut sorted: Vec<_> = counts.iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(a.1));
    for (tag, count) in sorted {
        println!("  {:?}: {}", tag, count);
    }
}
