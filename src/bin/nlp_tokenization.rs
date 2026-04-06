use scivex::nlp::tokenize::{WhitespaceTokenizer, WordTokenizer, Tokenizer};
use scivex::nlp::text::ngrams;

fn main() {
    println!("=== NLP Tokenization ===\n");

    let text = "The quick brown fox jumps over the lazy dog. Dogs are friendly animals!";
    println!("Text: \"{}\"\n", text);

    // Whitespace tokenization
    let ws = WhitespaceTokenizer;
    let tokens = ws.tokenize(text);
    println!("Whitespace tokens ({}):", tokens.len());
    println!("  {:?}\n", tokens);

    // Word tokenization (handles punctuation)
    let wt = WordTokenizer::new();
    let words = wt.tokenize(text);
    println!("Word tokens ({}):", words.len());
    println!("  {:?}\n", words);

    // N-grams
    let bigrams = ngrams(&words, 2);
    println!("Bigrams ({}):", bigrams.len());
    for bg in bigrams.iter().take(5) {
        println!("  {:?}", bg);
    }

    let trigrams = ngrams(&words, 3);
    println!("\nTrigrams ({}):", trigrams.len());
    for tg in trigrams.iter().take(5) {
        println!("  {:?}", tg);
    }
}
