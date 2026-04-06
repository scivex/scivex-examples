use scivex::nlp::sentiment::SentimentAnalyzer;
use scivex::nlp::text::{stopwords, remove_stopwords};

fn main() {
    println!("=== NLP: Sentiment & Text Processing ===\n");

    // Sentiment analysis
    let analyzer = SentimentAnalyzer::new();

    let texts = [
        "This product is absolutely wonderful and amazing!",
        "Terrible experience, very disappointed and angry.",
        "The weather is okay today, nothing special.",
        "I love this beautiful sunset, so peaceful and happy.",
        "Awful service, worst restaurant I've ever been to.",
    ];

    println!("Sentiment Analysis:");
    for text in &texts {
        let result = analyzer.analyze(text);
        let sentiment = if result.polarity > 0.1 {
            "Positive"
        } else if result.polarity < -0.1 {
            "Negative"
        } else {
            "Neutral"
        };
        println!("  [{:>8}] ({:+.2}) {}", sentiment, result.polarity, text);
    }

    // Stop word removal
    println!("\nStop Words:");
    let sw = stopwords();
    println!("  Total stop words: {}", sw.len());
    println!("  Examples: {:?}", &sw[..5]);

    let tokens = vec!["the", "quick", "brown", "fox", "is", "very", "fast"];
    let filtered = remove_stopwords(&tokens);
    println!("\n  Before: {:?}", tokens);
    println!("  After:  {:?}", filtered);
}
