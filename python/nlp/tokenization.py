"""NLP Basics — Tokenization, Stopwords, N-grams, TF-IDF, and Similarity with pyscivex."""

import pyscivex as sv


def main():
    print("=== NLP Text Processing ===\n")

    text = "The quick brown fox jumps over the lazy dog. The dog barked at the fox."

    # --- Word Tokenization ---
    print("--- Word Tokenization ---")
    tokens = sv.nlp.word_tokenize(text)
    print(f"Input:  {text}")
    print(f"Tokens: {tokens}")
    print(f"Count:  {len(tokens)}\n")

    # --- Stopword Removal ---
    print("--- Stopword Removal ---")
    filtered = sv.nlp.remove_stopwords(tokens)
    print(f"Before: {tokens}")
    print(f"After:  {filtered}\n")

    # --- N-grams ---
    print("--- N-grams ---")
    bigrams = sv.nlp.ngrams(filtered, n=2)
    trigrams = sv.nlp.ngrams(filtered, n=3)
    print(f"Bigrams:  {bigrams}")
    print(f"Trigrams: {trigrams}\n")

    # --- TF-IDF Vectorization ---
    print("--- TF-IDF Vectorization ---")
    documents = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with many layers",
        "Natural language processing deals with text and speech",
        "Artificial intelligence encompasses machine learning and deep learning",
    ]
    vectorizer = sv.nlp.TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    vocab = vectorizer.vocabulary()
    print(f"Documents:  {len(documents)}")
    print(f"Vocabulary: {len(vocab)} terms")
    print(f"Matrix shape: {tfidf_matrix.shape}")
    top_terms = sorted(vocab.items(), key=lambda x: x[1])[:8]
    print(f"Sample terms: {[t for t, _ in top_terms]}\n")

    # --- Cosine Similarity ---
    print("--- Cosine Similarity ---")
    print("Pairwise document similarity:")
    for i in range(len(documents)):
        for j in range(i + 1, len(documents)):
            sim = sv.nlp.cosine_sim(tfidf_matrix[i], tfidf_matrix[j])
            label_i = documents[i][:40]
            label_j = documents[j][:40]
            print(f"  Doc {i} vs Doc {j}: {sim:.4f}")
    print()

    most_similar = max(
        ((i, j) for i in range(len(documents)) for j in range(i + 1, len(documents))),
        key=lambda pair: sv.nlp.cosine_sim(tfidf_matrix[pair[0]], tfidf_matrix[pair[1]]),
    )
    sim_val = sv.nlp.cosine_sim(tfidf_matrix[most_similar[0]], tfidf_matrix[most_similar[1]])
    print(f"Most similar pair: Doc {most_similar[0]} & Doc {most_similar[1]} ({sim_val:.4f})")


if __name__ == "__main__":
    main()
