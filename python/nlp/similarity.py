"""Text similarity and vectorization with pyscivex."""
import pyscivex as sv

# Tokenization
text = "The quick brown fox jumps over the lazy dog"
tokens = sv.nlp.word_tokenize(text)
print(f"Tokens: {tokens}")

# TF-IDF vectorization
docs = [
    "machine learning is great",
    "deep learning uses neural networks",
    "natural language processing with transformers",
    "machine learning and deep learning overlap",
]
tfidf = sv.nlp.TfidfVectorizer()
tfidf.fit(docs)
vec = tfidf.transform([docs[0]])
print(f"\nTF-IDF vector for '{docs[0]}':")
print(f"  Computed")

# Cosine similarity (flatten 2D transform output to 1D)
v1 = sv.Tensor(tfidf.transform([docs[0]]).tolist()[0])
v2 = sv.Tensor(tfidf.transform([docs[3]]).tolist()[0])
sim = sv.nlp.cosine_sim(v1, v2)
print(f"\nCosine similarity between doc 0 and doc 3: {sim:.4f}")

# Edit distance
d = sv.nlp.edit_distance("kitten", "sitting")
print(f"\nEdit distance('kitten', 'sitting') = {d}")
