import os
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class StoryRetriever:
    def __init__(self, file_path, chunk_size=150, overlap=30):
        self.file_path = file_path
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.cache_path = f"{self.file_path}.cache.pkl"

        if self._is_cache_valid():
            with open(self.cache_path, "rb") as f:
                cached_data = pickle.load(f)
                self.chunks = cached_data["chunks"]
                self.vectorizer = cached_data["vectorizer"]
                self.tfidf_matrix = cached_data["tfidf_matrix"]
        else:
            self.chunks = self._load_and_chunk()

            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=10000,
                ngram_range=(1, 2)
            )

            if self.chunks:
                self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks)
            else:
                self.tfidf_matrix = None

            if self.chunks and self.tfidf_matrix is not None:
                with open(self.cache_path, "wb") as f:
                    pickle.dump({
                        "chunks": self.chunks,
                        "vectorizer": self.vectorizer,
                        "tfidf_matrix": self.tfidf_matrix
                    }, f)

    def _is_cache_valid(self):
        if not os.path.exists(self.cache_path) or not os.path.exists(self.file_path):
            return False
        return os.path.getmtime(self.cache_path) > os.path.getmtime(self.file_path)


    def _load_and_chunk(self):
        if not os.path.exists(self.file_path):
            print(f"Dataset not found: {self.file_path}")
            return []

        try:
            with open(self.file_path, "r", encoding="utf-8") as f:
                full_text = f.read()

            words = full_text.split()

            chunks = []

            step = self.chunk_size - self.overlap

            for i in range(0, len(words), step):
                chunk = " ".join(words[i:i+self.chunk_size])

                if len(chunk.strip()) > 100:
                    chunks.append(chunk)

            return chunks

        except Exception as e:
            print("Error:", e)
            return []


    def retrieve(self, character, place, theme, top_n=3):

        if not self.chunks or self.tfidf_matrix is None:
            return []

        query = f"{character} {place} {theme}"

        query_vec = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vec,
            self.tfidf_matrix
        ).flatten()

        relevant_indices = np.where(similarities > 0)[0]

        if len(relevant_indices) == 0:
            return []

        top_indices = relevant_indices[
            np.argsort(
                similarities[relevant_indices]
            )[-top_n:][::-1]
        ]

        return [self.chunks[i] for i in top_indices]


if __name__ == "__main__":

    DATA_PATH = "Data/cleaned_merged_fairy_tales_without_eos.txt"

    retriever = StoryRetriever(DATA_PATH)

    print(f"Loaded {len(retriever.chunks)} story excerpts.")

    results = retriever.retrieve(
        "prince",
        "garden",
        "sacrifice"
    )

    for i, res in enumerate(results):
        print(f"\n[Excerpt {i+1}]")
        print(res[:300], "...")
