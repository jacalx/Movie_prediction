"""Build semantic embeddings similarity with a pretrained MiniLM model.

Run:  .venv/Scripts/python.exe build_semantic.py
Outputs: semantic_similarity.pkl, hybrid_similarity.pkl, and updates evaluation_summary.json
"""
import json
import pickle

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from build_model import evaluate_similarity

MODEL_NAME = "all-MiniLM-L6-v2"
CSV_PATH = "dataset/tmdb_2023_top10k.csv"


def main():
    movies = pickle.load(open("movies.pkl", "rb"))
    raw = pd.read_csv(CSV_PATH).set_index("movie_id")

    texts = []
    for _, row in movies.iterrows():
        m = raw.loc[row["movie_id"]]
        overview = str(m["overview"]) if pd.notna(m["overview"]) else ""
        keywords = str(m["keywords"]) if pd.notna(m["keywords"]) else ""
        texts.append(f"{overview} Keywords: {keywords}")

    print("Loading model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    print("Encoding", len(texts), "movies...")
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)

    semantic_sim = (embeddings @ embeddings.T).astype(np.float32)
    np.fill_diagonal(semantic_sim, 0.0)

    semantic_metrics = evaluate_similarity(semantic_sim, movies, top_k=5)
    print("Semantic (MiniLM):", semantic_metrics)

    weighted = pickle.load(open("similarity.pkl", "rb"))
    hybrid_sim = (0.65 * semantic_sim + 0.35 * weighted).astype(np.float32)
    np.fill_diagonal(hybrid_sim, 0.0)
    hybrid_metrics = evaluate_similarity(hybrid_sim, movies, top_k=5)
    print("Hybrid (Semantic + Genre):", hybrid_metrics)

    with open("semantic_similarity.pkl", "wb") as f:
        pickle.dump(semantic_sim, f)
    with open("hybrid_similarity.pkl", "wb") as f:
        pickle.dump(hybrid_sim, f)
    with open("semantic_embeddings.pkl", "wb") as f:
        pickle.dump(embeddings, f)

    summary = json.load(open("evaluation_summary.json"))
    names = {m["name"] for m in summary["models"]}
    for entry in [
        {"name": "Semantic Embeddings (MiniLM)", **semantic_metrics},
        {"name": "Hybrid (Semantic + Genre)", **hybrid_metrics},
    ]:
        if entry["name"] in names:
            summary["models"] = [entry if m["name"] == entry["name"] else m for m in summary["models"]]
        else:
            summary["models"].append(entry)
    json.dump(summary, open("evaluation_summary.json", "w", encoding="utf-8"), indent=2)

    # Spot checks
    for sample in ["Inception", "The Dark Knight", "Oppenheimer"]:
        matches = movies.index[movies["title"] == sample].tolist()
        if not matches:
            continue
        idx = matches[0]
        for label, mat in [("Semantic", semantic_sim), ("Hybrid", hybrid_sim)]:
            ranked = sorted(enumerate(mat[idx]), reverse=True, key=lambda x: x[1])[:5]
            recs = [movies.iloc[i]["title"] for i, s in ranked if i != idx][:5]
            print(f"{label} top 5 for {sample}: {', '.join(recs)}")


if __name__ == "__main__":
    main()
