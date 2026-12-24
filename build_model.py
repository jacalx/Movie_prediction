"""Rebuild the recommender model artifacts from dataset/tmdb_2023_top10k.csv.

Run:  .venv/Scripts/python.exe build_model.py
Outputs: movies.pkl, similarity.pkl, similarity_bow.pkl, evaluation_summary.json
"""
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = "dataset/tmdb_2023_top10k.csv"
POSTER_BASE = "https://image.tmdb.org/t/p/w500"


def split_list(value):
    if not isinstance(value, str):
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def collapse_spaces(items):
    return [item.replace(" ", "") for item in items]


def to_similarity_f32(vectors):
    return cosine_similarity(vectors).astype(np.float32)


def evaluate_similarity(sim_matrix, df, top_k=5):
    genre_sets = [set(g) for g in df["genres_list"]]
    hit_rates = []
    jaccards = []
    top1_scores = []

    for idx, q_genres in enumerate(genre_sets):
        if not q_genres:
            continue
        scores = sim_matrix[idx]
        top_idx = np.argsort(scores)[-(top_k + 1):][::-1]
        rec_idx = [i for i in top_idx if i != idx][:top_k]

        top1_scores.append(float(scores[rec_idx[0]]))
        hits = 0
        jac_sum = 0.0
        for r in rec_idx:
            r_genres = genre_sets[r]
            inter = len(q_genres & r_genres)
            union = len(q_genres | r_genres)
            if inter > 0:
                hits += 1
            jac_sum += (inter / union) if union else 0.0
        hit_rates.append(hits / top_k)
        jaccards.append(jac_sum / top_k)

    return {
        "genre_hit_rate_at_5": round(float(np.mean(hit_rates)) * 100, 2),
        "mean_genre_jaccard_at_5": round(float(np.mean(jaccards)) * 100, 2),
        "avg_top1_cosine_pct": round(float(np.mean(top1_scores)) * 100, 2),
    }


def main():
    raw = pd.read_csv(CSV_PATH)
    print("Raw shape:", raw.shape)

    movies = raw.copy()
    movies["genres_list"] = movies["genres"].apply(split_list)
    movies["keywords_list"] = movies["keywords"].apply(split_list)
    movies["cast_list"] = movies["cast"].apply(lambda x: split_list(x)[:3])
    movies["director_list"] = movies["director"].apply(split_list)
    movies["director"] = movies["director_list"].apply(lambda x: x[0] if x else "Unknown")
    movies["release_year"] = movies["release_year"].fillna(0).astype(int).astype(str)
    movies["runtime"] = movies["runtime"].fillna(0).astype(int)
    movies["vote_average"] = movies["vote_average"].fillna(0.0).astype(float)
    movies["poster_url"] = movies["poster_path"].fillna("").apply(
        lambda p: f"{POSTER_BASE}{p}" if isinstance(p, str) and p.strip() else ""
    )

    movies["overview"] = movies["overview"].fillna("")
    keep = (
        (movies["overview"].str.len() > 0)
        & (movies["genres_list"].str.len() > 0)
        & (movies["cast_list"].str.len() > 0)
        & (movies["director_list"].str.len() > 0)
        & (movies["release_year"] != "0")
    )
    movies = movies[keep].reset_index(drop=True)

    # Disambiguate duplicate titles (e.g., remakes) using release year.
    dup_mask = movies["title"].duplicated(keep=False)
    if dup_mask.any():
        movies.loc[dup_mask, "title"] = (
            movies.loc[dup_mask, "title"] + " (" + movies.loc[dup_mask, "release_year"] + ")"
        )
        dup_mask = movies["title"].duplicated(keep=False)
        if dup_mask.any():
            counts = movies.groupby("title").cumcount()
            movies.loc[dup_mask, "title"] = (
                movies.loc[dup_mask, "title"] + " #" + (counts[dup_mask] + 1).astype(str)
            )
    print("Cleaned shape:", movies.shape)

    movies["overview_text"] = movies["overview"]
    overview_tokens = movies["overview"].apply(lambda x: x.split())
    genres_tokens = movies["genres_list"].apply(collapse_spaces)

    tags_list = (
        overview_tokens
        + genres_tokens
        + movies["keywords_list"].apply(collapse_spaces)
        + movies["cast_list"].apply(collapse_spaces)
        + movies["director_list"].apply(collapse_spaces)
    )

    new_df = movies[
        [
            "movie_id",
            "title",
            "release_year",
            "vote_average",
            "runtime",
            "director",
            "genres_list",
            "cast_list",
            "overview_text",
            "poster_url",
        ]
    ].copy()
    new_df["tags"] = tags_list.apply(lambda tokens: " ".join(tokens).lower())
    new_df["weighted_tags"] = (
        new_df["tags"]
        + " "
        + genres_tokens.apply(lambda gs: " ".join([g.lower() for g in gs] * 2))
    )

    print("Building Bag-of-Words similarity...")
    cv = CountVectorizer(max_features=5000, stop_words="english")
    bow_vectors = cv.fit_transform(new_df["tags"])
    similarity_bow = to_similarity_f32(bow_vectors)
    bow_metrics = evaluate_similarity(similarity_bow, new_df, top_k=5)
    print("Bag-of-Words:", bow_metrics)

    print("Building Plain TF-IDF similarity...")
    tfidf_plain = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_plain_vectors = tfidf_plain.fit_transform(new_df["tags"])
    similarity_tfidf_plain = to_similarity_f32(tfidf_plain_vectors)
    tfidf_plain_metrics = evaluate_similarity(similarity_tfidf_plain, new_df, top_k=5)
    print("Plain TF-IDF:", tfidf_plain_metrics)
    del similarity_tfidf_plain

    print("Building Weighted TF-IDF similarity...")
    tfidf_weighted = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_weighted_vectors = tfidf_weighted.fit_transform(new_df["weighted_tags"])
    similarity_weighted = to_similarity_f32(tfidf_weighted_vectors)
    tfidf_weighted_metrics = evaluate_similarity(similarity_weighted, new_df, top_k=5)
    print("Weighted TF-IDF:", tfidf_weighted_metrics)

    print("Vector matrix shape:", tfidf_weighted_vectors.shape)
    print("Similarity matrix shape:", similarity_weighted.shape, "dtype:", similarity_weighted.dtype)
    print(f"Memory per matrix: {similarity_weighted.nbytes / (1024 ** 2):.1f} MB")

    export_df = new_df.drop(columns=["weighted_tags"])
    with open("movies.pkl", "wb") as f:
        pickle.dump(export_df, f)
    with open("similarity.pkl", "wb") as f:
        pickle.dump(similarity_weighted, f)
    with open("similarity_bow.pkl", "wb") as f:
        pickle.dump(similarity_bow, f)

    summary = {
        "num_movies": int(len(export_df)),
        "vocab_size": 5000,
        "models": [
            {"name": "Bag-of-Words", **bow_metrics},
            {"name": "Plain TF-IDF", **tfidf_plain_metrics},
            {"name": "Weighted TF-IDF", **tfidf_weighted_metrics},
        ],
    }
    with open("evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Exported movies.pkl, similarity.pkl, similarity_bow.pkl, evaluation_summary.json")

    for sample in ["Inception", "The Dark Knight", "Oppenheimer"]:
        matches = export_df.index[export_df["title"] == sample].tolist()
        if not matches:
            print(f"\n'{sample}' not found (or has a year suffix)")
            continue
        idx = matches[0]
        scores = similarity_weighted[idx]
        ranked = sorted(enumerate(scores), reverse=True, key=lambda x: x[1])
        recs = [(export_df.iloc[i]["title"], round(float(s) * 100, 1)) for i, s in ranked if i != idx][:5]
        print(f"\nTop 5 for '{sample}':")
        for t, p in recs:
            print(f"  - {t} ({p}%)")


if __name__ == "__main__":
    main()
