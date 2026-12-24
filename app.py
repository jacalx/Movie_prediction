import json
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Movie recommender — Content-based ML",
    page_icon=":material/movie:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_movies() -> pd.DataFrame:
    with open(BASE_DIR / "movies.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_similarity_matrix(filename: str) -> np.ndarray | None:
    path = BASE_DIR / filename
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_evaluation_summary() -> dict[str, Any] | None:
    path = BASE_DIR / "evaluation_summary.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def recommend_movies(
    movie_title: str,
    movies_df: pd.DataFrame,
    sim_matrix: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    matches = movies_df.index[movies_df["title"] == movie_title].tolist()
    if not matches:
        return []
    movie_idx = matches[0]
    scores = sim_matrix[movie_idx]
    ranked = sorted(enumerate(scores), reverse=True, key=lambda x: x[1])
    top_indices = [(idx, float(score)) for idx, score in ranked if idx != movie_idx][:top_k]
    top_score = top_indices[0][1] if top_indices else 0.0

    results: list[dict[str, Any]] = []
    for rank, (idx, score) in enumerate(top_indices, start=1):
        row = movies_df.iloc[idx]
        # Relative match: the best result is 100%, others are scaled to it.
        relative = (score / top_score) if top_score > 0 else 0.0
        results.append(
            {
                "rank": rank,
                "title": row["title"],
                "similarity_share": relative,
                "similarity_pct": round(relative * 100, 1),
                "cosine_pct": round(score * 100, 1),
                "release_year": row.get("release_year", ""),
                "vote_average": float(row.get("vote_average", 0.0)),
                "runtime": int(row.get("runtime", 0)),
                "director": row.get("director", "Unknown"),
                "genres": row.get("genres_list", []),
                "cast": row.get("cast_list", []),
                "overview": row.get("overview_text", ""),
                "poster_url": row.get("poster_url", ""),
            }
        )
    return results


def pick_random_movie() -> None:
    titles = st.session_state.get("movie_titles", [])
    if titles:
        st.session_state["selected_movie"] = random.choice(titles)


MATRIX_FILES = {
    "Best match (Story + Genre)": "hybrid_similarity.pkl",
    "By genre": "similarity.pkl",
    "By story": "semantic_similarity.pkl",
    "By words": "similarity_bow.pkl",
}
DEFAULT_MODEL = "Best match (Story + Genre)"

# Plain-English labels for model names that come from evaluation_summary.json.
FRIENDLY_NAMES = {
    "Bag-of-Words": "By words",
    "Plain TF-IDF": "By words (weighted)",
    "Weighted TF-IDF": "By genre",
    "Semantic (MiniLM)": "By story",
    "Semantic Embeddings (MiniLM)": "By story",
    "Hybrid (Semantic + Genre)": "Best match (Story + Genre)",
}

movies = load_movies()
sim_weighted = load_similarity_matrix("similarity.pkl")
eval_summary = load_evaluation_summary()

if sim_weighted is None:
    st.error(
        "Missing `similarity.pkl` in the project directory. Run `notebook.ipynb` first to generate model artifacts.",
        icon=":material/error:",
    )
    st.stop()

movie_titles = movies["title"].tolist()
st.session_state["movie_titles"] = movie_titles
default_title = "Avatar" if "Avatar" in movie_titles else movie_titles[0]
st.session_state.setdefault("selected_movie", default_title)

st.title("Movie recommendation system", icon=":material/movie:")
st.caption(
    f"Content-based ML recommender across {len(movies):,} popular TMDB movies "
    f"({movies['release_year'].min()}–{movies['release_year'].max()}) "
    "using NLP feature engineering and cosine similarity."
)

rec_tab, flow_tab, eval_tab = st.tabs(
    [
        ":material/auto_awesome: Recommender",
        ":material/account_tree: Pipeline & flow",
        ":material/analytics: Model evaluation",
    ],
    key="main_tabs",
    on_change="rerun",
)

if rec_tab.open:
    with rec_tab:
        available_models = [
            name for name, filename in MATRIX_FILES.items() if (BASE_DIR / filename).exists()
        ] or ["By genre"]
        default_model = DEFAULT_MODEL if DEFAULT_MODEL in available_models else available_models[0]

        with st.container(horizontal=True, vertical_alignment="bottom"):
            selected_movie = st.selectbox(
                "Choose a movie",
                movie_titles,
                key="selected_movie",
            )
            model_choice = (
                st.segmented_control(
                    "Match method",
                    available_models,
                    default=default_model,
                    key="model_choice",
                )
                or default_model
            )
            top_k = (
                st.segmented_control(
                    "Recommendations",
                    [5, 8, 10],
                    default=5,
                    key="top_k",
                )
                or 5
            )
            st.button(
                "Surprise me",
                icon=":material/shuffle:",
                on_click=pick_random_movie,
                key="random_movie_btn",
            )

        active_sim = load_similarity_matrix(MATRIX_FILES.get(model_choice, "similarity.pkl"))
        if active_sim is None:
            active_sim = sim_weighted

        selected_row = movies[movies["title"] == selected_movie].iloc[0]
        selected_genres = set(selected_row.get("genres_list", []))

        with st.container(border=True):
            year = selected_row.get("release_year", "")
            rating = float(selected_row.get("vote_average", 0.0))
            runtime = int(selected_row.get("runtime", 0))
            director = selected_row.get("director", "Unknown")
            cast = ", ".join(selected_row.get("cast_list", [])) or "N/A"

            poster_col, info_col = st.columns([1, 4], vertical_alignment="top")
            with poster_col:
                if selected_row.get("poster_url"):
                    st.image(selected_row["poster_url"], width=180)
            with info_col:
                st.subheader(
                    f"{selected_row['title']} ({year})" if year else selected_row["title"]
                )
                st.caption(
                    f"Director: {director}  |  Cast: {cast}  |  Rating: {rating:.1f}/10  |  Runtime: {runtime} min"
                )
                genres_list = selected_row.get("genres_list", [])
                if genres_list:
                    st.markdown(" ".join(f":blue-badge[{g}]" for g in genres_list))
                st.write(selected_row.get("overview_text", ""))

        recommendations = recommend_movies(
            selected_movie, movies, active_sim, top_k=int(top_k)
        )

        st.subheader(f"Top {len(recommendations)} similar movies ({model_choice})")

        grid = st.grid(2, gap="medium")
        for rec in recommendations:
            with grid.cell():
                with st.container(border=True, height="stretch"):
                    poster_col, body_col = st.columns([1, 4], vertical_alignment="top")
                    with poster_col:
                        if rec.get("poster_url"):
                            st.image(rec["poster_url"], width=105)
                    with body_col:
                        title_label = (
                            f"#{rec['rank']} {rec['title']} ({rec['release_year']})"
                            if rec["release_year"]
                            else f"#{rec['rank']} {rec['title']}"
                        )
                        st.markdown(f"**{title_label}**")
                        badge_color = (
                            "green"
                            if rec["similarity_pct"] >= 85
                            else "blue" if rec["similarity_pct"] >= 70 else "gray"
                        )
                        st.badge(f"{rec['similarity_pct']:.1f}% match", color=badge_color)

                        st.caption(
                            f"Director: {rec['director']}  |  Rating: {rec['vote_average']:.1f}/10"
                        )
                        if rec["genres"]:
                            badges = [
                                f":green-badge[{g}]" if g in selected_genres else f":gray-badge[{g}]"
                                for g in rec["genres"]
                            ]
                            st.markdown(" ".join(badges))

                        overview = rec["overview"]
                        if len(overview) > 190:
                            overview = overview[:187].rstrip() + "..."
                        st.write(overview)

        if recommendations:
            st.caption(
                "Match % is relative to the best result for this movie: 100% = best match in the list, "
                "lower % = less similar to that best match. The real cosine scores are in the Model evaluation tab."
            )
            st.subheader("Match score comparison")
            chart_df = pd.DataFrame(
                [
                    {
                        "Movie": rec["title"],
                        "Similarity": rec["similarity_share"],
                    }
                    for rec in reversed(recommendations)
                ]
            )
            top_rec = recommendations[0]
            st.echarts_chart(
                {
                    "dataset": {"source": chart_df},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "grid": {"left": "3%", "right": "6%", "containLabel": True},
                    "xAxis": {
                        "type": "value",
                        "axisLabel": {"formatter": "percent"},
                    },
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Match vs best result",
                            "encode": {"x": "Similarity", "y": "Movie"},
                            "label": {
                                "show": True,
                                "position": "right",
                                "formatter": "percent",
                            },
                        }
                    ],
                },
                height=80 + 34 * len(chart_df),
                alt=(
                    f"Top {len(recommendations)} movies similar to {selected_movie}, "
                    f"led by {top_rec['title']} at {top_rec['similarity_pct']:.1f}%"
                ),
            )

if flow_tab.open:
    with flow_tab:
        st.subheader("End-to-end machine learning workflow")
        n_movies = f"{len(movies):,}"
        st.mermaid_chart(
            f"""
flowchart LR
    A["TMDB Top 10K CSV<br/>({movies['release_year'].min()}–{movies['release_year'].max()}, 10,000 movies)"] --> B["Clean & drop nulls<br/>({n_movies} kept)"]
    B --> C["Feature Engineering<br/>genres, keywords, top-3 cast, director"]
    C --> D["Build tags corpus<br/>(weight genres x3, remove spaces)"]
    D --> E["TfidfVectorizer<br/>(5,000 features, English stop words)"]
    C --> S["MiniLM sentence embeddings<br/>(story + keywords)"]
    E --> F["Cosine Similarity<br/>({n_movies} x {n_movies} float32 matrix)"]
    S --> F
    F --> G["Export .pkl artifacts<br/>(offline build)"]
    G --> H["Streamlit App<br/>(fast top-K lookup)"]
            """,
            alt="Offline ML pipeline from TMDB movies CSV to cosine similarity matrices and online Streamlit serving",
        )
        st.caption(
            "Two similarity views: lexical TF-IDF (word overlap + weighted genres) and semantic MiniLM embeddings "
            "(story meaning). The Hybrid model blends both: 65% semantic + 35% genre-weighted TF-IDF."
        )

        st.subheader("Inspect the pipeline on the selected movie")
        selected_movie = st.session_state.get("selected_movie", default_title)
        row = movies[movies["title"] == selected_movie].iloc[0]

        left_col, right_col = st.columns(2)
        with left_col:
            with st.container(border=True, height="stretch"):
                st.markdown("**1. Extracted structured metadata**")
                st.write(f"**Movie:** {row['title']}")
                st.write(f"**Genres:** {', '.join(row.get('genres_list', [])) or 'None'}")
                st.write(f"**Top cast:** {', '.join(row.get('cast_list', [])) or 'None'}")
                st.write(f"**Director:** {row.get('director', 'Unknown')}")
        with right_col:
            with st.container(border=True, height="stretch"):
                st.markdown("**2. Normalized NLP `tags` input**")
                st.code(row["tags"][:450] + ("..." if len(row["tags"]) > 450 else ""), language="text")

        with st.container(border=True):
            st.markdown("**3. Cosine similarity scoring**")
            st.latex(
                r"\text{similarity}(A, B) = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}"
            )
            st.caption(
                "Each movie is represented as a 5,000-dimensional TF-IDF vector. Cosine similarity measures the angle between two movie vectors (0 = unrelated, 1 = identical profile)."
            )

if eval_tab.open:
    with eval_tab:
        st.subheader("Offline model comparison")
        if eval_summary is None:
            st.warning(
                "Run `notebook.ipynb` to generate `evaluation_summary.json`.",
                icon=":material/warning:",
            )
        else:
            models_data = eval_summary["models"]
            weighted_row = next(
                (m for m in models_data if m["name"] == "Weighted TF-IDF"),
                models_data[-1],
            )
            plain_row = next(
                (m for m in models_data if m["name"] == "Plain TF-IDF"),
                models_data[0],
            )
            hit_delta = round(
                weighted_row["genre_hit_rate_at_5"] - plain_row["genre_hit_rate_at_5"],
                2,
            )

            with st.grid(3):
                st.metric(
                    "Indexed movies",
                    f"{eval_summary['num_movies']:,}",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Vocabulary size",
                    f"{eval_summary['vocab_size']:,}",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Genre match score (By genre)",
                    f"{weighted_row['genre_hit_rate_at_5']:.2f}%",
                    delta=f"+{hit_delta:.2f} pts vs plain words",
                    border=True,
                    height="stretch",
                )

            chart_eval_df = pd.DataFrame(
                [
                    {
                        "Model": FRIENDLY_NAMES.get(m["name"], m["name"]),
                        "Genre Hit-Rate@5": m["genre_hit_rate_at_5"] / 100.0,
                        "Mean Genre Jaccard@5": m["mean_genre_jaccard_at_5"] / 100.0,
                    }
                    for m in models_data
                ]
            )

            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                    "dataset": {"source": chart_eval_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {
                        "type": "value",
                        "max": 1,
                        "axisLabel": {"formatter": "percent"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Genre Hit-Rate@5",
                            "encode": {"x": "Model", "y": "Genre Hit-Rate@5"},
                            "label": {"show": True, "position": "top", "formatter": "percent"},
                        },
                        {
                            "type": "bar",
                            "name": "Mean Genre Jaccard@5",
                            "encode": {"x": "Model", "y": "Mean Genre Jaccard@5"},
                            "label": {"show": True, "position": "top", "formatter": "percent"},
                        },
                    ],
                },
                height=340,
                alt=(
                    f"Model comparison of {len(models_data)} models; By genre leads genre metrics with "
                    f"{weighted_row['genre_hit_rate_at_5']:.2f}% Genre Hit-Rate@5 "
                    f"and {weighted_row['mean_genre_jaccard_at_5']:.2f}% Mean Genre Jaccard@5"
                ),
            )

            table_df = pd.DataFrame(
                [
                    {
                        "Model": FRIENDLY_NAMES.get(m["name"], m["name"]),
                        "Genre Hit-Rate@5 (%)": m["genre_hit_rate_at_5"],
                        "Mean Genre Jaccard@5 (%)": m["mean_genre_jaccard_at_5"],
                        "Avg Top-1 Cosine (%)": m["avg_top1_cosine_pct"],
                    }
                    for m in models_data
                ]
            )
            st.dataframe(
                table_df,
                hide_index=True,
                alt=f"Evaluation metrics table comparing {', '.join(m['name'] for m in models_data)}",
            )

            st.info(
                "Plain TF-IDF down-weights common genre tags (like Action or Drama) because they appear in many films, "
                "causing rare plot words to dominate similarity. Weighting normalized genre tokens preserves genre consistency "
                "while keeping TF-IDF's term discrimination.",
                title="Key experiment finding",
                icon=":material/lightbulb:",
            )

            st.info(
                "Semantic embeddings match by meaning, not exact words. So they can link two movies with a similar story "
                "even when the words differ (for example 'detective genius' and 'mind reading'). The genre metric does not "
                "reward story meaning, so the Hybrid model (65% semantic + 35% genre-weighted TF-IDF) balances both: "
                "familiar story and matching genre.",
                title="Semantic model finding",
                icon=":material/psychology:",
            )
