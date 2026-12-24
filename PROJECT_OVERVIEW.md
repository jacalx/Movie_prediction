# Project overview — Content-based Movie Recommendation System

This file explains the whole project for a presentation and demo.
Use it to answer: "What is the project? What did you build? How does the code work? What are the results?"

---

## 1. Project in one line

A movie recommender. You choose a movie you like. The system finds 5 other movies with a **familiar story line** and a **similar genre**.

**Topic:** Machine Learning — Natural Language Processing (NLP) and vector similarity.
**Type:** Unsupervised content-based recommender. It is **not** a classification model. It does **not** train on new labels. It uses pretrained text tools and cosine similarity.

---

## 2. The problem

If I like a movie, I want to find a movie with a familiar story line.
It is hard to search for "similar story" by hand. A search by title does not help.
This project turns each movie into numbers ("vectors") and compares the numbers.

---

## 3. Dataset — 1 dataset

Main file: `dataset/tmdb_2023_top10k.csv`

| Item | Value |
|---|---|
| Source | Hugging Face `HenryWaltson/TMDB-IMDB-Movies-Dataset` (about 434,803 rows) |
| Filter | Top 10,000 movies by `vote_count` |
| Years | 2000–2023 |
| Rows | 10,000 movies |
| Columns | 13 |
| Posters | 10,000 of 10,000 movies have a poster path |
| Avg rating | 6.47 / 10 |
| Avg runtime | 102.7 min |

13 columns: `movie_id`, `title`, `overview`, `genres`, `keywords`, `cast`, `director`, `release_year`, `vote_average`, `vote_count`, `runtime`, `poster_path`, `popularity`.

Notes:
- The source data stops at 2023. The 2024+ rows in the source were empty, so we removed them. The newest usable year is 2023.
- Only one dataset file is kept in the project: `dataset/tmdb_2023_top10k.csv`. The old datasets were deleted.
- The data is movies only. TV shows (for example Sherlock, The Mentalist) are not in the dataset.

### Cleaning steps
1. Parse `genres`, `keywords`, `cast`, `director` from text to lists.
2. Keep only the top 3 cast names per movie.
3. Keep only movies with: an overview, genres, cast, a director, and a release year.
4. Fix duplicate titles (remakes) by adding the year, for example `Title (2010)`.

---

## 4. Movie information used in the app

For each movie the app shows:

| Field | Where it comes from |
|---|---|
| **Title** | `title` |
| **Story line (overview)** | `overview` text |
| **Genres** | `genres` (green badge = same as the chosen movie) |
| **Director** | `director` |
| **Cast** | `cast` (top 3 names) |
| **Rating** | `vote_average` (out of 10) |
| **Runtime** | `runtime` (minutes) |
| **Year** | `release_year` |
| **Poster image** | `poster_path` from TMDB (`https://image.tmdb.org/t/p/w500{path}`) |
| **Match rate** | Similarity score (see section 7) |

---

## 5. What was built and upgraded

| Area | What was done |
|---|---|
| **Dataset** | Replaced the old small dataset with a larger, newer one: 10,000 popular movies, 2000–2023, with poster images. |
| **Text features** | Built a text field (`tags`) per movie: overview words + genres + keywords + top-3 cast + director. Spaces are removed in names (`James Cameron` → `jamescameron`). |
| **Genre weighting** | A second field (`weighted_tags`) repeats the genres 2 more times (3 total). This keeps genre strong in the model. |
| **Models** | 5 models in total: 3 word-based models (Bag-of-Words, Plain TF-IDF, Weighted TF-IDF) + 1 deep learning semantic model (MiniLM) + 1 Hybrid model. |
| **Story meaning** | Added a pretrained sentence model (`all-MiniLM-L6-v2`) that reads the overview + keywords and matches by meaning, not only by exact words. |
| **Hybrid model** | New default model: `0.65 × story meaning + 0.35 × genre-weighted words`. |
| **Posters** | Added movie poster images to the app cards. |
| **Match rate** | Added a match % to every result. It is **relative** to the best result (best = 100%). The real cosine score is shown in the Model evaluation tab. |
| **Simple names** | Renamed the model labels to plain words for non-tech viewers: `Best match (Story + Genre)`, `By genre`, `By story`, `By words`. |
| **Notebook** | Built a full notebook (21 cells, 10 sections) with code, metrics, 2 slide-ready charts, and a conclusion. |
| **Web app** | Streamlit app with 3 tabs: Recommender, Pipeline & flow, Model evaluation. |
| **Evaluation** | Added a fair test: all 5 models are scored the same way on all 10,000 movies. |

---

## 6. The pipeline — how the code works

```
CSV (10,000 movies)
   ↓ clean + parse lists + fix duplicate titles
Feature engineering (genres, keywords, cast, director)
   ↓ build text fields
tags = overview + genres + keywords + cast + director
weighted_tags = tags + genres × 2 more times
   ↓ vectorization (turn text into numbers)
   ├── Bag-of-Words (CountVectorizer)          → 5000 word counts
   ├── Plain TF-IDF (TfidfVectorizer)          → 5000 word weights
   ├── Weighted TF-IDF (on weighted_tags)      → 5000 word weights
   └── MiniLM sentence embeddings (overview + keywords) → 384 meaning numbers
   ↓ cosine similarity  (compare every pair of movies)
   ├── similarity_bow.pkl       (Bag-of-Words)
   ├── similarity.pkl           (Weighted TF-IDF)  → "By genre"
   ├── semantic_similarity.pkl  (MiniLM)           → "By story"
   └── hybrid_similarity.pkl    (0.65 × semantic + 0.35 × weighted) → "Best match (Story + Genre)"
   ↓ export .pkl files
Streamlit app loads the .pkl files and shows the top-K movies (fast lookup)
```

### Code explained (short version)

- **`build_model.py`** — reads the CSV, cleans it, builds `tags` and `weighted_tags`, builds the three word-based similarity matrices, evaluates them, saves `movies.pkl`, `similarity.pkl`, `similarity_bow.pkl`, `evaluation_summary.json`.
- **`build_semantic.py`** — loads `movies.pkl`, encodes overview + keywords with `all-MiniLM-L6-v2` (384 numbers per movie), makes the semantic matrix, blends it with the Weighted TF-IDF matrix for the Hybrid matrix, evaluates both, saves `semantic_similarity.pkl`, `hybrid_similarity.pkl`, `semantic_embeddings.pkl`.
- **`notebook.ipynb`** — the same work in 10 sections, plus the 2 charts and the conclusion. Use this notebook for the live demo.
- **`app.py`** — the Streamlit web app. It loads the saved matrices and shows results. It has 3 tabs:
  1. **Recommender** — choose a movie, choose the match method, choose 5/8/10 results, "Surprise me" button, movie card, result cards with poster + match %, and a bar chart of match scores.
  2. **Pipeline & flow** — a workflow diagram (Mermaid), plus the selected movie's data, its `tags` text, and the cosine formula.
  3. **Model evaluation** — the metric cards, a bar chart, a table of all 5 models, and two finding boxes.

### Cosine similarity — simple definition
Each movie is a vector (a list of numbers). Cosine similarity measures the **angle** between two vectors.
Score 0 = not related. Score 1 = identical.
Formula: `similarity(A, B) = (A · B) / (|A| × |B|)`.
Note: cosine is **not** a chance or a probability. A score of 0.4–0.6 can be a strong match.

---

## 7. Match rate — what the % means

There are two numbers, and the app shows both in different tabs:

1. **Card match % (relative)** — on the movie cards. The best result for the chosen movie is **100%**. The other results are scaled to it.
   Formula: `relative % = score ÷ top score × 100`.
   Badge colors: green ≥ 85%, blue ≥ 70%, gray < 70%.
   Why: a non-tech viewer reads "38%" as "bad", but 0.385 cosine is the best score for Inception's neighbours. The relative % is easier to read.
2. **Real cosine %** — in the **Model evaluation** tab. This is the honest cosine score × 100. Example: For The Dark Knight, the real Hybrid scores are 60.0, 58.6, 55.2, 54.9, 54.7. On the cards they show as 100.0, 97.7, 92.0, 91.5, 91.2.

A note on the screen under the results explains this.

---

## 8. The 5 models

| # | Plain name (what the user sees) | Technical name | What it uses | How it matches |
|---|---|---|---|---|
| 1 | **By words** | Bag-of-Words (`CountVectorizer`) | `tags` | Counts shared words |
| 2 | **By words (weighted)** | Plain TF-IDF | `tags` | Shared words, rare words count more |
| 3 | **By genre** | Weighted TF-IDF | `weighted_tags` | Shared words + genre repeated (genre focus) |
| 4 | **By story** | Semantic Embeddings (`all-MiniLM-L6-v2`) | overview + keywords | Meaning of the story |
| 5 | **Best match (Story + Genre)** (default) | Hybrid (0.65 × step 4 + 0.35 × step 3) | both | Similar story + similar genre |

- Vector size: 5,000 for the word models; 384 for the semantic model (MiniLM).
- `max_features = 5000`, `stop_words = "english"` for all word models.
- MiniLM is a **pretrained** sentence encoder from the `sentence-transformers` library. It is not trained on our labels.

---

## 9. Evaluation — how the models are compared

All 5 models are tested the same way on all 10,000 movies (`k = 5` recommendations per movie):

1. **Genre Hit-Rate@5** — % of the top-5 results that share at least 1 genre with the chosen movie. Higher = better.
2. **Mean Genre Jaccard@5** — average overlap of the genre sets (shared genres ÷ total genres). Higher = better.
3. **Avg Top-1 Cosine %** — the real cosine score of the #1 result, × 100. Shows how close the top match is. It is not a quality mark by itself.

### Results table (all 5 models)

| Plain name | Technical model | Genre Hit-Rate@5 | Mean Genre Jaccard@5 | Avg Top-1 Cosine % |
|---|---|---|---|---|
| By words | Bag-of-Words | 93.32% | 55.51% | 32.81% |
| By words (weighted) | Plain TF-IDF | 78.69% | 38.53% | 27.82% |
| **By genre** | Weighted TF-IDF | **96.25%** | **66.47%** | 34.92% |
| By story | Semantic (MiniLM) | 81.40% | 39.83% | 58.38% |
| Best match (Story + Genre) | Hybrid | 92.02% | 52.52% | 46.50% |

### How to read the results (what to say)

- **By genre (Weighted TF-IDF)** wins on both genre scores: 96.25% hit-rate and 66.47% overlap. It is the best model for "same genre".
- **By story (Semantic MiniLM)** has the highest top-1 cosine (58.38%). It matches by meaning, so it can link two movies with a similar story even when the words differ. The genre metric does not fully reward story meaning, so its genre score is lower.
- **Best match (Story + Genre)** balances both: 92.02% hit-rate (close to the best) and 46.50% top-1 cosine. It is the app default.
- **Plain TF-IDF** is the weakest (78.69%). It down-weights common genre words like Action or Drama, so rare plot words dominate the match. Repeating the genres fixes that (Weighted TF-IDF goes up to 96.25%).
- This shows why we compare models instead of only building one.

---

## 10. Charts and results (for the slides)

In the notebook, section 8 makes **2 charts** (PNG images saved in the notebook output):

1. **Model comparison bar chart** — all 5 models side by side on Genre Hit-Rate@5 and Mean Genre Jaccard@5. Shows "By genre" leading on genre and "By story" / "Best match" covering story meaning.
2. **Top-5 "Best match (Story + Genre)" results for The Dark Knight** — bar chart of the match scores.

The app's Model evaluation tab also has a bar chart and a full table. The Recommender tab has a match-score bar chart for the chosen movie.

### Example results — The Dark Knight (Best match: Story + Genre)

| Rank | Movie | Real cosine % | Card match % |
|---|---|---|---|
| 1 | The Dark Knight Rises | 60.0% | 100.0% |
| 2 | Batman: The Long Halloween, Part One | 58.6% | 97.7% |
| 3 | Batman: The Long Halloween, Part Two | 55.2% | 92.0% |
| 4 | The Batman | 54.9% | 91.5% |
| 5 | Batman: The Killing Joke | 54.7% | 91.2% |

### Example results — Inception (Best match: Story + Genre)

| Rank | Movie | Real cosine % | Card match % |
|---|---|---|---|
| 1 | The Shadow Effect | 38.5% | 100.0% |
| 2 | The Matrix Resurrections | 38.0% | 98.7% |
| 3 | Tenet | 37.8% | 98.2% |
| 4 | A Scanner Darkly | 37.7% | 97.9% |
| 5 | Coma | 37.2% | 96.8% |

### Example results — Inception (By story / Semantic MiniLM)

A Scanner Darkly (52.9%), Hellraiser: Inferno (52.5%), The Shadow Effect (50.6%), The Cell (50.1%), Coma (49.5%).
The words differ, but the story theme is close.

---

## 11. Files in the project

| File | Purpose |
|---|---|
| `dataset/tmdb_2023_top10k.csv` | The active dataset (10,000 movies) |
| `build_model.py` | Build word models + clean data + evaluate |
| `build_semantic.py` | Build MiniLM + Hybrid models |
| `notebook.ipynb` | Full notebook with code, metrics, 2 charts, conclusion (demo this) |
| `app.py` | Streamlit web app (3 tabs) |
| `movies.pkl` | Cleaned movie table for the app |
| `similarity_bow.pkl` | Bag-of-Words similarity matrix (400 MB) |
| `similarity.pkl` | Weighted TF-IDF similarity matrix (400 MB) |
| `semantic_similarity.pkl` | MiniLM similarity matrix (400 MB) |
| `hybrid_similarity.pkl` | Hybrid similarity matrix (400 MB) |
| `semantic_embeddings.pkl` | 10,000 × 384 MiniLM vectors (15 MB) |
| `evaluation_summary.json` | Metrics of all 5 models |
| `requirements.txt` | Python packages |
| `DEMO_GUIDE.md` | Step-by-step demo plan and Q&A |

Each similarity matrix is 10,000 × 10,000 numbers (400 MB) and is built offline, then loaded by the app for a fast lookup.

---

## 12. Limits (say this honestly)

- Newest data year is **2023**. The source has no usable 2024+ rows.
- Data is **movies only**. TV shows are not included.
- Matching uses **text** (story words, genre, keywords, cast, director). It does not watch the movie: no video, no images, no audio.
- A movie with a short or missing overview matches less well. The cleaning step drops movies with no overview.
- Posters need internet to show.
- Cosine score is not a chance or a "quality score". It only says how close two movie vectors are.
- The models are **not trained** on new labels. It is unsupervised similarity, with a pretrained text encoder for the story part.

---

## 13. Presentation script (5–7 minutes)

1. **Intro (30 sec):** "My project is a movie recommender. If I like a movie, it finds movies with a familiar story line and a similar genre."
2. **Data (45 sec):** "I use 10,000 popular TMDB movies from 2000 to 2023, with overview, genres, keywords, cast, director, rating, runtime, and posters."
3. **Method (1 min):** "I clean the data and build a text field for each movie. Then I turn the text into numbers with vectorization. I compare every movie pair with cosine similarity. I use 5 models: 3 word-based, 1 semantic (MiniLM) that matches story meaning, and 1 Hybrid that mixes both."
4. **Code (1–2 min):** open the notebook. Show the sections in order: data loading → cleaning → feature engineering → tags → vectorization → evaluation → semantic model → charts → export → conclusion. Explain `evaluate_similarity` in one line: "This function tests every movie and checks if the top 5 share a genre."
5. **Results (1–2 min):** show chart 1 and the table. "By genre is best for genre at 96.25%. By story is best for story meaning at 58.38% cosine. Best match balances both at 92.02% and 46.5%, so it is the default."
6. **Live demo in the app (1–2 min):** pick The Dark Knight, show the 5 cards with posters and the 100% badge, switch match methods, show the Pipeline tab, then the Model evaluation tab with the real cosine scores.
7. **Close (20 sec):** "The system finds a familiar story with a similar genre, using NLP vectorization and cosine similarity. The Hybrid model gives the best balance."

For setup steps, demo order, and likely questions, see `DEMO_GUIDE.md`.
