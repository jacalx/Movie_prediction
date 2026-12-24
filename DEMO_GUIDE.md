# Demo guide — Movie recommendation system

## 1. Change made for the match score

- Movie cards now show a **relative match %**. The best result for the selected movie is **100%**.
- Other movies show how close they are to that best result. Formula: `relative % = score / top score * 100`.
- The **real cosine score** stays in the **Model evaluation** tab. This is the honest number (0 to 1).
- The badge colors use the relative score: green ≥ 85%, blue ≥ 70%, gray below 70%.
- The note under the recommendation list says this on screen.

## 2. Before the demo (do this 10 minutes early)

1. Open a terminal in the project folder:
   `cd "C:/Users/ASUS/Downloads/movie-recommender (2)/movie-recommender"`
2. Check the internet. Posters load from TMDB, so you need internet.
3. Start the notebook:
   `.venv/Scripts/jupyter.exe lab notebook.ipynb`
4. Pick the kernel **"Python (movie .venv)"** in the top right.
5. Do **not** click Run All right before the demo. The notebook takes about 3 minutes. If you want to run it live, start it early.
6. Start the app in a second terminal (skip this if the app is already open on port 8501):
   `.venv/Scripts/python.exe -m streamlit run app.py`
   The app opens at `http://localhost:8501`.
7. Keep the notebook (file and chrome) and the app open in two browser tabs or two windows.

## 3. Demo order (about 5–7 minutes)

1. **Problem (30 sec):** "If I like a movie, I want a movie with a familiar story line. This app finds it."
2. **Notebook, data section (1 min):** 10,000 popular TMDB movies, years 2000–2023.
3. **Notebook, models section (1 min):** 5 models compared with the same genre score.
4. **Notebook, charts (1–2 min):**
   - Bar chart: 5 models compare on genre hit-rate and genre overlap.
   - Chart 2: top 5 "Best match (Story + Genre)" results for The Dark Knight.
   - Say: "The **By genre** model wins on genre. The **By story** model finds a similar story. The **Best match (Story + Genre)** model mixes both, 65% story + 35% genre."
5. **App, Recommender tab (2 min):**
   - Pick **The Dark Knight**.
   - Keep **Best match (Story + Genre)**. Show the 5 cards.
   - Point to the **100%** badge: "100% is the best result for this movie. 98% is almost as close as the best result."
   - Switch to **By story**. Show that results change (now story meaning, not only genre).
   - Switch to **By genre**. Show the genre badges are all green.
   - Click **Surprise me** once.
6. **App, Pipeline & flow tab (1 min):** show the workflow from CSV to similarity matrix to app. Show the tags text for the selected movie.
7. **App, Model evaluation tab (1 min):**
   - Point to the metrics: genre hit-rate, genre overlap, real cosine score.
   - Say: "The real cosine score is lower than the card %. That is normal. Cosine measures the angle between two movie vectors. It is not a chance. A 46% cosine can be a strong match."
   - Say the limit: "Newest data year is 2023. The model uses text, so a movie with a full overview matches better."
8. **Close (20 sec):** "It is a content-based recommender. It uses NLP vectorization and cosine similarity. The Hybrid model finds a familiar story with a similar genre."

## 4. Likely questions

- **Why is 100% the top movie?** It is relative to the best result for the selected movie. The real cosine score is in the Model evaluation tab.
- **Is this deep learning training?** No. It is unsupervised similarity. The MiniLM model is a pretrained sentence encoder. We do not train it on new labels.
- **Why does 46% cosine still work?** The cosine compares two vectors of 5,000 words or 384 meaning numbers. Good matches often score 0.4 to 0.6.
- **Why no movie after 2023?** The dataset stops in 2023. The 2024+ rows in the source were empty.
- **Why is Sherlock not found?** Sherlock and The Mentalist are TV shows. Our data is movies only.

## 5. If something fails

- Posters blank: check the internet.
- App not reachable: start it again with the command in step 6.
- Notebook kernel error: select **"Python (movie .venv)"** again, then run cells from top to bottom.
- Notebook slows down on the last cells: stop the Streamlit app first. The big `.pkl` files cannot be written while the app reads them.
