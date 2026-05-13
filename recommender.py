"""
Movie Recommendation & Viewing Planner
=========================================
AI Concepts Used:
  1. Content-Based Filtering  — Cosine Similarity on feature vectors
  2. Rule-Based Agent         — Genre + constraint filtering
  3. Neural Network (MLP)     — Preference score prediction
  4. Ranked Recommendation    — All results sorted with explanation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ──────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────
def load_movies(path="movies.csv"):
    df = pd.read_csv(path)
    # Parse the comma-separated genres string into a Python list
    df["genre_list"] = df["genres"].apply(lambda x: [g.strip() for g in str(x).split(",")])
    return df


# ──────────────────────────────────────────────────
# 2. BUILD FEATURE MATRIX  (multi-genre aware)
# ──────────────────────────────────────────────────

def build_feature_matrix(df):
    
    all_genres = sorted(set(g for glist in df["genre_list"] for g in glist))

    feature_rows = []
    for _, row in df.iterrows():
        genre_vec = [1 if g in row["genre_list"] else 0 for g in all_genres]
        feature_rows.append(genre_vec)

    genre_df = pd.DataFrame(feature_rows, columns=all_genres)

    
    numeric_df = df[["rating", "runtime", "popularity", "year"]].copy()

    combined = pd.concat([genre_df.reset_index(drop=True),
                          numeric_df.reset_index(drop=True)], axis=1)

    scaler = MinMaxScaler()
    features = scaler.fit_transform(combined)

    return features, all_genres, scaler


# ──────────────────────────────────────────────────
# 3. EXPLANATION HELPER
# ──────────────────────────────────────────────────
def explain_cosine(movie_row, liked_rows):
    """
    Generate a human-readable explanation for why a movie was recommended
    by cosine similarity.
    """
    reasons = []

    rec_genres  = set(movie_row["genre_list"])
    liked_genres = set(g for _, r in liked_rows.iterrows() for g in r["genre_list"])
    shared = rec_genres & liked_genres
    if shared:
        reasons.append(f"shares genres ({', '.join(sorted(shared))}) with your liked movies")

    if movie_row["rating"] >= 8.0:
        reasons.append(f"highly rated (⭐{movie_row['rating']})")
    elif movie_row["rating"] >= 7.0:
        reasons.append(f"well rated (⭐{movie_row['rating']})")

    liked_years = liked_rows["year"].tolist()
    if liked_years:
        avg_year = int(np.mean(liked_years))
        if abs(movie_row["year"] - avg_year) <= 5:
            reasons.append(f"from a similar era ({movie_row['year']})")

    if not reasons:
        reasons.append("feature profile is close to your preferences")

    return "Recommended because it " + " and ".join(reasons) + "."


def explain_rule(movie_row, preferred_genres, family_only, max_runtime):
    """
    Generate explanation for rule-based recommendation.
    """
    reasons = []
    matched_genres = [g for g in movie_row["genre_list"] if g in preferred_genres]
    if matched_genres:
        reasons.append(f"matches your preferred genre(s): {', '.join(matched_genres)}")
    if family_only:
        reasons.append("is family-friendly ✅")
    if max_runtime:
        reasons.append(f"fits your time limit ({movie_row['runtime']} min ≤ {max_runtime} min)")
    reasons.append(f"has a strong rating of ⭐{movie_row['rating']}")
    return "Recommended because it " + " and ".join(reasons) + "."


def explain_nn(score):
    """Plain-language interpretation of the neural network score."""
    if score >= 0.85:
        return "Neural network strongly predicts you will love this movie."
    elif score >= 0.70:
        return "Neural network predicts you will likely enjoy this movie."
    elif score >= 0.55:
        return "Neural network gives a moderate chance you will enjoy this."
    else:
        return "Neural network is uncertain — might still be worth a try."


# ──────────────────────────────────────────────────
# 4. METHOD 1 — Content-Based (Cosine Similarity)
# ──────────────────────────────────────────────────
def recommend_cosine(liked_titles, df, features, all_genres, top_n=5):
    liked_rows = df[df["title"].isin(liked_titles)]
    liked_indices = liked_rows.index.tolist()

    if not liked_indices:
        return pd.DataFrame(), []

    user_profile = features[liked_indices].mean(axis=0).reshape(1, -1)

    sim_scores = cosine_similarity(user_profile, features)[0]

    sim_scores[liked_indices] = -1

    top_indices = sim_scores.argsort()[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = sim_scores[top_indices].round(4)
    results["rank"] = range(1, len(results) + 1)

    explanations = [explain_cosine(row, liked_rows) for _, row in results.iterrows()]
    results["explanation"] = explanations

    return results, explanations


# ──────────────────────────────────────────────────
# 5. METHOD 2 — Rule-Based (Genre + Filters)
# ──────────────────────────────────────────────────
def recommend_rule_based(preferred_genres, df, min_rating=6.0,
                          family_only=False, max_runtime=None, top_n=5):
    mask = df["genre_list"].apply(lambda gl: any(g in preferred_genres for g in gl))
    filtered = df[mask].copy()

    if family_only:
        filtered = filtered[filtered["family_friendly"] == 1]

    if max_runtime:
        filtered = filtered[filtered["runtime"] <= max_runtime]

    filtered = filtered[filtered["rating"] >= min_rating]
    filtered = filtered.sort_values("rating", ascending=False)
    filtered = filtered.head(top_n).copy()
    filtered["rank"] = range(1, len(filtered) + 1)

    filtered["explanation"] = filtered.apply(
        lambda row: explain_rule(row, preferred_genres, family_only, max_runtime), axis=1
    )
    return filtered


# ──────────────────────────────────────────────────
# 6. NEURAL NETWORK — Train & Predict
# ──────────────────────────────────────────────────
def train_neural_network(df, all_genres):
    feature_rows = []
    for _, row in df.iterrows():
        genre_vec = [1 if g in row["genre_list"] else 0 for g in all_genres]
        feature_rows.append(genre_vec)

    genre_df  = pd.DataFrame(feature_rows, columns=all_genres)
    numeric   = df[["rating", "runtime", "popularity", "year"]].values
    X_raw     = np.hstack([genre_df.values, numeric])

    y = (df["rating"] >= 7.5).astype(int).values

    scaler  = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, scaler, acc


def predict_preference(movie_titles, df, model, nn_scaler, all_genres, top_n=5):
    subset = df[df["title"].isin(movie_titles)].copy()
    if subset.empty:
        return subset

    feature_rows = []
    for _, row in subset.iterrows():
        genre_vec = [1 if g in row["genre_list"] else 0 for g in all_genres]
        feature_rows.append(genre_vec)

    genre_df = pd.DataFrame(feature_rows, columns=all_genres)
    numeric  = subset[["rating", "runtime", "popularity", "year"]].values
    X_raw    = np.hstack([genre_df.values, numeric])
    X_scaled = nn_scaler.transform(X_raw)

    probs = model.predict_proba(X_scaled)[:, 1]
    subset = subset.copy()
    subset["predicted_like_score"] = probs.round(4)
    subset["nn_explanation"]       = [explain_nn(p) for p in probs]
    subset = subset.sort_values("predicted_like_score", ascending=False).head(top_n)
    subset["rank"] = range(1, len(subset) + 1)
    return subset


# ──────────────────────────────────────────────────
# 7. WATCH PLAN
# ──────────────────────────────────────────────────
def build_watch_plan(recommendations, sessions_per_week=3):
    days = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    plan = {}
    movies = recommendations.to_dict("records")
    chosen_days = days[:min(sessions_per_week, len(movies))]
    for i, day in enumerate(chosen_days):
        m = movies[i]
        plan[day] = {
            "movie":       m["title"],
            "runtime_min": int(m["runtime"]),
            "genres":      m["genres"],
            "rating":      m["rating"],
        }
    return plan


# ──────────────────────────────────────────────────
# 8. DISPLAY HELPERS
# ──────────────────────────────────────────────────
def print_section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")

def print_movie_row(rank, title, genres, rating, extra="", explanation=""):
    print(f"  [{rank}] {title}")
    print(f"       Genres : {genres}")
    print(f"       Rating : ⭐ {rating}   {extra}")
    if explanation:
        print(f"       Why    : {explanation}")
    print()

def print_bar(score):
    filled = int(score * 20)
    return "█" * filled + "░" * (20 - filled)


# ──────────────────────────────────────────────────
# 9. MAIN CLI
# ──────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  🎬  CET251 — Movie Recommender & Viewing Planner")
    print("=" * 60)

    df = load_movies()
    features, all_genres, feat_scaler = build_feature_matrix(df)

    print("\n  Training neural network...", end=" ", flush=True)
    nn_model, nn_scaler, nn_acc = train_neural_network(df, all_genres)
    print(f"done! Accuracy: {nn_acc:.0%}")

    print("\n  Sample movies in database:")
    sample = df.sample(8, random_state=7)
    for _, r in sample.iterrows():
        print(f"    • {r['title']:<35} [{r['genres']}]")

    # ── User Input ──
    print("\n" + "=" * 60)
    print("  STEP 1: Movies you have liked")
    print("          (comma-separated, or press Enter to skip)")
    print("=" * 60)
    liked_input = input("  >> ").strip()
    liked_titles = [t.strip() for t in liked_input.split(",")] if liked_input else []

    print("\n" + "=" * 60)
    print("  STEP 2: Preferred genres")
    unique_tags = sorted(set(g for gl in df["genre_list"] for g in gl))
    print(f"  Options: {', '.join(unique_tags)}")
    print("=" * 60)
    genre_input = input("  >> ").strip()
    preferred_genres = [g.strip() for g in genre_input.split(",")] if genre_input else unique_tags

    print("\n" + "=" * 60)
    print("  STEP 3: Optional filters (press Enter to skip)")
    print("=" * 60)
    family_input   = input("  Family-friendly only? (yes/no): ").strip().lower()
    family_only    = family_input == "yes"

    runtime_input  = input("  Max runtime in minutes (e.g. 130): ").strip()
    max_runtime    = int(runtime_input) if runtime_input.isdigit() else None

    sessions_input = input("  Movies per week for watch plan? (1-7): ").strip()
    sessions       = int(sessions_input) if sessions_input.isdigit() else 3

    # ══════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════
    print("\n\n" + "=" * 60)
    print("  📊  RESULTS")
    print("=" * 60)

    # ── Method 1: Cosine ──
    print_section("METHOD 1: Content-Based Filtering (Cosine Similarity)")
    print("  Logic: Builds your taste profile from liked movies and")
    print("         finds movies whose feature vectors are closest to it.")
    print()

    if liked_titles:
        cosine_recs, _ = recommend_cosine(liked_titles, df, features, all_genres, top_n=5)
        if not cosine_recs.empty:
            for _, row in cosine_recs.iterrows():
                print_movie_row(
                    int(row["rank"]), row["title"], row["genres"], row["rating"],
                    extra=f"Similarity: {row['similarity_score']:.3f}",
                    explanation=row["explanation"]
                )
        else:
            print("  (No matches — try movie titles that exist in the database)")
    else:
        cosine_recs = pd.DataFrame()
        print("  Skipped — no liked movies provided.")
        print("  Tip: Cosine similarity needs at least one liked movie to work.")

    # ── Method 2: Rule-Based ──
    print_section("METHOD 2: Rule-Based Filtering (Genre + Constraints)")
    print("  Logic: Applies hard rules — genre match, min rating,")
    print("         family filter, runtime limit — then ranks by rating.")
    print()

    rule_recs = recommend_rule_based(
        preferred_genres, df,
        family_only=family_only, max_runtime=max_runtime, top_n=5
    )
    if not rule_recs.empty:
        for _, row in rule_recs.iterrows():
            print_movie_row(
                int(row["rank"]), row["title"], row["genres"], row["rating"],
                extra=f"{row['runtime']} min",
                explanation=row["explanation"]
            )
    else:
        print("  No movies match your current filters.")
        print("  Try relaxing the genre or removing the runtime/family filter.")

    # ── Neural Network ──
    print_section("NEURAL NETWORK: Preference Score Prediction")
    print("  Logic: A trained MLP (32→16 neurons) predicts the probability")
    print("         you will like each movie based on genre, rating,")
    print("         runtime, popularity, and year.")
    print(f"  Model accuracy on test set: {nn_acc:.0%}\n")

    source_recs = rule_recs if not rule_recs.empty else cosine_recs
    if not source_recs.empty:
        nn_results = predict_preference(
            source_recs["title"].tolist(), df, nn_model, nn_scaler, all_genres, top_n=5
        )
        for _, row in nn_results.iterrows():
            score = row["predicted_like_score"]
            bar   = print_bar(score)
            print(f"  [{int(row['rank'])}] {row['title']}")
            print(f"       Predicted score : {score:.0%}  [{bar}]")
            print(f"       Why             : {row['nn_explanation']}")
            print()
    else:
        print("  No movies to score (run with genre or liked-movie input).")

    # ── Watch Plan ──
    print_section("YOUR WEEKLY WATCH PLAN")
    print("  Logic: Picks the top-rated movies from your results and")
    print("         schedules one per session across the week.\n")

    final_recs = rule_recs if not rule_recs.empty else cosine_recs
    if not final_recs.empty:
        plan = build_watch_plan(final_recs, sessions_per_week=sessions)
        total_min = 0
        for day, info in plan.items():
            total_min += info["runtime_min"]
            print(f"  📅  {day:<12} → {info['movie']}")
            print(f"               Genres : {info['genres']}")
            print(f"               Rating : ⭐ {info['rating']}   Duration: {info['runtime_min']} min")
            print()
        hours, mins = divmod(total_min, 60)
        print(f"  Total viewing time this week: {hours}h {mins}min")
    else:
        print("  No recommendations to plan from.")

    print("\n" + "=" * 60)
    print("  ✅  Done! Enjoy your movies 🍿")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
