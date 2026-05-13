"""
evaluate.py
Compares all 3 AI methods across multiple test cases
and prints the neural network accuracy report.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from recommender import (
    load_movies, build_feature_matrix,
    recommend_cosine, recommend_rule_based,
    train_neural_network, predict_preference,
)


def divider(char="─", n=65):
    print(char * n)


def evaluate():
    print("=" * 65)
    print("  CET251 — AI Method Comparison & Evaluation Report")
    print("=" * 65)

    df       = load_movies()
    features, all_genres, feat_scaler = build_feature_matrix(df)
    nn_model, nn_scaler, nn_acc = train_neural_network(df, all_genres)

    print(f"\n  Dataset   : {len(df)} movies")
    print(f"  Genres    : {len(all_genres)} unique genre tags")
    print(f"  NN Accuracy (test set): {nn_acc:.0%}\n")

    # ═══════════════════════════════════════════════════════
    # TEST CASE 1 — Action/Thriller fan
    # ═══════════════════════════════════════════════════════
    divider("═")
    print("📋  TEST CASE 1: Action/Thriller fan")
    print("    Liked: The Dark Knight, John Wick")
    print("    Preferred genres: Action, Thriller, Crime")
    divider()

    liked1  = ["The Dark Knight", "John Wick"]
    genres1 = ["Action", "Thriller", "Crime"]

    cos1, _ = recommend_cosine(liked1, df, features, all_genres, top_n=5)
    rule1   = recommend_rule_based(genres1, df, min_rating=7.0, top_n=5)
    nn1     = predict_preference(rule1["title"].tolist(), df, nn_model, nn_scaler, all_genres)

    print("\n  ── Cosine Similarity Results:")
    for _, r in cos1.iterrows():
        print(f"    [{int(r['rank'])}] {r['title']:<35} [{r['genres']}]  ⭐{r['rating']}  sim={r['similarity_score']:.3f}")
        print(f"        → {r['explanation']}")

    print("\n  ── Rule-Based Results:")
    for _, r in rule1.iterrows():
        print(f"    [{int(r['rank'])}] {r['title']:<35} [{r['genres']}]  ⭐{r['rating']}")
        print(f"        → {r['explanation']}")

    print("\n  ── Neural Network Scores (on rule-based results):")
    for _, r in nn1.iterrows():
        bar = "█" * int(r['predicted_like_score'] * 20) + "░" * (20 - int(r['predicted_like_score'] * 20))
        print(f"    {r['title']:<38} [{bar}] {r['predicted_like_score']:.0%}")
        print(f"        → {r['nn_explanation']}")

    overlap1 = set(cos1["title"]) & set(rule1["title"])
    print(f"\n  Method overlap: {len(overlap1)} movie(s) in common → {overlap1 if overlap1 else 'none (methods differ — expected)'}")

    # ═══════════════════════════════════════════════════════
    # TEST CASE 2 — Family night
    # ═══════════════════════════════════════════════════════
    divider("═")
    print("📋  TEST CASE 2: Family movie night")
    print("    Genres: Animation, Adventure, Comedy | family=True | max 110 min")
    divider()

    rule2 = recommend_rule_based(
        ["Animation", "Adventure", "Comedy"], df,
        family_only=True, max_runtime=110, min_rating=6.5, top_n=5
    )
    print("\n  ── Rule-Based + Family Filter:")
    for _, r in rule2.iterrows():
        print(f"    [{int(r['rank'])}] {r['title']:<35} [{r['genres']}]  ⭐{r['rating']}  {r['runtime']} min")
        print(f"        → {r['explanation']}")

    # ═══════════════════════════════════════════════════════
    # TEST CASE 3 — Cold start (no liked history)
    # ═══════════════════════════════════════════════════════
    divider("═")
    print("📋  TEST CASE 3: Cold Start — Sci-Fi / Drama fan, no history")
    divider()

    cos3, _ = recommend_cosine([], df, features, all_genres, top_n=5)
    rule3   = recommend_rule_based(["Sci-Fi", "Drama"], df, min_rating=7.5, top_n=5)

    print("\n  Cosine: requires liked history → skipped (cold-start limitation)")
    print("\n  ── Rule-Based (works without history):")
    for _, r in rule3.iterrows():
        print(f"    [{int(r['rank'])}] {r['title']:<35} [{r['genres']}]  ⭐{r['rating']}")
        print(f"        → {r['explanation']}")

    # ═══════════════════════════════════════════════════════
    # NEURAL NETWORK FULL REPORT
    # ═══════════════════════════════════════════════════════
    divider("═")
    print("🧠  NEURAL NETWORK — Full Evaluation")
    divider()

    feature_rows = []
    for _, row in df.iterrows():
        genre_vec = [1 if g in row["genre_list"] else 0 for g in all_genres]
        feature_rows.append(genre_vec)

    import numpy as np
    genre_mat = np.array(feature_rows)
    numeric   = df[["rating", "runtime", "popularity", "year"]].values
    X_raw     = np.hstack([genre_mat, numeric])
    y         = (df["rating"] >= 7.5).astype(int).values

    scaler    = MinMaxScaler()
    X_scaled  = scaler.fit_transform(X_raw)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model     = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred    = model.predict(X_test)

    print(f"\n  Accuracy : {accuracy_score(y_test, y_pred):.0%}")
    print(f"  Architecture: Input ({X_raw.shape[1]} features) → 32 → 16 → Output")
    print(f"  Label rule: rating ≥ 7.5 → 'Will Like' (class 1)\n")
    print(classification_report(y_test, y_pred, target_names=["Won't Like", "Will Like"]))

    # ═══════════════════════════════════════════════════════
    # SUMMARY TABLE
    # ═══════════════════════════════════════════════════════
    divider("═")
    print("📊  METHOD COMPARISON SUMMARY")
    divider()
    fmt = "  {:<28} {:<20} {:<12} {:<10} {}"
    print(fmt.format("Method", "Needs Liked Movies", "Filters", "Ranked", "Explanation"))
    divider()
    print(fmt.format("Cosine Similarity", "Yes (required)", "No", "By sim", "Genre/era match"))
    print(fmt.format("Rule-Based", "No", "Yes", "By rating", "Rules applied"))
    print(fmt.format("Neural Network", "No", "No", "By prob%", "Confidence level"))
    divider()
    print("\n✅ Evaluation complete!\n")


if __name__ == "__main__":
    evaluate()
