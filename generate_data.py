"""
generate_data.py
Run this FIRST to create movies.csv
Each movie now has at least 2 genres stored as a comma-separated string.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

MOVIE_GENRES = {
    # ── Action ──
    "The Dark Knight":           ["Action", "Crime", "Drama"],
    "John Wick":                 ["Action", "Thriller"],
    "Mad Max Fury Road":         ["Action", "Adventure", "Sci-Fi"],
    "Die Hard":                  ["Action", "Thriller"],
    "Top Gun Maverick":          ["Action", "Drama"],
    "Mission Impossible Fallout":["Action", "Thriller", "Adventure"],
    "The Bourne Identity":       ["Action", "Mystery", "Thriller"],
    "Casino Royale":             ["Action", "Thriller", "Adventure"],
    "Skyfall":                   ["Action", "Thriller", "Drama"],
    "Heat":                      ["Action", "Crime", "Drama"],

    # ── Comedy ──
    "The Hangover":              ["Comedy", "Adventure"],
    "Superbad":                  ["Comedy", "Drama"],
    "Step Brothers":             ["Comedy", "Drama"],
    "Knives Out":                ["Comedy", "Crime", "Mystery"],
    "Game Night":                ["Comedy", "Action", "Mystery"],
    "21 Jump Street":            ["Comedy", "Action", "Crime"],
    "Horrible Bosses":           ["Comedy", "Crime"],
    "Bad Boys":                  ["Comedy", "Action", "Crime"],
    "Bridesmaids":               ["Comedy", "Romance"],
    "The Grand Budapest Hotel":  ["Comedy", "Drama", "Mystery"],

    # ── Drama ──
    "The Shawshank Redemption":  ["Drama", "Crime"],
    "Forrest Gump":              ["Drama", "Romance"],
    "The Godfather":             ["Drama", "Crime"],
    "Cast Away":                 ["Drama", "Adventure"],
    "Good Will Hunting":         ["Drama", "Romance"],
    "A Beautiful Mind":          ["Drama", "Mystery"],
    "The Pursuit of Happyness":  ["Drama", "Biography"],
    "Spotlight":                 ["Drama", "Crime", "Mystery"],
    "Marriage Story":            ["Drama", "Romance"],
    "Schindler List":            ["Drama", "Biography", "History"],

    # ── Romance ──
    "Titanic":                   ["Romance", "Drama", "Adventure"],
    "The Notebook":              ["Romance", "Drama"],
    "La La Land":                ["Romance", "Drama", "Music"],
    "Pride and Prejudice":       ["Romance", "Drama"],
    "About Time":                ["Romance", "Drama", "Fantasy"],
    "Crazy Rich Asians":         ["Romance", "Comedy", "Drama"],
    "500 Days of Summer":        ["Romance", "Comedy", "Drama"],
    "Eternal Sunshine":          ["Romance", "Drama", "Sci-Fi"],
    "Before Sunrise":            ["Romance", "Drama"],
    "Her":                       ["Romance", "Drama", "Sci-Fi"],

    # ── Sci-Fi ──
    "Star Wars A New Hope":      ["Sci-Fi", "Action", "Adventure"],
    "Dune":                      ["Sci-Fi", "Adventure", "Drama"],
    "The Martian":               ["Sci-Fi", "Drama", "Adventure"],
    "Arrival":                   ["Sci-Fi", "Drama", "Mystery"],
    "Blade Runner 2049":         ["Sci-Fi", "Action", "Drama"],
    "Ex Machina":                ["Sci-Fi", "Drama", "Thriller"],
    "Gravity":                   ["Sci-Fi", "Drama", "Thriller"],
    "Contact":                   ["Sci-Fi", "Drama", "Mystery"],
    "2001 A Space Odyssey":      ["Sci-Fi", "Adventure", "Mystery"],
    "Inception":                 ["Sci-Fi", "Action", "Thriller"],

    # ── Horror ──
    "Get Out":                   ["Horror", "Thriller", "Mystery"],
    "A Quiet Place":             ["Horror", "Drama", "Sci-Fi"],
    "Hereditary":                ["Horror", "Drama", "Mystery"],
    "The Conjuring":             ["Horror", "Mystery", "Thriller"],
    "It":                        ["Horror", "Drama"],
    "Midsommar":                 ["Horror", "Drama", "Mystery"],
    "Us":                        ["Horror", "Thriller"],
    "Sinister":                  ["Horror", "Mystery", "Thriller"],
    "The Babadook":              ["Horror", "Drama", "Mystery"],
    "Annihilation":              ["Horror", "Sci-Fi", "Mystery"],

    # ── Animation ──
    "Toy Story":                 ["Animation", "Adventure", "Comedy"],
    "The Lion King":             ["Animation", "Adventure", "Drama"],
    "Up":                        ["Animation", "Adventure", "Comedy"],
    "WALL-E":                    ["Animation", "Adventure", "Romance"],
    "Finding Nemo":              ["Animation", "Adventure", "Comedy"],
    "Coco":                      ["Animation", "Adventure", "Drama"],
    "Inside Out":                ["Animation", "Adventure", "Drama"],
    "Zootopia":                  ["Animation", "Adventure", "Comedy"],
    "Moana":                     ["Animation", "Adventure", "Comedy"],
    "Encanto":                   ["Animation", "Comedy", "Drama"],

    # ── Thriller ──
    "Se7en":                     ["Thriller", "Crime", "Drama"],
    "Gone Girl":                 ["Thriller", "Drama", "Mystery"],
    "Parasite":                  ["Thriller", "Comedy", "Drama"],
    "No Country for Old Men":    ["Thriller", "Crime", "Drama"],
    "Prisoners":                 ["Thriller", "Crime", "Drama"],
    "Zodiac":                    ["Thriller", "Crime", "Drama"],
    "Memento":                   ["Thriller", "Mystery", "Drama"],
    "The Prestige":              ["Thriller", "Drama", "Mystery"],
    "Fight Club":                ["Thriller", "Drama"],
    "Interstellar":              ["Thriller", "Sci-Fi", "Drama"],

    # ── Fantasy ──
    "The Lord of the Rings":     ["Fantasy", "Adventure", "Drama"],
    "Harry Potter Sorcerers Stone": ["Fantasy", "Adventure", "Drama"],
    "The Hobbit":                ["Fantasy", "Adventure", "Action"],
    "Chronicles of Narnia":      ["Fantasy", "Adventure", "Drama"],
    "Doctor Strange":            ["Fantasy", "Action", "Adventure"],
    "Thor Ragnarok":             ["Fantasy", "Action", "Comedy"],
    "Avengers Endgame":          ["Fantasy", "Action", "Adventure"],
    "Black Panther":             ["Fantasy", "Action", "Adventure"],
    "Joker":                     ["Drama", "Thriller", "Crime"],
    "The Matrix":                ["Sci-Fi", "Action", "Thriller"],

    # ── Adventure ──
    "Jurassic Park":             ["Adventure", "Sci-Fi", "Thriller"],
    "Jurassic World":            ["Adventure", "Action", "Sci-Fi"],
    "Indiana Jones":             ["Adventure", "Action"],
    "Pirates of the Caribbean":  ["Adventure", "Action", "Fantasy"],
    "The Mummy":                 ["Adventure", "Action", "Comedy"],
    "Jumanji":                   ["Adventure", "Action", "Comedy"],
    "National Treasure":         ["Adventure", "Action", "Mystery"],
    "Guardians of the Galaxy":   ["Adventure", "Action", "Comedy"],
    "Spider-Man No Way Home":    ["Adventure", "Action", "Fantasy"],
    "Avatar":                    ["Adventure", "Action", "Sci-Fi"],
}

PRIMARY_GENRE = {title: genres[0] for title, genres in MOVIE_GENRES.items()}

FAMILY_SAFE = {"Animation", "Adventure", "Comedy", "Fantasy"}

rows = []
for i, (title, genre_list) in enumerate(MOVIE_GENRES.items()):
    primary = genre_list[0]
    genres_str = ", ".join(genre_list)          # "Action, Crime, Drama"
    is_family = int(primary in FAMILY_SAFE or
                    all(g in FAMILY_SAFE | {"Romance", "Drama"} for g in genre_list))
    rows.append({
        "movie_id":       i + 1,
        "title":          title,
        "genres":         genres_str,            # NEW: multi-genre comma-separated
        "primary_genre":  primary,               # NEW: first/main genre
        "runtime":        int(np.random.randint(85, 175)),
        "rating":         round(float(np.random.uniform(5.8, 9.5)), 1),
        "year":           int(np.random.randint(1994, 2024)),
        "popularity":     int(np.random.randint(200, 9999)),
        "family_friendly": is_family,
    })

df = pd.DataFrame(rows)
df.to_csv("movies.csv", index=False)

print(f"✅ Created movies.csv with {len(df)} movies.")
print(f"   Every movie now has at least 2 genres.")
print(f"\nSample multi-genre entries:")
print(df[["title", "genres"]].head(6).to_string(index=False))
print(f"\nPrimary genre distribution:")
print(df.groupby("primary_genre").size().to_string())
