# 🎬 CET251 – Movie Recommendation & Viewing Planner
### Project 13 | El Sewedy University of Technology

---

## 📁 Files in This Project

| File | What it does |
|------|-------------|
| `generate_data.py` | Creates the `movies.csv` dataset (run this FIRST) |
| `movies.csv` | 100 movies with genre, rating, runtime, etc. |
| `recommender.py` | Main program – run this to get recommendations |
| `evaluate.py` | Compares both AI methods & shows NN accuracy |
| `README.md` | This file |

---

## ✅ Requirements

You need **Python 3** and these libraries. Install them by running:

```
pip install pandas scikit-learn numpy
```

> If you're on a school computer or get errors, try:
> ```
> pip install pandas scikit-learn numpy --user
> ```

---

## 🚀 How to Run (Step by Step)

### Step 1 – Open a terminal (Command Prompt)
- On Windows: Press `Win + R`, type `cmd`, press Enter
- Navigate to the project folder:
  ```
  cd path\to\movie_recommender
  ```

### Step 2 – Generate the dataset
```
python generate_data.py
```
You should see: `✅ Created movies.csv with 100 movies`

### Step 3 – Run the main recommender
```
python recommender.py
```
The program will ask you questions like:
- Which movies have you liked?
- What genres do you prefer?
- Family-friendly only?
- Max runtime?
- How many movies per week?

**Example input session:**
```
Your liked movies: The Dark Knight, Inception
Your genres: Action, Thriller
Family-friendly only? (yes/no): no
Max movie runtime in minutes: 150
How many movies per week? 3
```

### Step 4 – Run the evaluation (for your report)
```
python evaluate.py
```
This shows the comparison between both methods and the neural network report.

---

## 🤖 AI Concepts Used

| Concept | Where Used |
|---------|-----------|
| **Cosine Similarity** | Method 1 – finds movies similar to ones you liked |
| **Rule-Based Search** | Method 2 – filters by genre, rating, runtime |
| **MLP Neural Network** | Predicts if you'll like a movie (0–100% score) |
| **Agents & Environments** | The recommender acts as an agent responding to user input |
| **Ranked Recommendation** | Results sorted by score/rating |

---

## 📊 What the Output Looks Like

```
── METHOD 1: Content-Based (Cosine Similarity) ──
🎥 Heat                                | Action      | ⭐ 8.4 | Score: 0.987
🎥 Mission Impossible Fallout          | Action      | ⭐ 8.1 | Score: 0.975

── METHOD 2: Rule-Based (Genre + Filters) ──
🎥 Skyfall                             | Action      | ⭐ 8.7 | 142 min
🎥 Casino Royale                       | Action      | ⭐ 8.3 | 130 min

── NEURAL NETWORK: Preference Prediction ──
Skyfall                             [████████░░] 83%
Casino Royale                       [███████░░░] 74%

── YOUR WEEKLY WATCH PLAN ──
📅 Saturday    → Skyfall (142 min)
📅 Sunday      → Casino Royale (130 min)
📅 Monday      → Heat (170 min)
```

---

## 🗂️ For Your Project Report

### CSP / Search Comparison:
- **Method 1 (Cosine Similarity):** Uses a mathematical score to find movies with similar features (genre, rating, runtime). Works best when the user provides liked movies.
- **Method 2 (Rule-Based):** Acts like a search with hard constraints (genre must match, rating above threshold). Works even with no history.

### Neural Network Details:
- **Model:** Multi-Layer Perceptron (MLP) from scikit-learn
- **Input features:** genre (encoded), rating, runtime, popularity, year
- **Output:** Probability that user will like the movie (1 = likely to like, 0 = not)
- **Label:** Movies with rating ≥ 7.5 are labeled as "liked"
- **Architecture:** Input → 16 neurons → 8 neurons → Output

### Evaluation Metrics:
Run `evaluate.py` to get accuracy and a full classification report.

---

## 👥 Team Info
- Course: CET251 – Introduction to Artificial Intelligence
- Project: #13 – Movie Recommendation & Viewing Planner
- University: El Sewedy University of Technology
