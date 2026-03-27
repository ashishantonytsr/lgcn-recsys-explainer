import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
USER_ID = 2

RATINGS_FILE = "../data/ratings.csv"
MOVIES_FILE = "../data/movies.csv"
RECS_FILE = "./recs_v1.csv"

OUTPUT_FILE = f"user_{USER_ID}_verify_v1.csv"
# -----------------------------

# Load datasets
ratings = pd.read_csv(RATINGS_FILE)
movies = pd.read_csv(MOVIES_FILE)
recs = pd.read_csv(RECS_FILE)

# Ensure correct types
ratings["movieId"] = ratings["movieId"].astype(int)
movies["movieId"] = movies["movieId"].astype(int)
recs["movieId"] = recs["movieId"].astype(int)

# -----------------------------
# USER RATED MOVIES (>=4)
# -----------------------------
user_ratings = ratings[
    (ratings["userId"] == USER_ID) & (ratings["rating"] >= 4)
]

rated_movie_ids = set(user_ratings["movieId"])

# -----------------------------
# USER RECOMMENDATIONS
# -----------------------------
user_recs = recs[recs["userId"] == USER_ID]
rec_movie_ids = set(user_recs["movieId"])

# -----------------------------
# UNION OF MOVIES
# -----------------------------
all_movie_ids = rated_movie_ids.union(rec_movie_ids)

verify_df = pd.DataFrame({"movieId": list(all_movie_ids)})

# Attach movie metadata
verify_df = verify_df.merge(
    movies[["movieId", "title", "genres"]],
    on="movieId",
    how="left"
)

# -----------------------------
# MARK IF RATED
# -----------------------------
verify_df["is_rated"] = verify_df["movieId"].apply(
    lambda x: 1 if x in rated_movie_ids else 0
)

# -----------------------------
# ADD RATING / SCORE COLUMN
# -----------------------------
rating_map = dict(zip(user_ratings.movieId, user_ratings.rating))
score_map = dict(zip(user_recs.movieId, user_recs.score))

def get_rating_or_score(movie_id):
    if movie_id in rating_map:
        return rating_map[movie_id]
    if movie_id in score_map:
        return score_map[movie_id]
    return None

verify_df["rating_score"] = verify_df["movieId"].apply(get_rating_or_score)

# -----------------------------
# SORT BY is_rated
# -----------------------------
verify_df = verify_df.sort_values("is_rated", ascending=False)

# Final column order
verify_df = verify_df[
    ["movieId", "title", "genres", "is_rated", "rating_score"]
]

# Save
verify_df.to_csv(OUTPUT_FILE, index=False)

print(f"{OUTPUT_FILE} created with {len(verify_df)} rows.")