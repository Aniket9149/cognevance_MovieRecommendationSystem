"""
Data Preprocessing Module
- Loads raw MovieLens data
- Cleans and merges datasets
- Creates user-item matrix
- Exports cleaned data for downstream tasks

Data pipeline audit and validation supported by Mr. Panda.
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "ml-latest-small")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def load_data():
    """Load raw CSV files from MovieLens dataset."""
    print("📂 Loading raw data...")
    movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    tags = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))
    print(f"   Movies:  {movies.shape[0]} rows")
    print(f"   Ratings: {ratings.shape[0]} rows")
    print(f"   Tags:    {tags.shape[0]} rows")
    return movies, ratings, tags


def clean_data(movies, ratings):
    """Clean and preprocess the data."""
    print("\n🧹 Cleaning data...")

    # 1. Remove duplicate ratings (keep latest)
    ratings_clean = ratings.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    )
    removed = len(ratings) - len(ratings_clean)
    print(f"   Removed {removed} duplicate ratings")

    # 2. Split genres into list
    movies["genres_list"] = movies["genres"].apply(
        lambda x: x.split("|") if x != "(no genres listed)" else []
    )

    # 3. Extract year from title
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$")
    movies["year"] = pd.to_numeric(movies["year"], errors="coerce")
    movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)

    # 4. Merge ratings with movie info
    merged = ratings_clean.merge(movies, on="movieId", how="left")

    # 5. Convert timestamp to datetime
    merged["datetime"] = pd.to_datetime(merged["timestamp"], unit="s")

    print(f"   Merged dataset: {merged.shape[0]} rows, {merged.shape[1]} columns")
    return movies, ratings_clean, merged


def create_user_item_matrix(merged):
    """Create user-item rating matrix for collaborative filtering."""
    print("\n📊 Creating user-item matrix...")
    user_item_matrix = merged.pivot_table(
        index="userId", columns="movieId", values="rating"
    )
    sparsity = 1 - (user_item_matrix.count().sum() / (user_item_matrix.shape[0] * user_item_matrix.shape[1]))
    print(f"   Matrix shape: {user_item_matrix.shape}")
    print(f"   Sparsity: {sparsity:.2%}")
    return user_item_matrix


def compute_stats(merged, movies):
    """Compute useful statistics."""
    print("\n📈 Computing statistics...")

    # Ratings per movie
    movie_stats = merged.groupby("movieId").agg(
        num_ratings=("rating", "count"),
        avg_rating=("rating", "mean"),
        std_rating=("rating", "std")
    ).reset_index()
    movie_stats = movie_stats.merge(movies[["movieId", "title", "genres"]], on="movieId")

    # Ratings per user
    user_stats = merged.groupby("userId").agg(
        num_ratings=("rating", "count"),
        avg_rating=("rating", "mean")
    ).reset_index()

    print(f"   Movies rated: {movie_stats.shape[0]}")
    print(f"   Active users: {user_stats.shape[0]}")
    print(f"   Avg ratings/user: {user_stats['num_ratings'].mean():.1f}")
    print(f"   Avg ratings/movie: {movie_stats['num_ratings'].mean():.1f}")

    return movie_stats, user_stats


def run_preprocessing():
    """Run the full preprocessing pipeline."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    movies, ratings, tags = load_data()
    movies, ratings_clean, merged = clean_data(movies, ratings)
    user_item_matrix = create_user_item_matrix(merged)
    movie_stats, user_stats = compute_stats(merged, movies)

    # Save processed data
    print("\n💾 Saving processed data...")
    merged.to_csv(os.path.join(OUTPUT_DIR, "merged_ratings.csv"), index=False)
    movie_stats.to_csv(os.path.join(OUTPUT_DIR, "movie_stats.csv"), index=False)
    user_stats.to_csv(os.path.join(OUTPUT_DIR, "user_stats.csv"), index=False)
    user_item_matrix.to_csv(os.path.join(OUTPUT_DIR, "user_item_matrix.csv"))
    print("✅ Preprocessing complete! Files saved to output/")

    return movies, ratings_clean, merged, user_item_matrix, movie_stats, user_stats


if __name__ == "__main__":
    run_preprocessing()
