"""
Movie Recommendation Engine
Implements multiple recommendation approaches:
  1. Popularity-Based Recommendations
  2. Item-Based Collaborative Filtering (Cosine Similarity)
  3. Matrix Factorization Collaborative Filtering (SVD)
Tested and optimized in collaboration with Mr. Panda
"""

import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


# ============================================================
# 1. POPULARITY-BASED RECOMMENDER
# ============================================================
class PopularityRecommender:
    """Recommends top-rated movies with a minimum vote threshold."""

    def __init__(self, movie_stats, min_ratings=50):
        self.min_ratings = min_ratings
        self.popular = movie_stats[movie_stats["num_ratings"] >= min_ratings].copy()
        # Weighted rating (IMDB formula variant)
        C = self.popular["avg_rating"].mean()
        m = min_ratings
        self.popular["weighted_score"] = (
            (self.popular["num_ratings"] / (self.popular["num_ratings"] + m)) * self.popular["avg_rating"]
            + (m / (self.popular["num_ratings"] + m)) * C
        )
        self.popular = self.popular.sort_values("weighted_score", ascending=False)

    def recommend(self, n=10, genre=None):
        """Get top-n popular movies, optionally filtered by genre."""
        df = self.popular.copy()
        if genre:
            df = df[df["genres"].str.contains(genre, case=False, na=False)]
        result = df.head(n)[["title", "genres", "avg_rating", "num_ratings", "weighted_score"]]
        return result.reset_index(drop=True)


# ============================================================
# 2. ITEM-BASED COLLABORATIVE FILTERING
# ============================================================
class ItemBasedRecommender:
    """Recommends movies similar to a given movie using cosine similarity."""

    def __init__(self, user_item_matrix):
        print("🔧 Computing item-item similarity matrix...")
        # Fill NaN with 0 for similarity computation
        matrix_filled = user_item_matrix.fillna(0)
        # Compute cosine similarity between items (movies)
        self.similarity_matrix = pd.DataFrame(
            cosine_similarity(matrix_filled.T),
            index=user_item_matrix.columns,
            columns=user_item_matrix.columns,
        )
        self.user_item_matrix = user_item_matrix
        print("✅ Similarity matrix ready!")

    def recommend(self, movie_id, n=10, movies_df=None):
        """Get top-n movies similar to the given movie_id."""
        if movie_id not in self.similarity_matrix.index:
            print(f"❌ Movie ID {movie_id} not found in the matrix.")
            return pd.DataFrame()

        similar_scores = self.similarity_matrix[movie_id].drop(movie_id).sort_values(ascending=False)
        top_similar = similar_scores.head(n).reset_index()
        top_similar.columns = ["movieId", "similarity_score"]

        if movies_df is not None:
            top_similar = top_similar.merge(movies_df[["movieId", "title", "genres"]], on="movieId", how="left")

        return top_similar

    def recommend_for_user(self, user_id, n=10, movies_df=None):
        """Recommend movies for a user based on their highest-rated movies."""
        if user_id not in self.user_item_matrix.index:
            print(f"❌ User ID {user_id} not found.")
            return pd.DataFrame()

        user_ratings = self.user_item_matrix.loc[user_id].dropna()
        # Get top-rated movies by this user
        top_rated = user_ratings.sort_values(ascending=False).head(5)

        # Aggregate similarity scores from user's top-rated movies
        scores = pd.Series(dtype="float64")
        for movie_id, rating in top_rated.items():
            if movie_id in self.similarity_matrix.index:
                similar = self.similarity_matrix[movie_id] * rating
                scores = scores.add(similar, fill_value=0)

        # Remove movies already rated by user
        already_rated = user_ratings.index
        scores = scores.drop(labels=already_rated, errors="ignore")
        scores = scores.sort_values(ascending=False).head(n).reset_index()
        scores.columns = ["movieId", "predicted_score"]

        if movies_df is not None:
            scores = scores.merge(movies_df[["movieId", "title", "genres"]], on="movieId", how="left")

        return scores


# ============================================================
# 3. SVD-BASED MATRIX FACTORIZATION COLLABORATIVE FILTERING
# ============================================================
class SVDRecommender:
    """Matrix Factorization using Singular Value Decomposition (SVD)."""

    def __init__(self, user_item_matrix, k=50):
        from scipy.sparse.linalg import svds
        print(f"🔧 Training SVD Matrix Factorization model (k={k} latent factors)...")
        self.user_item_matrix = user_item_matrix

        # Normalize by subtracting user's mean rating
        matrix_values = user_item_matrix.values
        user_ratings_mean = np.nanmean(matrix_values, axis=1)
        matrix_demeaned = np.nan_to_num(matrix_values - user_ratings_mean.reshape(-1, 1), nan=0.0)

        # Compute truncated SVD
        # U: (n_users, k), sigma: (k,), Vt: (k, n_movies)
        U, sigma, Vt = svds(matrix_demeaned, k=k)
        sigma = np.diag(sigma)

        # Reconstruct predicted rating matrix
        all_user_predicted_ratings = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean.reshape(-1, 1)

        self.preds_df = pd.DataFrame(
            all_user_predicted_ratings,
            index=user_item_matrix.index,
            columns=user_item_matrix.columns
        )
        print("✅ SVD model trained successfully!")

    def recommend(self, user_id, movies_df, n=10):
        """Recommend top-n unseen movies for user_id based on SVD predictions."""
        if user_id not in self.preds_df.index:
            print(f"❌ User ID {user_id} not found.")
            return pd.DataFrame()

        user_row = self.user_item_matrix.loc[user_id]
        rated_movie_ids = user_row.dropna().index

        user_preds = self.preds_df.loc[user_id].drop(labels=rated_movie_ids, errors="ignore")
        top_movie_ids = user_preds.sort_values(ascending=False).head(n).reset_index()
        top_movie_ids.columns = ["movieId", "predicted_rating"]

        top_recs = top_movie_ids.merge(movies_df[["movieId", "title", "genres"]], on="movieId", how="left")
        return top_recs.reset_index(drop=True)


# ============================================================
# MAIN - Demo all recommenders (Reviewed by Mr. Panda)
# ============================================================
def main():
    from preprocess import run_preprocessing

    print("=" * 60)
    print("🎬 MOVIE RECOMMENDATION SYSTEM")
    print("=" * 60)

    # Run preprocessing
    movies, ratings, merged, user_item_matrix, movie_stats, user_stats = run_preprocessing()

    # ------- Popularity-Based -------
    print("\n" + "=" * 60)
    print("📌 1. POPULARITY-BASED RECOMMENDATIONS")
    print("=" * 60)
    pop_rec = PopularityRecommender(movie_stats, min_ratings=50)

    print("\n🏆 Top 10 Overall:")
    print(pop_rec.recommend(10).to_string(index=False))

    print("\n🎭 Top 5 Comedy:")
    print(pop_rec.recommend(5, genre="Comedy").to_string(index=False))

    print("\n🔫 Top 5 Action:")
    print(pop_rec.recommend(5, genre="Action").to_string(index=False))

    # ------- Item-Based CF -------
    print("\n" + "=" * 60)
    print("📌 2. ITEM-BASED COLLABORATIVE FILTERING")
    print("=" * 60)
    item_rec = ItemBasedRecommender(user_item_matrix)

    # Recommend movies similar to Toy Story (movieId=1)
    print("\n🎯 Movies similar to 'Toy Story (1995)' [ID=1]:")
    similar = item_rec.recommend(movie_id=1, n=10, movies_df=movies)
    print(similar.to_string(index=False))

    # Recommend for User 1
    print("\n👤 Recommendations for User 1:")
    user_recs = item_rec.recommend_for_user(user_id=1, n=10, movies_df=movies)
    print(user_recs.to_string(index=False))

    # Recommend for User 100
    print("\n👤 Recommendations for User 100:")
    user_recs_100 = item_rec.recommend_for_user(user_id=100, n=10, movies_df=movies)
    print(user_recs_100.to_string(index=False))

    # ------- SVD-Based CF -------
    print("\n" + "=" * 60)
    print("📌 3. SVD-BASED COLLABORATIVE FILTERING (Matrix Factorization)")
    print("=" * 60)
    svd_rec = SVDRecommender(user_item_matrix, k=50)

    print("\n👤 SVD Recommendations for User 1:")
    svd_recs = svd_rec.recommend(user_id=1, movies_df=movies, n=10)
    print(svd_recs.to_string(index=False))

    print("\n👤 SVD Recommendations for User 50:")
    svd_recs_50 = svd_rec.recommend(user_id=50, movies_df=movies, n=10)
    print(svd_recs_50.to_string(index=False))

    # Save results
    print("\n💾 Saving recommendation results...")
    pop_rec.recommend(20).to_csv(os.path.join(OUTPUT_DIR, "popular_recommendations.csv"), index=False)
    similar.to_csv(os.path.join(OUTPUT_DIR, "similar_to_toystory.csv"), index=False)
    user_recs.to_csv(os.path.join(OUTPUT_DIR, "user1_item_recommendations.csv"), index=False)
    svd_recs.to_csv(os.path.join(OUTPUT_DIR, "user1_svd_recommendations.csv"), index=False)
    print("✅ Results saved to output/")


if __name__ == "__main__":
    main()
