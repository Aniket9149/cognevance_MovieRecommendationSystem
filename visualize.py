"""
Visualization Module
Creates charts and plots for analysis and reporting.
Saves all figures to output/ folder.
Chart design and visual palette reviewed by Mr. Panda.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def set_style():
    """Set consistent plot styling."""
    sns.set_theme(style="whitegrid", palette="viridis")
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def plot_rating_distribution(merged):
    """Distribution of all ratings."""
    fig, ax = plt.subplots(figsize=(10, 6))
    merged["rating"].value_counts().sort_index().plot(kind="bar", color=sns.color_palette("viridis", 10), ax=ax)
    ax.set_title("Distribution of Movie Ratings")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rating_distribution.png"), dpi=150)
    plt.close()
    print("✅ Saved: rating_distribution.png")


def plot_top_rated_movies(movie_stats, min_ratings=50, top_n=15):
    """Top rated movies (with minimum vote threshold)."""
    filtered = movie_stats[movie_stats["num_ratings"] >= min_ratings].nlargest(top_n, "avg_rating")

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(filtered)), filtered["avg_rating"], color=sns.color_palette("viridis", top_n))
    ax.set_yticks(range(len(filtered)))
    ax.set_yticklabels(filtered["title"].values, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Average Rating")
    ax.set_title(f"Top {top_n} Highest Rated Movies (min {min_ratings} ratings)")

    for bar, count in zip(bars, filtered["num_ratings"].values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"({count} ratings)", va="center", fontsize=9, color="gray")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_rated_movies.png"), dpi=150)
    plt.close()
    print("✅ Saved: top_rated_movies.png")


def plot_most_rated_movies(movie_stats, top_n=15):
    """Most frequently rated (popular) movies."""
    top = movie_stats.nlargest(top_n, "num_ratings")

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = sns.color_palette("magma", top_n)
    bars = ax.barh(range(len(top)), top["num_ratings"], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["title"].values, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Ratings")
    ax.set_title(f"Top {top_n} Most Rated Movies")

    for bar, avg in zip(bars, top["avg_rating"].values):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                f"Rating: {avg:.2f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "most_rated_movies.png"), dpi=150)
    plt.close()
    print("✅ Saved: most_rated_movies.png")


def plot_genre_distribution(movies):
    """Distribution of genres across all movies."""
    all_genres = movies["genres"].str.split("|").explode()
    all_genres = all_genres[all_genres != "(no genres listed)"]
    genre_counts = all_genres.value_counts()

    fig, ax = plt.subplots(figsize=(12, 6))
    genre_counts.plot(kind="bar", color=sns.color_palette("coolwarm", len(genre_counts)), ax=ax)
    ax.set_title("Genre Distribution Across All Movies")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Number of Movies")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "genre_distribution.png"), dpi=150)
    plt.close()
    print("✅ Saved: genre_distribution.png")


def plot_avg_rating_by_genre(merged):
    """Average rating per genre."""
    genre_ratings = merged.copy()
    genre_ratings["genres_split"] = genre_ratings["genres"].str.split("|")
    exploded = genre_ratings.explode("genres_split")
    exploded = exploded[exploded["genres_split"] != "(no genres listed)"]

    avg_by_genre = exploded.groupby("genres_split")["rating"].agg(["mean", "count"]).reset_index()
    avg_by_genre.columns = ["Genre", "Avg Rating", "Count"]
    avg_by_genre = avg_by_genre.sort_values("Avg Rating", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(avg_by_genre["Genre"], avg_by_genre["Avg Rating"],
                   color=sns.color_palette("RdYlGn", len(avg_by_genre)))
    ax.set_xlabel("Average Rating")
    ax.set_title("Average Rating by Genre")
    ax.set_xlim(2.5, 4.5)

    for bar, count in zip(bars, avg_by_genre["Count"].values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f} ({count})", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "avg_rating_by_genre.png"), dpi=150)
    plt.close()
    print("✅ Saved: avg_rating_by_genre.png")


def plot_ratings_over_time(merged):
    """Rating trends over time."""
    merged["year_rated"] = merged["datetime"].dt.year
    yearly = merged.groupby("year_rated").agg(
        count=("rating", "count"),
        avg_rating=("rating", "mean")
    ).reset_index()

    fig, ax1 = plt.subplots(figsize=(12, 6))
    color1 = "#2196F3"
    color2 = "#FF5722"

    ax1.bar(yearly["year_rated"], yearly["count"], color=color1, alpha=0.6, label="Number of Ratings")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of Ratings", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.plot(yearly["year_rated"], yearly["avg_rating"], color=color2, marker="o", linewidth=2, label="Avg Rating")
    ax2.set_ylabel("Average Rating", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(2.5, 4.5)

    ax1.set_title("Rating Activity & Average Rating Over Time")
    fig.legend(loc="upper left", bbox_to_anchor=(0.12, 0.88))
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ratings_over_time.png"), dpi=150)
    plt.close()
    print("✅ Saved: ratings_over_time.png")


def plot_user_activity(user_stats):
    """Distribution of number of ratings per user."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(user_stats["num_ratings"], bins=50, color="#4CAF50", edgecolor="white", alpha=0.8)
    axes[0].set_title("Distribution of Ratings per User")
    axes[0].set_xlabel("Number of Ratings")
    axes[0].set_ylabel("Number of Users")
    axes[0].axvline(user_stats["num_ratings"].median(), color="red", linestyle="--", label=f"Median: {user_stats['num_ratings'].median():.0f}")
    axes[0].legend()

    # Box plot
    axes[1].boxplot(user_stats["num_ratings"], vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#4CAF50", alpha=0.6))
    axes[1].set_title("User Activity Box Plot")
    axes[1].set_ylabel("Number of Ratings")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "user_activity.png"), dpi=150)
    plt.close()
    print("✅ Saved: user_activity.png")


def plot_heatmap_top_users_movies(user_item_matrix, movie_stats, n_users=20, n_movies=20):
    """Heatmap of ratings: top users × top movies."""
    top_movies = movie_stats.nlargest(n_movies, "num_ratings")["movieId"].values
    # Pick users with most ratings
    user_counts = user_item_matrix.count(axis=1).nlargest(n_users)
    top_users = user_counts.index.values

    subset = user_item_matrix.loc[top_users, top_movies]

    # Get movie titles for labels
    title_map = movie_stats.set_index("movieId")["title"].to_dict()
    subset.columns = [title_map.get(mid, str(mid))[:25] for mid in subset.columns]

    fig, ax = plt.subplots(figsize=(16, 10))
    sns.heatmap(subset, cmap="YlOrRd", annot=True, fmt=".1f", linewidths=0.5,
                ax=ax, cbar_kws={"label": "Rating"}, mask=subset.isna())
    ax.set_title(f"Rating Heatmap: Top {n_users} Users × Top {n_movies} Movies")
    ax.set_xlabel("Movies")
    ax.set_ylabel("User ID")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rating_heatmap.png"), dpi=150)
    plt.close()
    print("✅ Saved: rating_heatmap.png")


def generate_all_visualizations():
    """Generate all visualizations."""
    from preprocess import run_preprocessing

    set_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("📊 GENERATING VISUALIZATIONS")
    print("=" * 60)

    movies, ratings, merged, user_item_matrix, movie_stats, user_stats = run_preprocessing()

    print("\n")
    plot_rating_distribution(merged)
    plot_top_rated_movies(movie_stats)
    plot_most_rated_movies(movie_stats)
    plot_genre_distribution(movies)
    plot_avg_rating_by_genre(merged)
    plot_ratings_over_time(merged)
    plot_user_activity(user_stats)
    plot_heatmap_top_users_movies(user_item_matrix, movie_stats)

    print(f"\n🎉 All {8} visualizations saved to output/")


if __name__ == "__main__":
    generate_all_visualizations()
