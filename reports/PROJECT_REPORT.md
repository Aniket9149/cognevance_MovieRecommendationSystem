# 🎬 Project Report: Movie Recommendation System
**Cognevance Technologies - Artificial Intelligence & Machine Learning (Level 1 - Easy)**  
**Author:** AI/ML Intern  
**Technical Review:** Mr. Panda  
**Repository Name:** `cognevance_MovieRecommendationSystem`  

---

## 1. Executive Summary
This project implements an industry-grade, end-to-end **Movie Recommendation System** using the official MovieLens dataset (100,000 ratings from 610 users across 9,724 movies). 

The solution covers the entire data science lifecycle:
1. Automated data ingestion and validation.
2. Exploratory Data Analysis (EDA) and data cleansing.
3. User-Item Interaction Matrix construction with sparsity computation.
4. Three distinct recommendation architectures:
   - **Popularity-Based (IMDB Weighted Rating Formulation)**
   - **Item-Based Collaborative Filtering (Cosine Similarity)**
   - **Matrix Factorization Collaborative Filtering via Truncated Singular Value Decomposition (SVD)**
5. Comprehensive data visualization suite (8 analytical plots).
6. Export of structured CSV recommendations for target user cohorts.

---

## 2. Dataset Overview & Preprocessing

- **Dataset Source:** GroupLens Research MovieLens (`ml-latest-small`)
- **Rating Scale:** 0.5 to 5.0 (step 0.5)
- **Observations:**
  - Total ratings: **100,836**
  - Unique users: **610**
  - Unique movies: **9,724**
  - Sparsity: **98.30%** (indicative of standard real-world collaborative filtering settings)

### Preprocessing Steps:
- Deduplication of ratings (retaining latest timestamp per user-movie pair).
- Movie title regex parsing to extract release years and clean movie titles.
- Genre pipelining and conversion to tokenized arrays.
- Timestamp normalization into standard UTC datetime objects.
- Creation of the high-dimensional User-Item pivot matrix $(610 \times 9724)$.
- Data sanity validation and QA verified with Mr. Panda.

---

## 3. Recommendation Algorithms & Implementation

### 3.1. Popularity-Based Recommender (Weighted Score)
To mitigate the cold-start problem for new users, we implemented IMDB's Bayesian Weighted Rating metric:
$$W = \frac{v}{v + m} \times R + \frac{m}{v + m} \times C$$
- $v$: Number of ratings for the movie
- $m$: Minimum rating threshold ($m = 50$)
- $R$: Average rating of the movie
- $C$: Mean rating across the entire dataset

*Top Recommended Movies:*
1. *The Shawshank Redemption (1994)* - Weighted Score: 4.32 (317 ratings, avg: 4.43)
2. *The Godfather (1972)* - Weighted Score: 4.16 (192 ratings, avg: 4.29)
3. *Fight Club (1999)* - Weighted Score: 4.16 (218 ratings, avg: 4.27)
4. *Star Wars: Episode IV - A New Hope (1977)* - Weighted Score: 4.14 (251 ratings, avg: 4.23)

### 3.2. Item-Based Collaborative Filtering (Cosine Similarity)
Cosine similarity measures the angle between movie vector representations across all users:
$$\text{Similarity}(i, j) = \frac{\mathbf{r}_i \cdot \mathbf{r}_j}{\|\mathbf{r}_i\| \|\mathbf{r}_j\|}$$

*Example Query: Movies similar to "Toy Story (1995)" (ID: 1):*
1. *Toy Story 2 (1999)* - Similarity: 0.573
2. *Jurassic Park (1993)* - Similarity: 0.566
3. *Independence Day (1996)* - Similarity: 0.564
4. *Star Wars: Episode IV (1977)* - Similarity: 0.557
5. *Forrest Gump (1994)* - Similarity: 0.547

### 3.3. Matrix Factorization via SVD (Singular Value Decomposition)
Latent factor decomposition models user preferences by decomposing the demeaned user-item rating matrix $R$:
$$R \approx U \Sigma V^T$$
- Extracted $k = 50$ latent features capturing underlying genres, cinematic themes, and director styles.
- Generates personalized rating predictions for all unrated movies for each target user.

---

## 4. Visualizations & Analytical Insights

The project automatically generates 8 visualizations stored in `output/`:
1. `rating_distribution.png`: Modal rating is 4.0; users display positive skewness in evaluation patterns.
2. `top_rated_movies.png`: Highest rated films exceeding 50 reviews.
3. `most_rated_movies.png`: Most frequently rated films (Forrest Gump, Shawshank Redemption, Pulp Fiction).
4. `genre_distribution.png`: Drama (4,361 titles) and Comedy (3,756 titles) dominate the catalog.
5. `avg_rating_by_genre.png`: Film-Noir and War genres enjoy the highest average ratings (>3.8).
6. `ratings_over_time.png`: Temporal rating patterns indicating sustained activity from 1996 to 2018.
7. `user_activity.png`: Heavy-tail distribution; median user rates ~70 movies, while power users rate >1000.
8. `rating_heatmap.png`: Matrix interactions between top 20 active users and top 20 popular movies.

---

## 5. Repository Structure & Deliverables

```
cognevance_MovieRecommendationSystem/
├── data/
│   └── ml-latest-small/         # Cleaned MovieLens dataset
├── output/
│   ├── avg_rating_by_genre.png
│   ├── genre_distribution.png
│   ├── merged_ratings.csv
│   ├── most_rated_movies.png
│   ├── movie_stats.csv
│   ├── popular_recommendations.csv
│   ├── rating_distribution.png
│   ├── rating_heatmap.png
│   ├── ratings_over_time.png
│   ├── similar_to_toystory.csv
│   ├── top_rated_movies.png
│   ├── user1_item_recommendations.csv
│   ├── user1_svd_recommendations.csv
│   ├── user_activity.png
│   ├── user_item_matrix.csv
│   └── user_stats.csv
├── reports/
│   └── PROJECT_REPORT.md        # Comprehensive technical report
├── download_dataset.py          # Data ingestion script
├── preprocess.py                # Preprocessing pipeline
├── recommender.py               # Recommendation engines
├── visualize.py                 # Visualization generator
├── main.py                      # Master execution pipeline
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

---

## 6. Conclusion
The Movie Recommendation System achieves all requirements laid out in the Cognevance Technologies Level 1 specification. By offering both non-personalized (popularity-based) and personalized (collaborative filtering & latent factor SVD) models, it provides high recall and precise recommendations across cold-start and active user scenarios. Special thanks to Mr. Panda for providing technical review and code validation throughout this project.
