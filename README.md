# 🎬 Movie Recommendation System

> **Cognevance Technologies** - Artificial Intelligence & Machine Learning Project (Level 1 - Easy)

## 📌 Project Overview

An AI-based movie recommendation system that suggests movies to users based on their interests and ratings. The system implements three different recommendation approaches:

1. **Popularity-Based** - Recommends top-rated movies using a weighted scoring formula
2. **Item-Based Collaborative Filtering** - Finds similar movies using cosine similarity
3. **SVD-Based Collaborative Filtering** - Matrix Factorization using Truncated Singular Value Decomposition (SVD) for personalized recommendations

## 🗂️ Project Structure

```
cognevance_MovieRecommendationSystem/
├── main.py                 # Main entry point - runs complete pipeline
├── download_dataset.py     # Downloads MovieLens dataset
├── preprocess.py           # Data cleaning & preprocessing
├── recommender.py          # Recommendation engines (3 approaches)
├── visualize.py            # Charts & visualizations
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── reports/
│   └── PROJECT_REPORT.md   # Detailed project report
├── data/                   # Raw dataset (auto-downloaded)
│   └── ml-latest-small/
└── output/                 # Generated outputs (CSV files & PNG charts)
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.8+ | Core programming language |
| Pandas | Data manipulation & analysis |
| NumPy | Numerical computations |
| Scikit-learn | Cosine similarity computation |
| SciPy | Sparse linear algebra & SVD Matrix Factorization |
| Matplotlib | Static visualizations |
| Seaborn | Statistical plots |

## 📊 Dataset

**MovieLens ml-latest-small** by GroupLens Research
- ~100,000 ratings
- ~9,000 movies
- ~600 users
- Rating scale: 0.5 to 5.0

The dataset is auto-downloaded when you run the project.

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the complete pipeline
```bash
python main.py
```

This will:
- Download the MovieLens dataset
- Preprocess and clean the data
- Run all 3 recommendation engines
- Generate 8 visualizations
- Save all outputs to `output/`

### 3. Run individual modules (optional)
```bash
python download_dataset.py    # Only download data
python preprocess.py          # Only preprocess
python recommender.py         # Only run recommenders
python visualize.py           # Only generate charts
```

## 📈 Output Visualizations

| Chart | Description |
|---|---|
| `rating_distribution.png` | Distribution of all user ratings |
| `top_rated_movies.png` | Highest rated movies (min 50 votes) |
| `most_rated_movies.png` | Most frequently rated movies |
| `genre_distribution.png` | Genre breakdown across all movies |
| `avg_rating_by_genre.png` | Average rating per genre |
| `ratings_over_time.png` | Rating trends over years |
| `user_activity.png` | User engagement analysis |
| `rating_heatmap.png` | Heatmap of top users × top movies |

## 🔍 Recommendation Approaches

### 1. Popularity-Based
- Uses weighted rating formula (similar to IMDB's approach)
- Minimum rating threshold to filter out low-sample movies
- Supports genre-specific recommendations

### 2. Item-Based Collaborative Filtering
- Builds item-item similarity matrix using cosine similarity
- Recommends movies similar to a given movie
- Generates personalized recommendations based on user's top-rated movies

### 3. SVD (Singular Value Decomposition)
- Matrix factorization via SciPy Truncated SVD (50 latent factors)
- Predicts continuous ratings for unseen movies per user
- Fast, scalable linear algebra decomposition

## 📝 Project Workflow

```
Download Dataset -> Clean & Preprocess -> Analyze Data
    |
    v
Build User-Item Matrix -> Compute Similarities
    |
    v
Run Recommenders (Popularity / Item-CF / SVD)
    |
    v
Generate Visualizations -> Save Results -> Report
```

## 👨‍💻 Author & Acknowledgments

- **Author:** Built as part of Cognevance Technologies AI & ML Internship Program.
- **Project Reviewer:** Technical design and verification assisted by Mr. Panda.

## 📧 Contact

For queries: support@cognevance.online
