"""Hybrid movie recommendation system.

Combines content similarity from genres with collaborative item similarity from
sample user ratings. Designed as an educational project with a text interface.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = pd.read_csv(BASE_DIR / "movies.csv")
    ratings = pd.read_csv(BASE_DIR / "ratings.csv")
    required_movies = {"movie_id", "title", "genres", "year"}
    required_ratings = {"user_id", "movie_id", "rating"}
    if not required_movies.issubset(movies.columns):
        raise ValueError("movies.csv is missing required columns")
    if not required_ratings.issubset(ratings.columns):
        raise ValueError("ratings.csv is missing required columns")
    return movies, ratings


def content_scores(movies: pd.DataFrame, selected_index: int) -> pd.Series:
    vectorizer = TfidfVectorizer(token_pattern=r"[^|]+")
    matrix = vectorizer.fit_transform(movies["genres"].fillna(""))
    scores = cosine_similarity(matrix[selected_index], matrix).flatten()
    return pd.Series(scores, index=movies.index)


def collaborative_scores(
    movies: pd.DataFrame, ratings: pd.DataFrame, selected_movie_id: int
) -> pd.Series:
    user_item = ratings.pivot_table(
        index="user_id", columns="movie_id", values="rating"
    ).fillna(0)
    if selected_movie_id not in user_item.columns:
        return pd.Series(0.0, index=movies.index)
    item_similarity = cosine_similarity(user_item.T)
    sim_df = pd.DataFrame(
        item_similarity, index=user_item.columns, columns=user_item.columns
    )
    by_id = sim_df[selected_movie_id]
    return movies["movie_id"].map(by_id).fillna(0.0)


def recommend(
    title: str,
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    top_n: int = 5,
    content_weight: float = 0.6,
) -> pd.DataFrame:
    matches = movies[movies["title"].str.contains(title, case=False, regex=False)]
    if matches.empty:
        raise ValueError(f'No title found containing "{title}".')
    selected = matches.iloc[0]
    selected_index = selected.name
    c_scores = content_scores(movies, selected_index)
    cf_scores = collaborative_scores(movies, ratings, int(selected["movie_id"]))
    combined = content_weight * c_scores + (1 - content_weight) * cf_scores
    result = movies.copy()
    result["score"] = combined
    result = result[result["movie_id"] != selected["movie_id"]]
    result = result.sort_values(["score", "year"], ascending=[False, False]).head(top_n)
    return result[["title", "year", "genres", "score"]]


def interactive() -> int:
    movies, ratings = load_data()
    print("\nHybrid Movie Recommendation System")
    print("Type part of a movie title, or type 'list' to see available movies.")
    while True:
        query = input("\nMovie title (or quit): ").strip()
        if query.lower() in {"quit", "exit", "q"}:
            return 0
        if query.lower() == "list":
            print(movies[["title", "year"]].to_string(index=False))
            continue
        try:
            results = recommend(query, movies, ratings)
            print("\nRecommended titles:")
            print(results.to_string(index=False, formatters={"score": "{:.3f}".format}))
        except ValueError as exc:
            print(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate hybrid movie recommendations.")
    parser.add_argument("--title", help="Movie title or partial title")
    parser.add_argument("--top", type=int, default=5, help="Number of recommendations")
    args = parser.parse_args()
    try:
        movies, ratings = load_data()
        if args.title:
            print(recommend(args.title, movies, ratings, max(1, args.top)).to_string(index=False))
            return 0
        return interactive()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
