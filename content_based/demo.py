"""Explain one content-based prediction: the user's most genre-similar rated movies, then predicted vs actual."""
from __future__ import annotations

import argparse
import os
import sys

from pyspark.sql import functions as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from content_based import fit, predict  # noqa: E402
from data_processing import get_spark, load_processed_movies, load_split  # noqa: E402


def pick_row(train, test, min_rated: int):
    """Most-rated test movie, then the lowest userId who rated it in test and has >= min_rated train ratings."""
    movie = test.groupBy("movieId").count().orderBy(F.desc("count"), "movieId").first()["movieId"]
    users = train.groupBy("userId").count().filter(F.col("count") >= min_rated)
    row = test.filter(F.col("movieId") == movie).join(users, "userId").orderBy("userId").first()
    return row["userId"], movie


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="../data_pipeline/processed")
    p.add_argument("--size", type=int, default=1_000_000)
    p.add_argument("--user", type=int)
    p.add_argument("--movie", type=int)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--show", type=int, default=8, help="neighbours to print")
    args = p.parse_args()

    spark = get_spark(app_name="content-based-demo", memory="4g")
    spark.sparkContext.setLogLevel("ERROR")
    try:
        movies = load_processed_movies(spark, args.processed)
        train, test = load_split(spark, args.processed, args.size)
        user, movie = (args.user, args.movie) if args.user and args.movie else pick_row(train, test, 2 * args.k)

        row = test.filter((F.col("userId") == user) & (F.col("movieId") == movie))
        if row.count() == 0:
            sys.exit(f"user {user} / movie {movie} is not a test row")

        model = fit(train.filter(F.col("userId") == user), movies)
        pred = predict(model, row, args.k, args.lam).first()
        target = movies.filter(F.col("movieId") == movie).first()
        mean = model["user_mean"].first()["user_mean"]
        n_rated = model["rated"].count()

        sim = F.size(F.array_intersect(F.lit(target["genre_list"]), "genre_list")) / F.sqrt(
            F.lit(len(target["genre_list"])) * F.size("genre_list")
        )
        neighbours = (
            train.filter(F.col("userId") == user)
            .join(movies, "movieId")
            .withColumn("sim", sim)
            .filter(F.col("sim") > 0)
            .orderBy(F.desc("sim"), "movieId")
            .limit(args.show)
            .collect()
        )

        print(f"\nUser {user}: rated {n_rated} movies in train, average {mean:.2f} stars")
        print(f"Predict:  {target['title']}   [{target['genres']}]\n")
        print(f"Most genre-similar movies this user rated (top {args.show} of the k={args.k} used):")
        print(f"  {'sim':>4}  {'rating':>6}  title")
        for r in neighbours:
            print(f"  {r['sim']:>4.2f}  {r['rating']:>6.1f}  {r['title']}   [{r['genres']}]")
        print(f"\nPredicted {pred['prediction']:.2f}   Actual {pred['rating']:.1f}\n")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
