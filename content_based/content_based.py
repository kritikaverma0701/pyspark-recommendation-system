"""Content-based (genre) item-kNN rating predictor, evaluated on the pipeline's train/test splits."""
from __future__ import annotations

import argparse
import os
import sys
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_pipeline"))
from data_processing import get_spark, load_processed_movies, load_split, size_label  # noqa: E402

MIN_RATING, MAX_RATING = 0.5, 5.0


def fit(train: DataFrame, movies: DataFrame) -> dict:
    """User means, global mean, and each user's train ratings with genres attached."""
    global_mean = train.agg(F.avg("rating")).first()[0]
    user_mean = train.groupBy("userId").agg(F.avg("rating").alias("user_mean")).cache()
    rated = (
        train.join(movies.select("movieId", "genre_list"), "movieId")
        .join(user_mean, "userId")
        .select(
            "userId",
            F.col("movieId").alias("j"),
            (F.col("rating") - F.col("user_mean")).alias("dev_j"),
            F.col("genre_list").alias("g_j"),
        )
        .cache()
    )
    rated.count()
    return {"global_mean": global_mean, "user_mean": user_mean, "rated": rated, "movies": movies}


def predict(model: dict, test: DataFrame, k: int, lam: float = 0.0) -> DataFrame:
    """Returns userId, movieId, rating, prediction for every test row.

    pred = mean_u + n/(n+lam) * sum(sim * (r_uj - mean_u)) / sum(|sim|) over the n <= k most
    genre-similar movies u rated in train; falls back to mean_u, then the global mean; clipped to [0.5, 5].
    Only (test row, same user's train rating) pairs are scored, never movie x movie.
    """
    t = test.join(model["movies"].select("movieId", F.col("genre_list").alias("g_i")), "movieId", "left")
    sim = F.size(F.array_intersect("g_i", "g_j")) / F.sqrt(F.size("g_i") * F.size("g_j"))
    pairs = t.select("userId", "movieId", "g_i").join(model["rated"], "userId").withColumn("sim", sim)
    rank = Window.partitionBy("userId", "movieId").orderBy(F.desc("sim"), "j")
    knn = (
        pairs.filter(F.col("sim") > 0)
        .withColumn("rn", F.row_number().over(rank))
        .filter(F.col("rn") <= k)
        .groupBy("userId", "movieId")
        .agg(
            (F.sum(F.col("sim") * F.col("dev_j")) / F.sum(F.abs("sim"))).alias("knn_dev"),
            F.count("*").alias("n"),
        )
        .withColumn("knn_dev", F.col("knn_dev") * F.col("n") / (F.col("n") + F.lit(lam)))
    )
    raw = F.coalesce(F.col("user_mean") + F.col("knn_dev"), F.col("user_mean"), F.lit(model["global_mean"]))
    return (
        t.join(model["user_mean"], "userId", "left")
        .join(knn, ["userId", "movieId"], "left")
        .select("userId", "movieId", "rating", F.least(F.greatest(raw, F.lit(MIN_RATING)), F.lit(MAX_RATING)).alias("prediction"))
    )


def evaluate(predictions: DataFrame) -> dict:
    ev = RegressionEvaluator(labelCol="rating", predictionCol="prediction")
    return {m: ev.setMetricName(m).evaluate(predictions) for m in ("rmse", "mae")}


def warm_rows(df: DataFrame, train: DataFrame) -> DataFrame:
    """Rows whose user and movie both appear in train (what ALS coldStartStrategy='drop' scores)."""
    return (
        df.join(train.select("userId").distinct(), "userId", "left_semi")
        .join(train.select("movieId").distinct(), "movieId", "left_semi")
    )


def run(spark, processed: str, sizes: list[int], ks: list[int], lams: list[float]) -> None:
    movies = load_processed_movies(spark, processed)
    print(f"{'size':<5} {'model':<20} {'fit_s':>7} {'pred_s':>7} {'rows':>9} {'rmse':>7} {'mae':>7}")
    for n in sizes:
        train, test = load_split(spark, processed, n)
        label = size_label(n)

        t0 = time.time()
        model = fit(train, movies)
        fit_s = time.time() - t0

        warm_test = warm_rows(test, train).cache()
        baseline = warm_test.join(model["user_mean"], "userId").withColumn("prediction", F.col("user_mean"))
        m = evaluate(baseline)
        print(f"{label:<5} {'user-mean':<20} {'':>7} {'':>7} {warm_test.count():>9,} {m['rmse']:>7.4f} {m['mae']:>7.4f}")

        for k in ks:
            for lam in lams:
                t1 = time.time()
                preds = predict(model, test, k, lam).cache()
                n_preds = preds.count()
                pred_s = time.time() - t1

                name = f"cb k={k} l={lam:g}"
                warm = evaluate(warm_rows(preds, train))
                full = evaluate(preds)
                print(f"{label:<5} {name + ' warm':<20} {fit_s:>7.1f} {pred_s:>7.1f} {warm_test.count():>9,} {warm['rmse']:>7.4f} {warm['mae']:>7.4f}")
                print(f"{label:<5} {name + ' full':<20} {'':>7} {'':>7} {n_preds:>9,} {full['rmse']:>7.4f} {full['mae']:>7.4f}")
                preds.unpersist()

        warm_test.unpersist()
        model["rated"].unpersist()
        model["user_mean"].unpersist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="processed", help="pipeline output directory")
    p.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 2_000_000, 5_000_000])
    p.add_argument("--k", type=int, nargs="+", default=[20], help="neighbourhood sizes to evaluate")
    p.add_argument("--lam", type=float, nargs="+", default=[10.0], help="shrinkage: neighbour term weighted by n/(n+lam)")
    p.add_argument("--memory", default="4g", help="spark.driver.memory")
    args = p.parse_args()

    spark = get_spark(app_name="content-based", memory=args.memory)
    spark.sparkContext.setLogLevel("WARN")
    try:
        run(spark, args.processed, args.sizes, args.k, args.lam)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
