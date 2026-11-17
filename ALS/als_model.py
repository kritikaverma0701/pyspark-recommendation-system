# %%
"""ALS (Alternating Least Squares) recommender on the MovieLens splits.

Trains PySpark MLlib ALS on each processed dataset size, evaluates RMSE/MAE on
the matching test split, and records training time and memory usage so the
results can be compared against the content-based similarity algorithm.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time

from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def _add_data_processing_to_path() -> None:
    """data_processing.py lives in a sibling folder, so make it importable."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [here, os.path.dirname(here)]
    parent = os.path.dirname(here)
    if os.path.isdir(parent):
        candidates += [os.path.join(parent, d) for d in sorted(os.listdir(parent))]
    for d in candidates:
        if os.path.isfile(os.path.join(d, "data_processing.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            return
    raise ImportError(
        "could not find data_processing.py next to this file or in a sibling folder"
    )


_add_data_processing_to_path()

from data_processing import (  # noqa: E402
    SEED,
    get_spark,
    load_processed_movies,
    load_split,
    size_label,
    train_test_split,
)

try:
    import psutil
except ImportError:  # memory sampling is optional
    psutil = None


MIN_RATING = 0.5
MAX_RATING = 5.0
MB = 1024 * 1024

RANK = 10
REG_PARAM = 0.1
MAX_ITER = 10

TUNE_RANKS = [8, 10, 20, 50]
TUNE_REGS = [0.01, 0.05, 0.1, 0.2]

RESULT_FIELDS = [
    "algorithm", "size", "label", "train_rows", "test_rows", "train_users",
    "train_movies", "rank", "reg_param", "max_iter", "tune_time_s",
    "train_time_s", "eval_time_s", "total_time_s", "rmse", "mae",
    "rmse_warm", "mae_warm", "coverage", "peak_jvm_heap_mb",
    "peak_driver_rss_mb", "spark_memory", "seed",
]


class ResourceMonitor:
    """Samples JVM heap and driver process memory while a block of code runs.

    In local mode the executors live inside the driver JVM, so the JVM heap
    peak is the memory the ALS factor matrices and shuffles actually needed.
    """

    def __init__(self, spark: SparkSession, interval: float = 0.25) -> None:
        self.spark = spark
        self.interval = interval
        self.peak_jvm_mb = 0.0
        self.peak_rss_mb = 0.0 if psutil is not None else None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _jvm_used_mb(self) -> float:
        runtime = self.spark._jvm.java.lang.Runtime.getRuntime()
        return (runtime.totalMemory() - runtime.freeMemory()) / MB

    def _rss_mb(self) -> float:
        proc = psutil.Process()
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total / MB

    def sample(self) -> None:
        try:
            self.peak_jvm_mb = max(self.peak_jvm_mb, self._jvm_used_mb())
        except Exception:
            pass
        if psutil is not None:
            try:
                self.peak_rss_mb = max(self.peak_rss_mb, self._rss_mb())
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self) -> "ResourceMonitor":
        self.sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.interval + 1)
        self.sample()


def build_als(rank: int = RANK, reg_param: float = REG_PARAM, max_iter: int = MAX_ITER, seed: int = SEED) -> ALS:
    return ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=rank,
        regParam=reg_param,
        maxIter=max_iter,
        coldStartStrategy="nan",  # keep cold rows so we can measure coverage
        nonnegative=False,
        implicitPrefs=False,
        seed=seed,
    )


def train_als(train: DataFrame, rank: int = RANK, reg_param: float = REG_PARAM, max_iter: int = MAX_ITER, seed: int = SEED) -> tuple[ALSModel, float]:
    """Fit ALS and return the model plus wall-clock training seconds."""
    t0 = time.time()
    model = build_als(rank, reg_param, max_iter, seed).fit(train)
    return model, time.time() - t0


def warm_up(spark: SparkSession, train: DataFrame, seed: int = SEED) -> float:
    """Run a throwaway fit so JIT compilation is not charged to the first size.

    Without this the smallest dataset looks the slowest and the scaling curve
    is meaningless.
    """
    t0 = time.time()
    sample = train.limit(20_000).cache()
    sample.count()
    model = build_als(rank=5, reg_param=REG_PARAM, max_iter=2, seed=seed).fit(sample)
    predict(model, sample, 3.5).select(F.avg("prediction")).first()
    sample.unpersist()
    return time.time() - t0


def predict(model: ALSModel, test: DataFrame, fallback: float) -> DataFrame:
    """Score the test split, clamping to the rating range.

    Cold users/movies have no learned factors and come back as NaN; those fall
    back to the training mean so ALS is scored on every test row the
    content-based model also sees.
    """
    raw = F.col("prediction").cast("double")
    scored = raw.isNotNull() & ~F.isnan(raw)
    clamped = F.least(F.greatest(raw, F.lit(MIN_RATING)), F.lit(MAX_RATING))
    return (
        model.transform(test)
        .withColumn("scored", scored)
        .withColumn("prediction", F.when(scored, clamped).otherwise(F.lit(float(fallback))))
    )


def evaluate(predictions: DataFrame) -> dict:
    """RMSE/MAE over every test row, and over the rows ALS could score."""
    err = F.col("prediction") - F.col("rating").cast("double")
    sq, ab = err * err, F.abs(err)
    warm = F.col("scored")

    row = predictions.select(
        F.count(F.lit(1)).alias("n"),
        F.sum(warm.cast("int")).alias("n_scored"),
        F.avg(sq).alias("mse"),
        F.avg(ab).alias("mae"),
        F.avg(F.when(warm, sq)).alias("mse_warm"),
        F.avg(F.when(warm, ab)).alias("mae_warm"),
    ).first()

    def rmse(mse) -> float | None:
        return round(mse ** 0.5, 4) if mse is not None else None

    def rnd(x) -> float | None:
        return round(x, 4) if x is not None else None

    return {
        "rmse": rmse(row["mse"]),
        "mae": rnd(row["mae"]),
        "rmse_warm": rmse(row["mse_warm"]),
        "mae_warm": rnd(row["mae_warm"]),
        "coverage": round((row["n_scored"] or 0) / row["n"], 4) if row["n"] else None,
    }


def tune(train: DataFrame, ranks: list[int], regs: list[float], max_iter: int = MAX_ITER, seed: int = SEED) -> tuple[int, float, list[dict]]:
    """Grid search rank x regParam on a validation slice carved out of train."""
    sub_train, valid = train_test_split(train, test_frac=0.2, seed=seed + 1)
    sub_train, valid = sub_train.cache(), valid.cache()
    fallback = sub_train.select(F.avg("rating")).first()[0]
    sub_train.count(), valid.count()

    trials: list[dict] = []
    for rank in ranks:
        for reg in regs:
            model, fit_s = train_als(sub_train, rank, reg, max_iter, seed)
            metrics = evaluate(predict(model, valid, fallback))
            trials.append({"rank": rank, "reg_param": reg, "fit_s": round(fit_s, 1), **metrics})
            print(f"      rank={rank:<3} reg={reg:<5} rmse={metrics['rmse']}  mae={metrics['mae']}  ({fit_s:.1f}s)")

    sub_train.unpersist(), valid.unpersist()
    best = min(trials, key=lambda t: t["rmse"])
    print(f"      best: rank={best['rank']} reg={best['reg_param']} rmse={best['rmse']}")
    return best["rank"], best["reg_param"], trials


def benchmark_size(spark: SparkSession, data_dir: str, n: int, rank: int, reg_param: float, max_iter: int, seed: int, do_tune: bool, spark_memory: str) -> dict:
    label = size_label(n)
    t_start = time.time()

    train, test = load_split(spark, data_dir, n)
    train, test = train.cache(), test.cache()
    n_train, n_test = train.count(), test.count()
    fallback = train.select(F.avg("rating")).first()[0]

    tune_time = 0.0
    if do_tune:
        print(f"[{label}] tuning on a validation slice of train")
        t_tune = time.time()
        rank, reg_param = tune(train, TUNE_RANKS, TUNE_REGS, max_iter, seed)[:2]
        tune_time = time.time() - t_tune

    with ResourceMonitor(spark) as monitor:
        model, train_time = train_als(train, rank, reg_param, max_iter, seed)

        t_eval = time.time()
        predictions = predict(model, test, fallback).cache()
        metrics = evaluate(predictions)
        eval_time = time.time() - t_eval

    result = {
        "algorithm": "ALS",
        "size": n,
        "label": label,
        "train_rows": n_train,
        "test_rows": n_test,
        "train_users": model.userFactors.count(),
        "train_movies": model.itemFactors.count(),
        "rank": rank,
        "reg_param": reg_param,
        "max_iter": max_iter,
        "tune_time_s": round(tune_time, 2),
        "train_time_s": round(train_time, 2),
        "eval_time_s": round(eval_time, 2),
        "total_time_s": round(time.time() - t_start, 2),
        **metrics,
        "peak_jvm_heap_mb": round(monitor.peak_jvm_mb, 1),
        "peak_driver_rss_mb": round(monitor.peak_rss_mb, 1) if monitor.peak_rss_mb is not None else None,
        "spark_memory": spark_memory,
        "seed": seed,
    }
    result["_model"] = model
    result["_train"] = train
    result["_predictions"] = predictions
    result["_test"] = test
    return result


def print_result(r: dict) -> None:
    print(f"[{r['label']}] trained in {r['train_time_s']}s, evaluated in {r['eval_time_s']}s")
    for k in RESULT_FIELDS:
        if k in ("algorithm", "size", "label"):
            continue
        v = r.get(k)
        print(f"      {k:<22} {v:,}" if isinstance(v, int) else f"      {k:<22} {v}")


def save_results(rows: list[dict], out_dir: str, fresh: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "als_benchmark.csv")
    clean = [{k: r.get(k) for k in RESULT_FIELDS} for r in rows]

    write_header = fresh or not os.path.exists(csv_path)
    with open(csv_path, "w" if fresh else "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(clean)

    with open(os.path.join(out_dir, "als_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)
    return csv_path


def show_recommendations(result: dict, movies: DataFrame | None, k: int = 10, n_users: int = 3, seed: int = SEED) -> None:
    """Qualitative check: what does ALS actually recommend to a few users?"""
    model, train = result["_model"], result["_train"]
    users = train.select("userId").distinct().orderBy(F.rand(seed)).limit(n_users).cache()

    titles = movies.select("movieId", "title", "genres") if movies is not None else None
    recs = (
        model.recommendForUserSubset(users, k)
        .select("userId", F.explode("recommendations").alias("rec"))
        .select("userId", F.col("rec.movieId").alias("movieId"), F.col("rec.rating").alias("score"))
    )
    if titles is not None:
        recs = recs.join(F.broadcast(titles), "movieId", "left")

    history = train.join(F.broadcast(users), "userId").orderBy(F.col("rating").desc())
    if titles is not None:
        history = history.join(F.broadcast(titles), "movieId", "left")

    for uid in [r["userId"] for r in users.collect()]:
        print(f"\n  user {uid}")
        print("    top rated in train:")
        for row in history.filter(F.col("userId") == uid).limit(5).collect():
            print(f"      {row['rating']:.1f}  {row.asDict().get('title', row['movieId'])}")
        print(f"    top {k} ALS recommendations:")
        for row in recs.filter(F.col("userId") == uid).orderBy(F.col("score").desc()).collect():
            print(f"      {min(max(row['score'], MIN_RATING), MAX_RATING):.2f}  {row.asDict().get('title', row['movieId'])}")
    users.unpersist()


def plot_results(csv_path: str, out_dir: str) -> None:
    """Training time vs ratings and memory vs ratings, one line per algorithm.

    Reads whatever rows are in the CSV, so dropping the content-based results
    into the same file puts both algorithms on the same axes.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    series: dict[str, list[tuple[int, float, float]]] = {}
    for r in rows:
        try:
            point = (int(r["size"]), float(r["train_time_s"]), float(r["peak_jvm_heap_mb"]))
        except (TypeError, ValueError):
            continue
        series.setdefault(r["algorithm"], []).append(point)

    specs = [
        (1, "train_time", "training time (s)", "Training time vs number of ratings"),
        (2, "memory", "peak JVM heap (MB)", "Memory usage vs number of ratings"),
    ]
    for idx, name, ylabel, title in specs:
        fig, ax = plt.subplots(figsize=(6, 4))
        for algo, pts in sorted(series.items()):
            pts = sorted(pts)
            ax.plot([p[0] / 1e6 for p in pts], [p[idx] for p in pts], marker="o", label=algo)
        ax.set_xlabel("ratings (millions)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = os.path.join(out_dir, f"als_{name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[plot] {path}")


def run(spark: SparkSession, args: argparse.Namespace) -> list[dict]:
    rows: list[dict] = []
    movies = None
    if args.recommend:
        try:
            movies = load_processed_movies(spark, args.data).cache()
        except Exception as e:
            print(f"[warn] no processed movies parquet ({e}); showing movieIds only")

    for n in args.sizes:
        d = os.path.join(args.data, size_label(n))
        if not os.path.isdir(d):
            raise FileNotFoundError(f"missing split {d} -- run data_processing.py with --sizes {n}")

    if args.warmup:
        warm_train, _ = load_split(spark, args.data, min(args.sizes))
        secs = warm_up(spark, warm_train, args.seed)
        print(f"[warmup] throwaway fit in {secs:.1f}s (not counted in any result)")

    for n in args.sizes:
        r = benchmark_size(
            spark, args.data, n, args.rank, args.reg, args.max_iter,
            args.seed, args.tune, args.memory,
        )
        print_result(r)

        if args.recommend:
            show_recommendations(r, movies, k=args.recommend, n_users=args.rec_users, seed=args.seed)
        if args.save_preds:
            out = os.path.join(args.out, "predictions", r["label"])
            r["_predictions"].select("userId", "movieId", "rating", "prediction", "scored") \
                .write.mode("overwrite").parquet(out)
            print(f"      predictions saved to {out}")
        if args.save_model:
            out = os.path.join(args.out, "model", r["label"])
            r["_model"].write().overwrite().save(out)
            print(f"      model saved to {out}")

        r["_predictions"].unpersist(), r["_train"].unpersist(), r["_test"].unpersist()
        rows.append(r)

    csv_path = save_results(rows, args.out, fresh=args.fresh)
    print(f"\n[results] {csv_path}")
    if args.plot:
        plot_results(csv_path, args.out)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="processed", help="directory written by data_processing.py")
    p.add_argument("--out", default="results/als", help="where to write metrics, plots, model")
    p.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 2_000_000, 5_000_000])
    p.add_argument("--rank", type=int, default=RANK)
    p.add_argument("--reg", type=float, default=REG_PARAM, help="regParam")
    p.add_argument("--max-iter", type=int, default=MAX_ITER)
    p.add_argument("--tune", action="store_true", help="grid search rank/regParam per size")
    p.add_argument("--no-warmup", dest="warmup", action="store_false",
                   help="skip the throwaway JIT warm-up fit before timing")
    p.add_argument("--recommend", type=int, default=0, metavar="K", help="print top-K recommendations for sample users")
    p.add_argument("--rec-users", type=int, default=3, help="how many sample users for --recommend")
    p.add_argument("--save-preds", action="store_true", help="write test predictions as Parquet")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--plot", action="store_true", help="write time/memory charts from the results CSV")
    p.add_argument("--fresh", action="store_true", help="overwrite the results CSV instead of appending")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--memory", default="4g", help="spark.driver.memory")
    args = p.parse_args()

    spark = get_spark(app_name="movielens-als", memory=args.memory)
    spark.sparkContext.setLogLevel("WARN")
    try:
        run(spark, args)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
