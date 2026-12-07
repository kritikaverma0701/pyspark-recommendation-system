# Runs both models at every dataset size, measures time, accuracy, and memory, and saves results to CSV.
# Built on time_both.py.

import csv
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ["data_pipeline", "ALS", "content_based"]:
    sys.path.insert(0, os.path.join(ROOT, folder))

from data_processing import get_spark, load_split, load_processed_movies  # Bryan's code
import als_model as als          # Jimmy's code
import content_based as cb       # Mrinaal's code
from pyspark.sql import functions as F

SIZES = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000]
# SIZES = [1_000_000] for demo purposes, but the full list is used for the benchmark.
REPEATS = 3
#REPEATS = 1 for demo purposes, but the full list is used for the benchmark.
OUT_DIR = os.path.join(ROOT, "results", "comparison")
#OUT_DIR = os.path.join(ROOT, "results", "demo") for demo purposes, but the full list is used for the benchmark.
os.makedirs(OUT_DIR, exist_ok=True)

spark = get_spark(app_name="compare", memory="6g")
spark.sparkContext.setLogLevel("ERROR")
data_dir = os.path.join(ROOT, "data_pipeline", "processed")
movies = load_processed_movies(spark, data_dir).cache()
movies.count()


def accuracy(preds):
    #Same RMSE/MAE calculation for every model.
    err = F.col("prediction") - F.col("rating")
    row = preds.agg(F.sqrt(F.avg(err * err)).alias("rmse"),
                    F.avg(F.abs(err)).alias("mae")).first()
    return row["rmse"], row["mae"]


def run_als(train, test, global_mean):
    spark._jvm.java.lang.System.gc()          # clear leftover memory from earlier runs
    with als.ResourceMonitor(spark) as mon:   # samples memory every 0.25s while inside
        t0 = time.time()
        model, _ = als.train_als(train)
        t1 = time.time()
        preds = als.predict(model, test, global_mean).cache()
        preds.count()                         # force Spark to compute
        t2 = time.time()
    rmse, mae = accuracy(preds)
    preds.unpersist()                         # free memory; stops Spark reusing it next run
    return t1 - t0, t2 - t1, rmse, mae, mon.peak_jvm_mb


def run_cb(train, test):
    spark._jvm.java.lang.System.gc()
    with als.ResourceMonitor(spark) as mon:
        t0 = time.time()
        model = cb.fit(train, movies)
        t1 = time.time()
        preds = cb.predict(model, test, k=20, lam=10.0).cache()
        preds.count()                         # force Spark to compute
        t2 = time.time()
    rmse, mae = accuracy(preds)
    preds.unpersist()
    model["rated"].unpersist()
    model["user_mean"].unpersist()
    return t1 - t0, t2 - t1, rmse, mae, mon.peak_jvm_mb


# warm up: untimed run of both models on a small sample
warm, _ = load_split(spark, data_dir, SIZES[0])
small = warm.limit(20_000).cache()
small.count()
als.train_als(small, max_iter=2)
cb.predict(cb.fit(small, movies), small.limit(2_000), k=20).count()
small.unpersist()
print("warm up done")

results = []
for n in SIZES:
    train, test = load_split(spark, data_dir, n)
    train, test = train.cache(), test.cache()
    n_train, n_test = train.count(), test.count()

    # average rating in train (about 3.5 stars). 
    #used for the baseline model which predicts this for every test row
    # and ALS's fallback for users/movies it never saw in training
    global_mean = train.agg(F.avg("rating")).first()[0] 

    print(f"\n=== {n:,} ratings (train {n_train:,}, test {n_test:,}) ===")
    print(f"average rating in train: {global_mean:.3f}")


    for name, run in [("ALS", lambda: run_als(train, test, global_mean)),
                      ("Content-based", lambda: run_cb(train, test))]:
        runs = [run() for _ in range(REPEATS)]
        row = {
            "algorithm": name,
            "size": n,
            "train_time_s": round(statistics.median(r[0] for r in runs), 2),
            "predict_time_s": round(statistics.median(r[1] for r in runs), 2),
            "total_time_s": round(statistics.median(r[0] + r[1] for r in runs), 2),
            "rmse": round(runs[0][2], 4),
            "mae": round(runs[0][3], 4),
            "peak_heap_mb": round(statistics.median(r[4] for r in runs), 1),

        }
        results.append(row)
        print(f"{name:<14} train {row['train_time_s']:6.1f}s  predict {row['predict_time_s']:6.1f}s  "
              f"total {row['total_time_s']:6.1f}s  RMSE {row['rmse']:.4f}  MAE {row['mae']:.4f}  "
              f"memory {row['peak_heap_mb']:,.0f} MB")

    base_rmse, base_mae = accuracy(test.withColumn("prediction", F.lit(global_mean)))
    results.append({"algorithm": "Baseline (avg)", "size": n,
                    "rmse": round(base_rmse, 4), "mae": round(base_mae, 4)})
    print(f"{'Baseline (avg)':<14} RMSE {base_rmse:.4f}  MAE {base_mae:.4f}")

    train.unpersist()
    test.unpersist()

    # save after every size so a crash at 5M keeps earlier results
    with open(os.path.join(OUT_DIR, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "size", "train_time_s",
                                        "predict_time_s", "total_time_s", "rmse", "mae",
                                        "peak_heap_mb"])
        writer.writeheader()
        writer.writerows(results)

print(f"\nsaved {OUT_DIR}/results.csv")
spark.stop()