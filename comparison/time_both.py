# Prototype on 1M. Measured time, accuracy, and the baseline to compare against models. 
# Once this worked, I created benchmarks.py with more sizes, repeats, memory, and saved the results. 

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ["data_pipeline", "ALS", "content_based"]:
    sys.path.insert(0, os.path.join(ROOT, folder))

from data_processing import get_spark, load_split, load_processed_movies #Bryan's code
import als_model as als # Jimmy's code
import content_based as cb # Mrinaal's code
from pyspark.sql import functions as F

spark = get_spark(app_name="compare", memory="6g")
spark.sparkContext.setLogLevel("ERROR")

data_dir = os.path.join(ROOT, "data_pipeline", "processed")
movies = load_processed_movies(spark, data_dir).cache()
train, test = load_split(spark, data_dir, 1_000_000)
train, test = train.cache(), test.cache()
print("train rows: ", train.count(), "test rows: ", test.count(), "movies: ", movies.count())

#fallback prediction for users/movies ALS never saw in training 
global_mean = train.agg(F.mean("rating")).first()[0]

#warm up: one untimed run of each model on a small sample
small = train.limit(20_000).cache()
als.train_als(small, max_iter=2)
cb.predict(cb.fit(small, movies), small.limit(2_000), k=20).count()
print("warm up done")

#ALS
t0 = time.time()
model, _ = als.train_als(train)
t1 = time.time()
als_predictions = als.predict(model, test, global_mean).cache()
als_predictions.count()
t2 = time.time()
print(f"ALS            train {t1-t0:5.1f}s   predict {t2-t1:5.1f}s   total {t2-t0:5.1f}s")

#content-based
t0 = time.time()
cb_model = cb.fit(train, movies)
t1 = time.time()
cb_predictions = cb.predict(cb_model, test, k=20, lam=10.0).cache()
cb_predictions.count()
t2 = time.time()
print(f"Content-based  train {t1-t0:5.1f}s   predict {t2-t1:5.1f}s   total {t2-t0:5.1f}s")

# ---- Accuracy: same function, same test rows for every model ----
def accuracy(preds):
    err = F.col("prediction") - F.col("rating")
    row = preds.agg(
        F.count("*").alias("n"),
        F.sqrt(F.avg(err * err)).alias("rmse"),
        F.avg(F.abs(err)).alias("mae"),
    ).first()
    return row["n"], row["rmse"], row["mae"]

baseline_preds = test.withColumn("prediction", F.lit(global_mean))

for name, preds in [("ALS", als_predictions),
                    ("Content-based", cb_predictions),
                    ("Baseline (avg)", baseline_preds)]:
    n, rmse, mae = accuracy(preds)
    print(f"{name:<15} rows {n:,}   RMSE {rmse:.4f}   MAE {mae:.4f}")


spark.stop()