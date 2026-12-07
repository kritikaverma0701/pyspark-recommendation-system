# Wanted to check why ALS was performing worse than content-based on the 1M dataset.
# Split the dataset into 3 parts:
# test (20%), train (80%) -> sub-train (80%) and validation (20%)
# With default settings (regParam = 0.1) ALS overfits at 1M; tuned to regParam =0.3, it wins even there.

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ["data_pipeline", "ALS"]:
    sys.path.insert(0, os.path.join(ROOT, folder))

from data_processing import get_spark, load_split  # Bryan's code
import als_model as als                              # Jimmy's code
from pyspark.sql import functions as F

spark = get_spark(app_name="tune-als", memory="6g")
spark.sparkContext.setLogLevel("ERROR")

data_dir = os.path.join(ROOT, "data_pipeline", "processed")
train, test = load_split(spark, data_dir, 1_000_000)
train, test = train.cache(), test.cache()
train.count(), test.count()
global_mean = train.agg(F.avg("rating")).first()[0]

# 1. try settings on a validation slice of TRAIN (test is never touched here)
#    rank     = number of hidden taste factors per user/movie
#    regParam = the "brake" against overfitting
print("Tuning on validation data (rank x regParam):")
best_rank, best_reg, _ = als.tune(train, ranks=[5, 10, 20], regs=[0.05, 0.1, 0.2, 0.3, 0.5])

# 2. score the default and the tuned settings ONCE on the test set
for label, rank, reg in [("default", als.RANK, als.REG_PARAM),
                         ("tuned", best_rank, best_reg)]:
    model, _ = als.train_als(train, rank=rank, reg_param=reg)
    m = als.evaluate(als.predict(model, test, global_mean))
    print(f"ALS {label:<8} rank={rank:<3} regParam={reg:<5} test RMSE {m['rmse']:.4f}  MAE {m['mae']:.4f}")

print("For reference at 1M:  content-based RMSE 1.0353   baseline RMSE 1.0505")
spark.stop()