# Checks if ALS training time is consistent across multiple runs. 
# For the 1M run and makes 2 runs

import os 
import sys
import time

#import the ALS model and the rest of the code
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_pipeline"))
sys.path.insert(0, os.path.join(ROOT, "ALS"))

from data_processing import get_spark, load_split #Bryan's code
import als_model as als # Jimmy's code

spark = get_spark(app_name="compare", memory="6g")
spark.sparkContext.setLogLevel("ERROR")

#load 1M split and keep it in memory
data_dir = os.path.join(ROOT, "data_pipeline", "processed")
train, test = load_split(spark, data_dir, 1_000_000)
train, test = train.cache(), test.cache()
print("train rows: ", train.count(), "test rows: ", test.count())

#train ALS twice with the same settings
for attempt in [1, 2]:
    t0 = time.time()
    model, _ = als.train_als(train)
    print(f"attempt {attempt} ALS training took: {time.time() - t0:.1f} seconds")

spark.stop()
