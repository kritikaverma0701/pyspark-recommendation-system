READ ME - ALS (Alternating Least Squares)

DEPENDENCIES
Same as the data pipeline, plus psutil for memory sampling:
Python 3.10+
JAVA 17 or 21
pyspark 4.2.1
numpy 2.x
pandas, matplotlib, psutil any recent

INSTALL
python3 -m pip install pyspark numpy pandas matplotlib psutil --break-system-packages

BEFORE RUNNING
The processed splits must already exist:

python3 data_processing.py   
    --ratings ml-20m/ratings.csv   
    --movies  ml-20m/movies.csv   
    --out     processed   
    --sizes   1000000 2000000 5000000   
    --memory  6g

RUN THE BENCHMARK
python3 "ALS Algorithm/als_model.py"   
    --data   processed   
    --out    results/als   
    --sizes  1000000 2000000 5000000   
    --memory 6g   
    --fresh --plot

The script finds data_processing.py automatically in the sibling folder, so it
can be run from the project root without any PYTHONPATH setup.

USEFUL FLAGS
--tune              grid search rank x regParam per size on a validation slice
                    carved out of train (test is never touched)
--rank / --reg / --max-iter
                    fixed hyperparameters, defaults rank=10 reg=0.1 maxIter=10
--recommend 10      print top-10 recommendations with titles for sample users
--save-preds        write per-row test predictions to Parquet (for Kritika's
                    side-by-side comparison)
--save-model        save the fitted ALSModel
--no-warmup         skip the throwaway JIT warm-up fit (see below)
--plot              write training-time-vs-ratings and memory-vs-ratings charts
--fresh             overwrite the results CSV instead of appending to it

EXPECTED OUTPUT
[warmup] throwaway fit in 6.3s (not counted in any result)
[1M] trained in 23.4s, evaluated in 6.1s
      train_rows             800,035
      test_rows              199,965
      rank                   10
      reg_param              0.1
      train_time_s           23.4
      rmse                   0.8431
      mae                    0.6487
      coverage               0.9827
      peak_jvm_heap_mb       1842.5
      ...
[results] results/als/als_benchmark.csv

WHAT GETS MEASURED
Before any timing the script does one small throwaway fit. The JVM compiles
the ALS code paths on first use, so without that warm-up the smallest dataset
absorbs all the JIT cost and the scaling curve slopes the wrong way. The
warm-up is reported separately and is never included in a result row.

train_time_s        ALS.fit() only. The split is cached and counted first so
                    Parquet I/O is not counted as training time.
eval_time_s         scoring the test split and computing the metrics.
peak_jvm_heap_mb    peak JVM heap used during fit + evaluate, sampled every
                    0.25s. In local mode the executors run inside the driver
                    JVM, so this is the memory ALS actually needed.
peak_driver_rss_mb  peak resident memory of the driver process tree (Python +
                    JVM + Python workers).
rmse / mae          over EVERY test row. Cold users and movies have no learned
                    factors, so ALS returns NaN for them; those rows fall back
                    to the training mean rating. This keeps ALS scored on the
                    exact same rows as the content-based model.
rmse_warm/mae_warm  over only the rows ALS could score with real factors.
coverage            fraction of test rows scored without the fallback. The gap
                    between rmse and rmse_warm is the cold-start cost.

Predictions are clamped to [0.5, 5.0] since ALS is an unbounded regression and
can otherwise predict outside the rating scale.

OUTPUT FILES
results/als/als_benchmark.csv    one row per dataset size
results/als/als_benchmark.json   same data as JSON
results/als/als_train_time.png   training time vs number of ratings
results/als/als_memory.png       peak memory vs number of ratings

FOR THE COMPARISON (Kritika)
The CSV has an "algorithm" column set to "ALS". Appending the content-based
rows to the same CSV with the same column names and re-running the plot puts
both algorithms on the same axes:

from als_model import plot_results
plot_results("results/combined.csv", "results")

TO IMPORT
from als_model import train_als, predict, evaluate, benchmark_size

model, train_time = train_als(train, rank=10, reg_param=0.1, max_iter=10)
metrics = evaluate(predict(model, test, fallback=train_mean))

# metrics -> {"rmse": ..., "mae": ..., "rmse_warm": ..., "mae_warm": ..., "coverage": ...}

TO TEST EVERYTHING IS WIRED UP
python3 "ALS Algorithm/als_model.py" --data processed --sizes 1000000   
    --max-iter 3 --out /tmp/als_smoke --fresh

NOTES ON HYPERPARAMETERS
rank      number of latent factors. Higher = more capacity, more memory, slower.
regParam  L2 regularization. Too low overfits on the sparse 1M split.
maxIter   ALS alternations. 10 is usually past the point of diminishing returns.
--tune searches rank in [8, 10, 20, 50] and regParam in [0.01, 0.05, 0.1, 0.2],
which is 16 fits per size, so run it once to pick values rather than leaving it
on for the timing benchmark (tuning time is reported separately as tune_time_s
and is not included in train_time_s).
