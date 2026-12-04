# Comparison: ALS vs Content-Based Filtering

Benchmarks the two recommendation models on the **same** MovieLens train/test splits and
compares training time, prediction time, memory, and accuracy (RMSE, MAE) as the dataset grows.

Author: Kritika Verma. Uses the team's code directly (nothing reimplemented):
`data_pipeline/data_processing.py` (Bryan), `ALS/als_model.py` (Truong), `content_based/content_based.py` (Mrinaal).

## Files

| File | Purpose |
|---|---|
| `time_als.py` | First experiment: times ALS training twice on 1M (shows the JVM warm-up effect) |
| `time_both.py` | Times both models on 1M and compares accuracy against a baseline |
| `benchmark.py` | **Main benchmark**: both models at 1M–5M, 3 repeats each, saves `results/comparison/results.csv` |
| `make_charts.py` | Draws the charts from `results.csv` (no Spark needed) |
| `tune_als.py` | Tunes ALS `rank` and `regParam` on a validation slice of the 1M training data |

## How to run

Requirements: Java 17 or 21, Python 3.12, and
`pip install pyspark numpy "pandas<3" matplotlib psutil`. Run everything from the project root.

```bash
# 1. Build the train/test splits (Bryan's pipeline; needs ml-20m/ from MovieLens)
python data_pipeline/data_processing.py --ratings ml-20m/ratings.csv --movies ml-20m/movies.csv \
    --out data_pipeline/processed --sizes 1000000 2000000 3000000 4000000 5000000 --memory 6g

# 2. Run the benchmark (~30 min)
python comparison/benchmark.py

# 3. Draw the charts
python comparison/make_charts.py

# 4. ALS tuning check (~5 min)
python comparison/tune_als.py
```

## How the comparison is kept fair

- **Same data:** both models train on the same split and are scored on the same test rows with the same RMSE/MAE code.
- **Warm-up:** one untimed run of each model first, so JVM start-up cost isn't charged to the first dataset size.
- **Repeats:** each model runs 3 times per size; the median is reported.
- **Train and predict timed separately:** content-based does almost no work in `fit()` and most of it in `predict()`, so training time alone would be misleading.
- **No cache shortcuts:** predictions are unpersisted after every run so Spark can't reuse a previous run's results.
- **Baseline:** a model that predicts the average training rating (~3.5 stars) for every row. Any useful model must beat it.

## Results (MacBook Pro, Spark local mode, 6 GB driver memory)

| Ratings | Model | Train (s) | Predict (s) | Total (s) | RMSE | MAE | Peak memory (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1M | ALS | 8.8 | 0.9 | 9.7 | 1.0711 | 0.8313 | 2,023 |
| 1M | Content-based | 1.3 | 2.4 | 3.9 | 1.0353 | 0.7954 | 2,780 |
| 1M | Baseline | – | – | – | 1.0505 | 0.8391 | – |
| 2M | ALS | 12.4 | 0.9 | 13.2 | 0.9459 | 0.7299 | 1,424 |
| 2M | Content-based | 1.5 | 6.8 | 8.3 | 0.9986 | 0.7705 | 3,742 |
| 2M | Baseline | – | – | – | 1.0525 | 0.8407 | – |
| 3M | ALS | 17.3 | 0.9 | 18.1 | 0.8882 | 0.6850 | 2,433 |
| 3M | Content-based | 2.1 | 16.5 | 18.6 | 0.9793 | 0.7576 | 4,935 |
| 3M | Baseline | – | – | – | 1.0511 | 0.8397 | – |
| 4M | ALS | 23.1 | 1.0 | 24.4 | 0.8634 | 0.6681 | 1,532 |
| 4M | Content-based | 2.7 | 39.9 | 42.3 | 0.9690 | 0.7510 | 5,820 |
| 4M | Baseline | – | – | – | 1.0514 | 0.8402 | – |
| 5M | ALS | 26.2 | 1.1 | 27.6 | 0.8449 | 0.6538 | 1,744 |
| 5M | Content-based | 3.3 | 51.7 | 55.1 | 0.9625 | 0.7466 | 5,826 |
| 5M | Baseline | – | – | – | 1.0522 | 0.8407 | – |

ALS uses default settings here (`rank=10`, `regParam=0.1`); content-based uses `k=20`, `lam=10`.
Charts are in `results/comparison/`.

### ALS tuning check (1M)

Tuned on a validation slice of the training data; the test set was used only once, for the final score.

| ALS at 1M | Test RMSE | Test MAE |
|---|---:|---:|
| Default (`regParam=0.1`) | 1.0711 | 0.8313 |
| Tuned (`rank=10`, `regParam=0.3`) | **0.9829** | **0.7769** |

Full output: `results/comparison/als_tuning_1M.txt`.

## Findings

1. **Accuracy:** with default settings, ALS overfits the sparse 1M data (about 6–7 ratings per user) and does worse
   than the baseline. With tuned regularization it beats content-based at 1M, and even untuned it wins from 2M up.
   ALS keeps improving with more data (RMSE 1.071 → 0.845); content-based improves much less (1.035 → 0.963).
2. **Speed:** content-based is faster up to about 3M ratings, where the two are roughly tied. Above that ALS is faster
   and the gap widens. Content-based prediction time grows about 21× when the data grows 5×, because it compares every
   test rating with every movie that user rated, so the work grows faster than the data.
3. **Memory:** content-based needs 2–3× more memory and reaches the 6 GB limit at 4M ratings. ALS stays around
   1.5–2.5 GB.
4. **Overall:** ALS is the better choice at scale on accuracy, speed, and memory, but it needs tuning on sparse data.
   Content-based is simpler and works reasonably well without tuning, but doesn't scale.

## Limitations

- Single machine (Spark local mode), not a cluster.
- One random 80/20 split; small differences (e.g. at 1M) may not hold on a different split.
- ALS was only tuned at 1M; the benchmark uses default settings at all sizes. Content-based was not tuned.
- Memory is sampled JVM heap: approximate and noisy (± ~0.5 GB from garbage-collection timing).
- RMSE/MAE measure predicted star ratings, not the quality of a top-10 recommendation list.
- Timings vary ~15–20% between runs depending on machine load.

## AI use

I used Claude (Anthropic) as a step-by-step guide while building this part. It suggested the code structure for each script, which I typed, ran, and debugged myself. It also explained concepts (JVM warm-up, Spark lazy evaluation, overfitting, validation vs. test sets) and helped me interpret the results.
All benchmarks were run on my own machine, and all numbers above come from those runs.