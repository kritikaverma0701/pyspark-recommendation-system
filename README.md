**GitHub repository:** https://github.com/kritikaverma0701/pyspark-recommendation-system

# pyspark-recommendation-system

Movie recommender on MovieLens 20M using PySpark. We compare ALS (Spark MLlib) against a
content based genre kNN model and look at how both scale from 1M to 5M ratings.

Bryan - data pipeline
Truong - ALS
Mrinaal - content based
Kritika - benchmark/comparison

## setup

Need Java 17 or 21 and python 3.10+. If you're on windows use WSL.

```
sudo apt install -y openjdk-17-jdk unzip
python3 -m pip install pyspark numpy "pandas<3" matplotlib psutil --break-system-packages
```

(mac: brew install openjdk@17, then pip install the same packages)

Download the data. We use the 20M dataset and sample from it since there's no 5M version.

```
curl -LO https://files.grouplens.org/datasets/movielens/ml-20m.zip
unzip -q ml-20m.zip
```

## how to run

Run everything from the repo root.

First build the train/test splits. Only needs to be done once, takes a few minutes.

```
python3 data_pipeline/data_processing.py --ratings ml-20m/ratings.csv --movies ml-20m/movies.csv --out data_pipeline/processed --sizes 1000000 2000000 3000000 4000000 5000000 --memory 6g
```

Leave the seed alone (42) so your splits match everyone elses. Output looks like

```
[movies] 27,032 movies with at least one genre
[ratings] 19,999,902 clean ratings (50.3s)
[1M] saved to processed/1M (8.6s)
      train_rows             799,560
      test_rows              200,440
...
```

Then the benchmark, which runs both models at every size 3 times each. Takes about 30 min.

```
python3 comparison/benchmark.py
python3 comparison/make_charts.py
```

Results and charts end up in results/comparison/.

To run just one model:

```
python3 ALS/als_model.py --data data_pipeline/processed --out results/als --sizes 1000000 2000000 5000000 --memory 6g --fresh --plot

cd content_based
python3 content_based.py --processed ../data_pipeline/processed --sizes 1000000 --k 20 --lam 10
```

ALS flags: --rank --reg --max-iter (defaults 10, 0.1, 10). --tune does a grid search.
--recommend 10 prints top 10 movies for a few users. For a quick test use --max-iter 3.

## loading the data in your own script

Don't read the csvs directly, use the pipeline so you get the same split as everyone else.

```python
from data_processing import get_spark, load_split, load_processed_movies

spark = get_spark(memory="6g")
train, test = load_split(spark, "data_pipeline/processed", 1_000_000)
movies = load_processed_movies(spark, "data_pipeline/processed")
```

train/test columns: userId, movieId, rating, timestamp
movies has title, year, genres, and genre_vec which is a 19 dim 0/1 vector (one per genre).

## results

Run on a macbook pro, spark local mode, 6gb driver memory. ALS with default rank=10 regParam=0.1.
Content based with k=20 lam=10. Baseline just predicts the training mean (~3.5).

| ratings | model | train s | predict s | rmse | mae | peak mem mb |
|---|---|---|---|---|---|---|
| 1M | ALS | 8.8 | 0.9 | 1.0711 | 0.8313 | 2023 |
| 1M | content | 1.3 | 2.4 | 1.0353 | 0.7954 | 2780 |
| 1M | baseline | | | 1.0505 | 0.8391 | |
| 2M | ALS | 12.4 | 0.9 | 0.9459 | 0.7299 | 1424 |
| 2M | content | 1.5 | 6.8 | 0.9986 | 0.7705 | 3742 |
| 3M | ALS | 17.3 | 0.9 | 0.8882 | 0.6850 | 2433 |
| 3M | content | 2.1 | 16.5 | 0.9793 | 0.7576 | 4935 |
| 4M | ALS | 23.1 | 1.0 | 0.8634 | 0.6681 | 1532 |
| 4M | content | 2.7 | 39.9 | 0.9690 | 0.7510 | 5820 |
| 5M | ALS | 26.2 | 1.1 | 0.8449 | 0.6538 | 1744 |
| 5M | content | 3.3 | 51.7 | 0.9625 | 0.7466 | 5826 |

baseline rmse is ~1.05 at every size.

At 1M default ALS is actually worse than the baseline. There's only about 6-7 ratings per
user at that size so it overfits. If you bump regParam to 0.3 (tuned on a validation
slice of train, not on test) rmse drops to 0.9829 and it beats content based. From 2M up
ALS wins even with defaults and keeps getting better with more data, content based
mostly plateaus.

On speed, content based is faster up to around 3M, after that ALS is faster. Content based
predict time went up ~21x for 5x more data because every test rating gets compared
against every movie that user rated. It also uses 2-3x the memory and hits the 6gb limit
around 4M. ALS stays around 1.5-2.5gb.

So ALS is the better model at scale but needs tuning when data is sparse. Content based
is simpler and works ok out of the box but doesn't scale.

## things we did to keep the comparison fair

- both models use the exact same split and the same rmse/mae code
- ALS cant predict for users/movies it never saw in training. instead of dropping those
  rows they get the training mean so both models are scored on the same rows. the ALS
  output has a `coverage` column showing what fraction got real predictions
- one untimed warmup run before timing anything, otherwise JVM startup gets blamed on the 1M run
- 3 runs per size, report the median
- train and predict timed separately. content based does basically nothing in fit() and
  all the work in predict() so training time alone would be misleading
- unpersist everything between runs so spark can't reuse cached results
- tuning only ever used a slice of train

## design decisions

Split is done by hashing (userId, movieId, seed) instead of randomSplit, so it's identical
on every machine. Downside is it's not time based, a user's later ratings can end up in
train, which is a bit optimistic.

Movies with "(no genres listed)" get dropped (246 of them). Content based can't score them
and we wanted both models on identical rows.

The genre vector is built in the pipeline so the content model just joins on movieId.
Genres are the only content feature we use, no tags or year, which limits that model.

Schemas are explicit instead of inferred so spark does one pass instead of two. Spark 4
has ANSI mode on by default and throws on casting '' to int, so year uses try_cast.

processed/ is not in git, it's several GB. Rerun the pipeline and you get the same splits.

## limitations

- local mode on one laptop, not a real cluster
- one split only, small differences like at 1M might not hold on a different seed
- ALS only tuned at 1M, benchmark uses defaults everywhere. content based not tuned
- memory is sampled jvm heap, noisy by about half a gig depending on GC
- rmse/mae measure predicted ratings not whether the top 10 list is actually good
- timings vary 15-20% run to run

## common problems

- `No module named pyspark` - install with the same python3 you run scripts with
- `No module named numpy` - pyspark doesn't pull it in, pip install it
- `externally-managed-environment` - add --break-system-packages
- `PATH_NOT_FOUND .../data/data/ml-20m` - you're inside a folder called data, paths are relative
- `CAST_INVALID_INPUT` - old copy of data_processing.py, pull
- pipeline really slow on WSL - /mnt/c is slow, copy ml-20m into ~ first
- content based OOM at 4M+ - expected with 6gb, raise --memory

## layout

```
data_pipeline/   data_processing.py, make_fake_movielens.py, processed/ (generated)
ALS/             als_model.py
content_based/   content_based.py
comparison/      benchmark.py, make_charts.py, tune_als.py, time_als.py, time_both.py
results/         als/, comparison/
```

## AI use

Bryan used Claude for the pipeline structure and debugging env problems. Mrinaal and Jimmy used
Claude Code and Cursor to write content_based/ and some pipeline fixes, design decisions
were ours and the predictions were checked against a separate pandas implementation.
Kritika used Claude as a guide for script structure and explaining concepts, typed and
ran everything herself, all numbers are from her machine.
