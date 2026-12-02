# %%
from __future__ import annotations 

import argparse
import os
import time

from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    FloatType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

SEED = 42

RATINGS_SCHEMA = StructType(
    [
        StructField("userId", IntegerType(), nullable=False),
        StructField("movieId", IntegerType(), nullable=False),
        StructField("rating", FloatType(), nullable=False),
        StructField("timestamp", LongType(), nullable=True),

    ]
)

MOVIES_SCHEMA = StructType(
    [
        StructField("movieId", IntegerType(), nullable=False),
        StructField("title", StringType(), nullable=True),
        StructField("genres", StringType(), nullable=True),
    ]
)

GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
NO_GENRE_TAG = "(no genres listed)"


def genre_col(g: str) -> str:
    """Column-safe name for a genre, e.g. 'Sci-Fi' -> 'g_Sci_Fi'."""
    return "g_" + g.replace("-", "_").replace(" ", "_")




def get_spark(app_name: str = "movielens-recsys", memory: str = "4g") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )



def load_ratings(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.csv(path, header=True, schema=RATINGS_SCHEMA)


def load_movies(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.csv(
        path, header=True, schema=MOVIES_SCHEMA, quote='"', escape='"', multiLine=False
    )



def prepare_movies(movies: DataFrame) -> DataFrame:
    m = (
        movies.dropna(subset=["movieId", "title", "genres"])
        .dropDuplicates(["movieId"])
        .filter(F.col("genres") != NO_GENRE_TAG)
    )

    m = m.withColumn(
        "year", F.regexp_extract(F.col("title"), r"\((\d{4})\)\s*$", 1) .try_cast("int")
    ).withColumn("year", F.when(F.col("year") > 0, F.col("year")))

    m = m.withColumn("genre_list", F.split(F.col("genres"), r"\|"))

    for g in GENRES:
        m = m.withColumn(
            genre_col(g), F.array_contains(F.col("genre_list"), g).cast(IntegerType())
        )

    assembler = VectorAssembler(
        inputCols=[genre_col(g) for g in GENRES], outputCol="genre_vec"
    )    

    return assembler.transform(m)


def clean_ratings(ratings: DataFrame, movies_clean: DataFrame) -> DataFrame:
    valid_ids = movies_clean.select("movieId")
    return (
        ratings.dropna(subset=["userId", "movieId", "rating"])
        .filter((F.col("rating") >= 0.5) & (F.col("rating") <= 5.0 ))
        .dropDuplicates(["userId", "movieId"])
        .join(F.broadcast(valid_ids), on="movieId", how="inner")
        .select("userId", "movieId", "rating", "timestamp")
    )


def sample_ratings(ratings: DataFrame, n: int, seed: int = SEED, total: int | None = None) -> DataFrame:
    total = total if total is not None else ratings.count()
    if n >= total:
        return ratings
    # xxhash64, not hash(): keeps sample selection independent of the hash()-based split
    key = F.xxhash64(F.col("userId"), F.col("movieId"), F.lit(seed))
    return ratings.orderBy(key, "userId", "movieId").limit(n)


def train_test_split(ratings: DataFrame, test_frac: float = 0.2, seed: int = SEED):
    bucket = F.pmod(F.hash(F.col("userId"), F.col("movieId"), F.lit(seed)), F.lit(1000))
    cutoff = int(test_frac * 1000)
    train = ratings.filter(bucket >= cutoff)
    test = ratings.filter(bucket < cutoff)
    return train, test



def split_report(train: DataFrame, test: DataFrame) -> dict:
    n_train, n_test = train.count(), test.count()
    train_users = train.select("userId").distinct()
    train_movies = train.select("movieId").distinct()

    cold_user = test.join(train_users, "userId", "left_anti").count()
    cold_movie = test.join(train_movies, "movieId", "left_anti").count()

    return {
        "train_rows": n_train,
        "test_rows": n_test,
        "test_fraction": round(n_test / (n_train + n_test), 4),
        "train_users": train_users.count(),
        "train_movies": train_movies.count(),
        "test_rows_cold_user": cold_user,
        "test_rows_cold_movies": cold_movie,
    }       


 
def size_label(n: int) -> str:
     return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else str(n)



def save_split(train: DataFrame, test: DataFrame, out_dir: str, n: int) -> str:
    d = os.path.join(out_dir, size_label(n))
    train.write.mode("overwrite").parquet(os.path.join(d, "train"))
    test.write.mode("overwrite").parquet(os.path.join(d, "test"))
    return d

def load_split(spark: SparkSession, out_dir: str, n: int):
    d = os.path.join(out_dir, size_label(n))
    return(
        spark.read.parquet(os.path.join(d, "train")),
        spark.read.parquet(os.path.join(d, "test")),
    )   


def load_processed_movies(spark: SparkSession, out_dir: str) -> DataFrame:
    return spark.read.parquet(os.path.join(out_dir, "movies"))     

def run_pipeline(spark: SparkSession, ratings_path: str, movies_path: str, out_dir: str, sizes: list[int], seed: int = SEED) -> None:
    t0 = time.time()

    movies = prepare_movies(load_movies(spark, movies_path)).cache()
    n_movies = movies.count()
    print(f"[movies] {n_movies:,} movies with at least one genre")
    movies.write.mode("overwrite").parquet(os.path.join(out_dir, "movies"))

    ratings = clean_ratings(load_ratings(spark, ratings_path), movies).cache()
    n_ratings = ratings.count()
    print(f"[ratings] {n_ratings:,} clean ratings ({time.time() - t0:.1f}s)")

    for n in sizes:
        t1 = time.time()
        sample = sample_ratings(ratings, n, seed=seed, total=n_ratings).cache()
        train, test = train_test_split(sample, seed=seed)
        d = save_split(train, test, out_dir, n)
        stats = split_report(train, test)
        sample.unpersist()
        print(f"[{size_label(n)}] saved to {d} ({time.time() - t1:.1f}s)")
        for k, v in stats.items():
            print(f"      {k:<22} {v:,}" if isinstance(v, int) else f"        {k:<22} {v}")

        print(f"done in {time.time() - t0:.1f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratings", required=True, help="path to ratings.csv")
    p.add_argument("--movies", required=True, help="path to movies.csv")
    p.add_argument("--out", default="data/processed", help="output directory for Parquet")
    p.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, 2_000_000, 5_000_000])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--memory", default="4g", help="spark.driver.memory")
    args = p.parse_args()

    spark = get_spark(memory=args.memory)
    spark.sparkContext.setLogLevel("WARN")
    try:
        run_pipeline(spark, args.ratings, args.movies, args.out, args.sizes, args.seed)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()                        


