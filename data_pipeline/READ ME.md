READ ME

DEPENDENCIES
Python 3.10+ 
JAVA 17 or 21
pyspark 4.2.1
numpy 2.x
pandas, matplotlib any recent

INSTALL
sudo apt update && sudo apt install -y openjdk-17-jdk unzip
python3 -m pip install pyspark numpy pandas matplotlib --break-system-packages

VERIFY
java -version
python3 -c "import pyspark; print(pyspark.__version__)"

GET THE DATASET
curl -LO https://files.grouplens.org/datasets/movielens/ml-20m.zip   # ~190 MB
unzip -q ml-20m.zip

RUN THE PIPELINE
python3 data_processing.py \
    --ratings ml-20m/ratings.csv \
    --movies  ml-20m/movies.csv \
    --out     processed \
    --sizes   1000000 2000000 5000000 \
    --memory  6g

EXPECTED OUTPUT
[movies] 27,032 movies with at least one genre
[ratings] 19,999,902 clean ratings (50.3s)
[1M] saved to processed/1M (8.6s)
      train_rows             800,035
      test_rows              199,965
      ...
[2M] saved to processed/2M (11.5s)
[5M] saved to processed/5M (20.2s)

TO IMPORT
from data_processing import get_spark, load_split, load_processed_movies

spark = get_spark(memory="6g")
spark.sparkContext.setLogLevel("WARN")

train, test = load_split(spark, "processed", 1_000_000)   
movies = load_processed_movies(spark, "processed")

TO LOOP
for n in [1_000_000, 2_000_000, 5_000_000]:
    train, test = load_split(spark, "processed", n)

TO TEST EVRYTHING IS WIRED UP
python3 -c "from data_processing import get_spark, load_split; s=get_spark(); t,e=load_split(s,'processed',1_000_000); print(t.count(), e.count())"

should print 800035 199965

